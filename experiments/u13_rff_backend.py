#!/usr/bin/env python3
"""U13 family F4: matched degenerate random-Fourier-feature (RFF) 2-layer GPN.

Implements ``RffGpnGpuBackend``, a drop-in replacement for
``u11_exact_gpn_ucb_initial_design.ExactGpnGpuBackend`` that carries EXACTLY
the duck-typed interface ``assimilate()`` and the U13 driver
(``u13_matched_calibration.py``) expect: ``initialise``, ``loglik``,
``rejuvenate``, ``posterior_summary_extended``, ``host_particles``,
``shard_particles``, plus the attributes ``n_particles``, ``local_particles``,
``n_devices``, ``grid_size``, ``pcn_steps``. A plain (non-extended)
``posterior_summary`` is deliberately NOT implemented: the U13 driver only
ever calls ``posterior_summary_extended``.

Teacher family (precommitted, U13_U14_PLAN.md / task shared context): a
degenerate 2-layer GP built from ``m`` random Fourier features per layer,

    omega1 = rng.normal(size=m) / ls1;  b1 = rng.uniform(0, 2*pi, size=m)
    a      = rng.normal(size=m)
    omega2 = rng.normal(size=m) / ls2;  b2 = rng.uniform(0, 2*pi, size=m)
    v      = rng.normal(size=m)
    h(x) = sqrt(2*amp1**2/m) * cos(warped_x*omega1 + b1) @ a
    g(x) = sqrt(2*amp2**2/m) * cos(h(x)*omega2 + b2) @ v

As m -> infinity this converges in distribution to the exact 2-layer RBF GP
(F1); E over (omega, b) of the feature inner product is the exact RBF
kernel. The matched learner Rao-Blackwellises the last-layer weights ``v``
(conjugate linear-Gaussian) and carries everything else -- the two layers'
frequencies, phases (circle-reparameterised so pCN needs no conditional-prior
redraw), and the first layer's weights ``a`` -- in the particle state,
whitened to iid standard normals so plain pCN applies with NO covariance
factor (unlike the exact backend's ``white @ first_chol.T``):

    state = (z_w1[m], zc1[m], zs1[m], za[m], z_w2[m], zc2[m], zs2[m])  (7m,)
    omega1 = z_w1 / ls1;  b1 = atan2(zs1, zc1);  a = za
    omega2 = z_w2 / ls2;  b2 = atan2(zs2, zc2)

Two iid standard normals (zc, zs) fed through ``atan2`` give a uniform angle
on the circle -- matching the teacher's ``Uniform(0, 2*pi)`` phase draw,
since ``cos`` is 2*pi-periodic (a phase shift of any deterministic rotation
of a uniform angle is still uniform).

Given a particle's state, ``Phi2`` (the second-layer feature matrix
evaluated at the observed points, using the *same particle's* first-layer
output ``h`` at those points) makes ``y | v ~ N(Phi2 v, sigma_n^2 I)``,
``v ~ N(0, I_m)`` conjugate, so the Rao-Blackwellised marginal
``y ~ N(0, Phi2 Phi2^T + sigma_n^2 I)`` (padded to N_MAX exactly like the
exact backend's ``loglik``) and the per-particle predictive at any grid
point ``x`` is ``g(x) | particle ~ N(phi2(x)^T mu_v, phi2(x)^T Sigma_v
phi2(x))`` with ``(mu_v, Sigma_v)`` the standard conjugate linear-Gaussian
posterior of ``v``. The SAME weighted-particle mixture, 42-step 10-level
equal-tail bisection, and PIT machinery from
``ExactGpnGpuBackend.posterior_summary_extended`` is reused verbatim; only
the per-particle (mean, variance) come from this RB v-posterior instead of a
GP conditional.

Structural conventions follow U11 throughout: closures built in ``__init__``
capturing fixed hypers/constants, ``jax.pmap`` sharded over every visible GPU
with ``axis_name="device"`` for the global (psum/pmin/pmax) reductions in the
summary path, FP64 everywhere, and observations padded to
``u11...N_MAX = 20`` with an ``active`` mask.
"""

from __future__ import annotations

import math
import os

os.environ.setdefault("JAX_ENABLE_X64", "true")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402
import numpy as np  # noqa: E402

from u11_exact_gpn_ucb_initial_design import (  # noqa: E402
    EXTENDED_QUANTILE_LEVELS,
    N_MAX,
)

LOG2PI = math.log(2.0 * math.pi)


def compute_features(
    latent: jax.Array,
    warped_x: jax.Array,
    m: int,
    first_amplitude: float,
    first_lengthscale: float,
    second_amplitude: float,
    second_lengthscale: float,
) -> tuple[jax.Array, jax.Array]:
    """Map a whitened ``(P, 7m)`` state batch to ``(h, phi2)`` at every grid point.

    ``h`` has shape ``(P, G)`` (the particle's first-layer output on the
    ``G``-point ``warped_x`` grid); ``phi2`` has shape ``(P, G, m)`` (the
    second-layer feature matrix, so ``phi2 @ v`` for ``v ~ N(0, I_m)``
    reproduces the teacher's second-layer draw exactly). A pure function of
    its arguments -- no closure state -- so it is the SAME code path used
    both inside ``RffGpnGpuBackend``'s pmap'd closures (production
    inference) and directly by external prior-predictive tests (catching any
    scale/phase-convention mismatch between the two).
    """
    zw1 = latent[..., 0:m]
    zc1 = latent[..., m : 2 * m]
    zs1 = latent[..., 2 * m : 3 * m]
    a = latent[..., 3 * m : 4 * m]
    zw2 = latent[..., 4 * m : 5 * m]
    zc2 = latent[..., 5 * m : 6 * m]
    zs2 = latent[..., 6 * m : 7 * m]

    omega1 = zw1 / first_lengthscale
    b1 = jnp.arctan2(zs1, zc1)
    omega2 = zw2 / second_lengthscale
    b2 = jnp.arctan2(zs2, zc2)

    scale1 = math.sqrt(2.0 * first_amplitude**2 / m)
    scale2 = math.sqrt(2.0 * second_amplitude**2 / m)

    phase1 = warped_x[None, :, None] * omega1[:, None, :] + b1[:, None, :]
    cos1 = jnp.cos(phase1)
    h = scale1 * jnp.einsum("pgm,pm->pg", cos1, a)

    phase2 = h[:, :, None] * omega2[:, None, :] + b2[:, None, :]
    phi2 = scale2 * jnp.cos(phase2)
    return h, phi2


class RffGpnGpuBackend:
    """JAX kernels for a matched degenerate 2-layer RFF GP network (F4)."""

    def __init__(
        self,
        warped_x: np.ndarray,
        first_amplitude: float,
        first_lengthscale: float,
        second_amplitude: float,
        second_lengthscale: float,
        noise_variance: float,
        m: int,
        n_particles: int,
        pcn_steps: int,
        *,
        kernel_jitter: float = 0.0,
        summary_chunk_target_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        """``kernel_jitter`` defaults to 0.0, unlike ExactGpnGpuBackend's
        default 1e-8: there, jitter guards a covariance built from a
        continuous kernel evaluated at (possibly near-duplicate) first-layer
        draws. Here every relevant matrix is already strictly positive
        definite without it -- the observed-space covariance is a Gram
        matrix Phi2 Phi2^T plus noise_variance*I (min eigenvalue >=
        noise_variance > 0 on active rows), and the v-posterior precision is
        I_m plus a PSD matrix (min eigenvalue >= 1) -- so any nonzero jitter
        here is a pure, avoidable perturbation of the exact conjugate model
        (confirmed empirically: a nonzero default measurably shifted loglik
        away from the scipy multivariate_normal reference in self-testing).
        Exposed only for defensive parity with the exact backend's API.
        """
        devices = jax.devices("gpu")
        if not devices:
            raise RuntimeError("No JAX GPU devices are visible")
        if n_particles % len(devices):
            raise ValueError(
                f"particles={n_particles} must be divisible by devices={len(devices)}"
            )
        self.devices = devices
        self.n_devices = len(devices)
        self.n_particles = n_particles
        self.local_particles = n_particles // self.n_devices
        self.m = int(m)
        self.state_dim = 7 * self.m
        # Duck-typed to match ExactGpnGpuBackend's attribute: there, the
        # per-particle latent array's last axis IS the candidate-grid size
        # (both host_particles/shard_particles reshape target and the number
        # of visible x points coincide). Here the two differ -- the latent's
        # last axis is the 7m-dimensional whitened state, while the number of
        # candidate x points is len(warped_x) -- so `grid_size` follows the
        # *usage* (host_particles/shard_particles reshape target), matching
        # every call site that reads it in that role.
        self.grid_size = self.state_dim
        self.n_candidates = int(warped_x.shape[0])
        self.pcn_steps = pcn_steps
        self.particle_sharding = NamedSharding(
            Mesh(np.asarray(devices), ("device",)), P("device")
        )

        warped_x_j = jnp.asarray(warped_x, dtype=jnp.float64)
        m_int = self.m
        first_amp = float(first_amplitude)
        first_ls = float(first_lengthscale)
        second_amp = float(second_amplitude)
        second_ls = float(second_lengthscale)
        noise_var = float(noise_variance)
        jitter = float(kernel_jitter)

        eye_max = jnp.eye(N_MAX, dtype=jnp.float64)
        eye_m = jnp.eye(m_int, dtype=jnp.float64)
        levels = jnp.asarray(EXTENDED_QUANTILE_LEVELS, dtype=jnp.float64)
        n_levels = levels.shape[0]

        def features(latent: jax.Array) -> tuple[jax.Array, jax.Array]:
            return compute_features(
                latent, warped_x_j, m_int, first_amp, first_ls, second_amp, second_ls
            )

        def loglik_local(
            latent: jax.Array,
            obs_indices: jax.Array,
            y_padded: jax.Array,
            active: jax.Array,
        ) -> jax.Array:
            _, phi2 = features(latent)
            # Zeroing the observed rows of phi2 at inactive (padded) slots is
            # enough: unlike the exact backend's difference-kernel covariance
            # (which is generally nonzero even at a dummy pair), a Gram
            # matrix built from a zeroed row is automatically zero in every
            # entry touching that row, so no separate pair_mask is needed.
            phi2_obs = phi2[:, obs_indices, :] * active[None, :, None]
            gram = jnp.einsum("pnm,pkm->pnk", phi2_obs, phi2_obs)
            diagonal = (noise_var + jitter) * active + (1.0 - active)
            covariance = gram + eye_max[None, :, :] * diagonal[None, :, None]
            cholesky = jnp.linalg.cholesky(covariance)
            rhs = jnp.broadcast_to(
                y_padded[None, :, None], (latent.shape[0], N_MAX, 1)
            )
            solved = jax.scipy.linalg.solve_triangular(
                cholesky, rhs, lower=True
            )[..., 0]
            quadratic = jnp.sum(solved * solved, axis=1)
            logdet = 2.0 * jnp.sum(
                jnp.log(jnp.diagonal(cholesky, axis1=1, axis2=2)), axis=1
            )
            return -0.5 * (quadratic + logdet + jnp.sum(active) * LOG2PI)

        def initialise_local(key: jax.Array) -> jax.Array:
            return jax.random.normal(
                key, (self.local_particles, self.state_dim), dtype=jnp.float64
            )

        def pcn_local(
            latent: jax.Array,
            loglik: jax.Array,
            key: jax.Array,
            obs_indices: jax.Array,
            y_padded: jax.Array,
            active: jax.Array,
            beta: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            shrink = jnp.sqrt(1.0 - beta * beta)

            def body(_, state):
                current, current_loglik, state_key, accepted_total = state
                state_key, normal_key, uniform_key = jax.random.split(state_key, 3)
                white = jax.random.normal(
                    normal_key, current.shape, dtype=jnp.float64
                )
                # Plain whitened pCN: no covariance factor, since the state
                # is already iid standard normal under the prior.
                proposal = shrink * current + beta * white
                proposal_loglik = loglik_local(
                    proposal, obs_indices, y_padded, active
                )
                accepted = jnp.log(jax.random.uniform(
                    uniform_key, (current.shape[0],), dtype=jnp.float64
                )) < (proposal_loglik - current_loglik)
                current = jnp.where(accepted[:, None], proposal, current)
                current_loglik = jnp.where(accepted, proposal_loglik, current_loglik)
                return current, current_loglik, state_key, accepted_total + jnp.sum(accepted)

            latent, loglik, _, accepted_total = jax.lax.fori_loop(
                0,
                self.pcn_steps,
                body,
                (latent, loglik, key, jnp.asarray(0.0, dtype=jnp.float64)),
            )
            return latent, loglik, accepted_total / (
                self.pcn_steps * latent.shape[0]
            )

        # The RB v-posterior below materializes several (chunk, m, m) or
        # (chunk, G, m) FP64 tensors (precision, its Cholesky, phi2, the
        # whitened cross term) per particle-chunk. At the full production
        # particle count (65,536) and m=64 (F4c) each such tensor is ~2 GiB,
        # and several are live simultaneously -- observed empirically as
        # RESOURCE_EXHAUSTED requesting 8.00GiB on a 16GB V100. Every
        # per-particle (mean, variance) is independent of every other
        # particle, so processing particles in fixed-size chunks via
        # jax.lax.map (a sequential scan) bounds peak memory without
        # changing any computed value -- the final weighted-mixture/
        # bisection logic still runs once over the full particle set.
        # Target ~256 MiB per chunked tensor: the size already exercised
        # without incident by the M3 smoke test (particles=8192, m=64).
        _target_chunk_bytes = int(summary_chunk_target_bytes)
        _bytes_per_particle = 8 * m_int * max(m_int, self.n_candidates)
        _max_chunk = (
            max(1, _target_chunk_bytes // _bytes_per_particle)
            if _bytes_per_particle > 0
            else self.local_particles
        )
        _summary_n_chunks = 1
        _summary_chunk_size = self.local_particles
        while (
            _summary_chunk_size > _max_chunk
            and _summary_n_chunks < self.local_particles
            and self.local_particles % (_summary_n_chunks * 2) == 0
        ):
            _summary_n_chunks *= 2
            _summary_chunk_size = self.local_particles // _summary_n_chunks

        def summary_extended_local(
            latent: jax.Array,
            local_weights: jax.Array,
            obs_indices: jax.Array,
            y_padded: jax.Array,
            active: jax.Array,
            truth_values: jax.Array,
        ) -> tuple[
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
        ]:
            """Moments, all 10 equal-tail mixture quantiles, and PIT.

            Per-particle (mean, variance) come from the Rao-Blackwellised
            linear-Gaussian posterior of ``v`` given the padded observations;
            everything from the weighted mixture onward (the psum/pmin/pmax
            reductions and the 42-step bisection) is the SAME logic as
            ``ExactGpnGpuBackend.summary_extended_local``.
            """
            # Conjugate linear-Gaussian posterior of v ~ N(0, I_m) given
            # y = Phi2 v + noise, noise ~ N(0, noise_var I):
            #   Sigma_v^{-1} = I_m + Phi2_obs^T Phi2_obs / noise_var
            #   mu_v = Sigma_v (Phi2_obs^T y_padded) / noise_var
            # Computed per particle-chunk (see _summary_chunk_size above) to
            # bound peak memory; mathematically identical to computing all
            # of ``latent`` at once, since every quantity here is per-particle.
            def _chunk_moments(
                latent_chunk: jax.Array,
            ) -> tuple[jax.Array, jax.Array]:
                _, phi2_chunk = features(latent_chunk)  # (C, G, m)
                phi2_obs_chunk = (
                    phi2_chunk[:, obs_indices, :] * active[None, :, None]
                )  # (C, N_MAX, m)
                precision_chunk = eye_m[None, :, :] + jnp.einsum(
                    "pnm,pnk->pmk", phi2_obs_chunk, phi2_obs_chunk
                ) / noise_var
                rhs_v_chunk = (
                    jnp.einsum("pnm,n->pm", phi2_obs_chunk, y_padded) / noise_var
                )
                chol_precision_chunk = jnp.linalg.cholesky(precision_chunk)
                intermediate_chunk = jax.scipy.linalg.solve_triangular(
                    chol_precision_chunk, rhs_v_chunk[..., None], lower=True
                )
                mu_v_chunk = jax.scipy.linalg.solve_triangular(
                    jnp.swapaxes(chol_precision_chunk, 1, 2),
                    intermediate_chunk,
                    lower=False,
                )[..., 0]

                conditional_mean_chunk = jnp.einsum(
                    "pgm,pm->pg", phi2_chunk, mu_v_chunk
                )  # (C, G)
                # phi2(x)^T Sigma_v phi2(x) = || L^{-1} phi2(x) ||^2 where
                # L L^T = Sigma_v^{-1} (Cholesky), applied to every grid
                # column at once -- same "whitened cross" trick as the exact
                # backend, with the m-dimensional v-posterior Cholesky in
                # place of the observation-count Cholesky.
                whitened_chunk = jax.scipy.linalg.solve_triangular(
                    chol_precision_chunk, jnp.swapaxes(phi2_chunk, 1, 2), lower=True
                )  # (C, m, G)
                conditional_variance_chunk = jnp.maximum(
                    jnp.sum(whitened_chunk * whitened_chunk, axis=1), 0.0
                )  # (C, G)
                return conditional_mean_chunk, conditional_variance_chunk

            latent_chunks = latent.reshape(
                _summary_n_chunks, _summary_chunk_size, latent.shape[-1]
            )
            conditional_mean_chunks, conditional_variance_chunks = jax.lax.map(
                _chunk_moments, latent_chunks
            )
            conditional_mean = conditional_mean_chunks.reshape(
                latent.shape[0], -1
            )  # (P, G)
            conditional_variance = jnp.maximum(
                conditional_variance_chunks.reshape(latent.shape[0], -1), 0.0
            )  # (P, G)
            conditional_sd = jnp.sqrt(jnp.maximum(conditional_variance, 1e-15))

            weighted_mean = jnp.sum(
                local_weights[:, None] * conditional_mean, axis=0
            )
            weighted_second = jnp.sum(
                local_weights[:, None]
                * (conditional_variance + conditional_mean * conditional_mean),
                axis=0,
            )
            weighted_within = jnp.sum(
                local_weights[:, None] * conditional_variance, axis=0
            )

            positive = local_weights[:, None] > 0.0
            lower_bound = jax.lax.pmin(
                jnp.min(
                    jnp.where(
                        positive,
                        conditional_mean - 12.0 * conditional_sd,
                        jnp.inf,
                    ),
                    axis=0,
                ),
                axis_name="device",
            )
            upper_bound = jax.lax.pmax(
                jnp.max(
                    jnp.where(
                        positive,
                        conditional_mean + 12.0 * conditional_sd,
                        -jnp.inf,
                    ),
                    axis=0,
                ),
                axis_name="device",
            )

            def mixture_cdf_single(threshold: jax.Array) -> jax.Array:
                standardized = (
                    threshold[None, :] - conditional_mean
                ) / conditional_sd
                local_cdf = jnp.sum(
                    local_weights[:, None]
                    * jax.scipy.special.ndtr(standardized),
                    axis=0,
                )
                return jax.lax.psum(local_cdf, axis_name="device")

            def mixture_cdf_batched(threshold: jax.Array) -> jax.Array:
                standardized = (
                    threshold[:, None, :] - conditional_mean[None, :, :]
                ) / conditional_sd[None, :, :]
                local_cdf = jnp.sum(
                    local_weights[None, :, None]
                    * jax.scipy.special.ndtr(standardized),
                    axis=1,
                )
                return jax.lax.psum(local_cdf, axis_name="device")

            def mixture_quantiles_all_levels() -> jax.Array:
                low0 = jnp.broadcast_to(
                    lower_bound[None, :], (n_levels, lower_bound.shape[0])
                )
                high0 = jnp.broadcast_to(
                    upper_bound[None, :], (n_levels, upper_bound.shape[0])
                )

                def bisect_body(_, bounds):
                    low, high = bounds
                    midpoint = 0.5 * (low + high)
                    global_cdf = mixture_cdf_batched(midpoint)
                    below = global_cdf < levels[:, None]
                    return (
                        jnp.where(below, midpoint, low),
                        jnp.where(below, high, midpoint),
                    )

                low, high = jax.lax.fori_loop(
                    0, 42, bisect_body, (low0, high0)
                )
                return 0.5 * (low + high)

            quantiles = mixture_quantiles_all_levels()
            cdf_at_quantiles = mixture_cdf_batched(quantiles)
            pit = mixture_cdf_single(truth_values)
            return (
                weighted_mean,
                weighted_second,
                weighted_within,
                quantiles,
                cdf_at_quantiles,
                pit,
            )

        self._init = jax.pmap(initialise_local, devices=self.devices)
        self._loglik = jax.pmap(
            loglik_local,
            in_axes=(0, None, None, None),
            devices=self.devices,
        )
        self._pcn = jax.pmap(
            pcn_local,
            in_axes=(0, 0, 0, None, None, None, None),
            devices=self.devices,
        )
        self._summary_extended = jax.pmap(
            summary_extended_local,
            in_axes=(0, 0, None, None, None, None),
            axis_name="device",
            devices=self.devices,
        )

    def initialise(self, seed: int) -> jax.Array:
        keys = jax.random.split(jax.random.PRNGKey(seed), self.n_devices)
        result = self._init(keys)
        result.block_until_ready()
        return result

    def loglik(
        self,
        latent: jax.Array,
        obs_indices: np.ndarray,
        y_padded: np.ndarray,
        active: np.ndarray,
    ) -> jax.Array:
        result = self._loglik(latent, obs_indices, y_padded, active)
        result.block_until_ready()
        return result

    def rejuvenate(
        self,
        latent: jax.Array,
        loglik: jax.Array,
        seed: int,
        obs_indices: np.ndarray,
        y_padded: np.ndarray,
        active: np.ndarray,
        beta: float,
    ) -> tuple[jax.Array, jax.Array, float]:
        keys = jax.random.split(jax.random.PRNGKey(seed), self.n_devices)
        latent, loglik, local_acceptance = self._pcn(
            latent,
            loglik,
            keys,
            obs_indices,
            y_padded,
            active,
            np.float64(beta),
        )
        loglik.block_until_ready()
        return latent, loglik, float(np.mean(np.asarray(local_acceptance)))

    def posterior_summary_extended(
        self,
        latent: jax.Array,
        weights: np.ndarray,
        obs_indices: np.ndarray,
        y_padded: np.ndarray,
        active: np.ndarray,
        truth: np.ndarray,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """Moments plus all 10 precommitted equal-tail quantiles, and PIT.

        Same return convention as
        ``ExactGpnGpuBackend.posterior_summary_extended``: ``(mean, variance,
        within_variance, quantiles, cdf_at_quantiles, pit)`` where
        ``quantiles``/``cdf_at_quantiles`` have shape
        ``(len(EXTENDED_QUANTILE_LEVELS), n_candidates)`` and ``pit`` has
        shape ``(n_candidates,)``.
        """
        local_weights = weights.reshape(self.n_devices, self.local_particles)
        result = self._summary_extended(
            latent, local_weights, obs_indices, y_padded, active, truth
        )
        mean_sum, second_sum, within_sum = [
            np.sum(np.asarray(result[index]), axis=0) for index in range(3)
        ]
        quantiles = np.asarray(result[3])[0]
        cdf_at_quantiles = np.asarray(result[4])[0]
        pit = np.asarray(result[5])[0]
        variance = np.maximum(second_sum - mean_sum * mean_sum, 0.0)
        return (
            mean_sum,
            variance,
            within_sum,
            quantiles,
            cdf_at_quantiles,
            pit,
        )

    def host_particles(self, latent: jax.Array) -> np.ndarray:
        return np.asarray(latent).reshape(self.n_particles, self.state_dim)

    def shard_particles(self, particles: np.ndarray) -> jax.Array:
        shaped = np.asarray(particles, dtype=np.float64).reshape(
            self.n_devices, self.local_particles, self.state_dim
        )
        return jax.device_put(shaped, self.particle_sharding)
