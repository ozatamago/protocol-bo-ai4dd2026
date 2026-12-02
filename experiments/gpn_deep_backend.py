#!/usr/bin/env python3
"""U14 depth-general GPN backend: ``DeepGpnGpuBackend``.

Implements the whitened-parameterisation depth-D GP network precommitted in
``U13_U14_PLAN.md`` ("Depth-general backend (`gpn_deep_backend.py`)") and the
task shared context, as a drop-in replacement carrying EXACTLY the
duck-typed interface ``assimilate()`` (from
``u11_exact_gpn_ucb_initial_design``) and the U13 driver expect:
``initialise``, ``loglik``, ``rejuvenate``, ``posterior_summary_extended``,
``host_particles``, ``shard_particles``, plus the attributes
``n_particles``, ``local_particles``, ``n_devices``, ``grid_size``,
``pcn_steps``. Unlike ``u13_rff_backend.RffGpnGpuBackend``, this backend also
exposes a cheap ``posterior_moments`` (mean/variance only, no quantile/PIT
bisection) for callers such as a per-round UCB acquisition loop that never
consume quantiles or PIT; a plain (non-extended) ``posterior_summary`` is
still not implemented since nothing here calls it.

Model (all layers RBF, precommitted hypers: every amplitude 0.70, layer-1
lengthscale 1.0 on the fixed warped input, every later layer's lengthscale
0.50 on the previous layer's output, kernel_jitter 1e-8 throughout)::

    h_1 = L_1 @ xi_1                                   (xi_1 ~ N(0, I_64))
    h_k = chol(RBF(h_{k-1}, amp_k, ls_k) + jitter I) @ xi_k    for k = 2..D-1
    truth | h_{D-1} ~ GP(0, RBF(h_{D-1}, amp_D, ls_D))          (last layer)

Whitened particle state: ``xi = (xi_1, ..., xi_{D-1})``, each ``xi_k`` a
64-dim standard normal, concatenated into one ``(D-1)*64``-dim vector per
particle (this is what ``grid_size`` measures here -- following
``u13_rff_backend``'s precedent of ``grid_size`` meaning *state width*, with
the candidate count exposed separately as ``n_candidates``). Because every
``xi_k`` is iid standard normal *by construction*, regardless of the
data-dependent covariance used to build ``h_k`` from it, the pCN proposal is
the trivial isotropic ``sqrt(1-beta^2)*xi + beta*N(0,I)`` at every depth --
no conditional-prior redraw, exactly as in ``u13_rff_backend``. The final
layer (``h_{D-1} -> truth``) stays Rao-Blackwellised exactly as
``ExactGpnGpuBackend`` Rao-Blackwellises its second layer conditional on the
first-layer draw: ``loglik_from_h``/``summary_extended_local`` below are
line-for-line ports of
``u11_exact_gpn_ucb_initial_design.ExactGpnGpuBackend``'s
``loglik_local``/``summary_extended_local``, with the exact-backend's
``latent`` (which *is* the first-layer draw there) replaced by ``h_last``
computed from the whitened state via ``pushforward_h`` below. For depth=2
this reduces to exactly that model: ``pushforward_h`` has no inner-layer
loop iterations, so ``h_last = h_1 = L_1 @ xi_1`` -- distributionally
identical to ``ExactGpnGpuBackend`` (different RNG stream: ``initialise``
here draws the whitened ``xi_1`` directly rather than
``ExactGpnGpuBackend.initialise_local``'s ``white @ first_chol.T``, so only
statistical agreement is expected, not bit-identity).

Memory (the reason for chunking): each inner-layer step needs one
per-particle 64x64 covariance/Cholesky pair. At the production particle
count (65,536 local particles on one V100) a single such ``(P, 64, 64)``
FP64 tensor is 65,536*64*64*8 bytes = ~2 GiB -- the exact OOM pattern
``u13_rff_backend.py`` hit at ``(P, 64, 64)`` FP64 and fixed with chunked
``jax.lax.map``. ``pushforward_h`` below applies the identical fix: it
processes particles in fixed-size chunks (target ~256 MiB per chunked
tensor, computed by ``compute_chunk_size`` using the same power-of-two
doubling search as ``u13_rff_backend``'s ``_summary_n_chunks`` loop) via
``jax.lax.map``, a sequential scan that never materialises all
``local_particles`` per-particle 64x64 factors at once, and recomputes the
whole pushforward from scratch on every pCN proposal (never stores
intermediate ``h_k`` layers across steps) -- matching the plan's "do not
store; recompute inside the fori_loop body". ``pushforward_h`` and
``compute_chunk_size`` are pure functions of their arguments (no closure
state), following ``u13_rff_backend.compute_features``'s precedent, so the
SAME code path is used both inside this backend's pmap'd closures
(production inference) and directly by external prior-predictive tests.

Structural conventions follow U11/U13 throughout: closures built in
``__init__`` capturing fixed hypers/constants, ``jax.pmap`` sharded over
every visible GPU with ``axis_name="device"`` for the global
(psum/pmin/pmax) reductions in the summary path, FP64 everywhere,
observations padded to ``u11...N_MAX = 20`` with an ``active`` mask, and
the same 42-step 10-level equal-tail bisection / PIT machinery as
``ExactGpnGpuBackend.posterior_summary_extended``.

Two empirical findings from self-testing this module, recorded here so a
later reader does not mistake either for a logic bug:

1. **Chunk-size floating-point sensitivity in the inner-layer pushforward
   (not a bug).** ``pushforward_h``'s chunk boundary is mathematically
   inert -- every particle's Cholesky is independent of every other
   particle regardless of how they are grouped into ``jax.lax.map`` chunks
   -- but is *numerically* not inert: the per-particle ``(G, G)`` RBF
   covariance matrices built from a GP-network hidden layer are severely
   ill-conditioned (condition numbers ~1e9-3e9 were measured on real
   layer-2 draws at the precommitted hypers, amplitude 0.70/lengthscale
   0.50/jitter 1e-8), and ``jnp.linalg.cholesky``'s underlying batched GPU
   kernel selects a different internal algorithm/block size depending on
   the batch size it is called with. Isolated on a FIXED covariance batch
   (independent of this module's own chunking logic): a single batched
   Cholesky call (batch 256) versus the identical 256 matrices factored one
   at a time via ``lax.map`` differ by up to relative 5% in individual
   factor entries, while both reconstruct the original matrix to the same
   ~1e-16 residual -- i.e. both are equally valid float64 Cholesky factors
   of the same matrix, just different specific factorizations, because the
   matrix is so ill-conditioned that many float64-valid factorizations
   exist far apart from each other. This is confirmed hardware/BLAS
   floating-point non-associativity, not an arithmetic error in this file:
   depth=2 (a pure per-row matmul, no Cholesky at all) reproduces to
   1e-15 regardless of chunking, and the SAME chunk size run twice is
   bit-identical (deterministic). Consequently, a single ``DeepGpnGpuBackend``
   instance is fully internally reproducible (it always uses the same
   ``chunk_size_local`` for every call), but a hypothetical single-chunk
   run of the same particles would differ from a many-chunk run of the
   same particles by up to ~1e-8 in ``h_{D-1}`` at depth 5 -- several orders
   above machine epsilon, but many orders below the SMC's own Monte Carlo
   noise floor (next point) and not a source of bias (chunking does not
   mix information across particles).
2. **The D=2 vs ExactGpnGpuBackend equivalence check has a real,
   quantified Monte Carlo noise floor.** Because the two backends draw
   from independent RNG streams, a full 65,536-particle, 8-observation,
   6-resample SMC trajectory run under two different inference seeds on
   the SAME backend (``ExactGpnGpuBackend`` against itself) differs by as
   much as 0.024 in posterior mean and 0.040 in the quantiles at this
   grid/observation configuration -- comparable to or larger than the
   ExactGpnGpuBackend-vs-DeepGpnGpuBackend(depth=2) gap measured at fixed
   seeds. Resampling-induced particle-path degeneracy, not the raw
   particle count, sets this floor. See the depth-2 equivalence self-test
   for the measured numbers.
"""

from __future__ import annotations

import math
import os
from typing import Sequence

os.environ.setdefault("JAX_ENABLE_X64", "true")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402
import numpy as np  # noqa: E402

from u11_exact_gpn_ucb_initial_design import (  # noqa: E402
    EXTENDED_QUANTILE_LEVELS,
    N_MAX,
    rbf_covariance,
    stable_cholesky,
)

LOG2PI = math.log(2.0 * math.pi)


def compute_chunk_size(
    n_particles: int, n_candidates: int, target_bytes: int = 256 * 1024 * 1024
) -> int:
    """Largest power-of-two-derived divisor of ``n_particles`` whose
    per-chunk ``(chunk, n_candidates, n_candidates)`` FP64 tensor is <=
    ``target_bytes``. Same doubling search as
    ``u13_rff_backend.py``'s ``_summary_n_chunks`` loop; if ``n_particles``
    is not evenly divisible past some point the search simply stops there
    (the returned chunk size always exactly divides ``n_particles``).
    """
    bytes_per_particle = 8 * n_candidates * n_candidates
    max_chunk = (
        max(1, target_bytes // bytes_per_particle)
        if bytes_per_particle > 0
        else n_particles
    )
    n_chunks = 1
    chunk_size = n_particles
    while (
        chunk_size > max_chunk
        and n_chunks < n_particles
        and n_particles % (n_chunks * 2) == 0
    ):
        n_chunks *= 2
        chunk_size = n_particles // n_chunks
    return chunk_size


def pushforward_h(
    state: jax.Array,
    first_cholesky: jax.Array,
    inner_amplitudes: jax.Array,
    inner_lengthscales: jax.Array,
    jitter: float,
    n_candidates: int,
    depth: int,
    chunk_size: int,
) -> jax.Array:
    """Whitened state ``(P, (depth-1)*n_candidates)`` -> ``h_{D-1}`` ``(P, n_candidates)``.

    Pure function of its arguments (no closure state) -- see the module
    docstring's "Memory" paragraph. ``inner_amplitudes``/``inner_lengthscales``
    have length ``depth-2`` (one entry per inner layer k=2..D-1, in that
    order); for ``depth==2`` they are length-0 and the inner loop below never
    executes, so ``h_last`` is exactly ``h_1 = state[:, :G] @ first_cholesky.T``.
    ``depth`` and ``chunk_size`` are ordinary Python ints (static under
    ``jit``/``pmap`` tracing), so the ``range(depth - 2)`` loop unrolls into
    a fixed sequence of per-layer Cholesky steps.
    """
    G = n_candidates
    total_particles = state.shape[0]
    first_chol_T = first_cholesky.T
    eye_g = jnp.eye(G, dtype=state.dtype)

    def chunk_fn(state_chunk: jax.Array) -> jax.Array:
        h = state_chunk[:, 0:G] @ first_chol_T
        for k in range(depth - 2):
            xi_k = state_chunk[:, (k + 1) * G : (k + 2) * G]
            amplitude = inner_amplitudes[k]
            lengthscale = inner_lengthscales[k]
            difference = h[:, :, None] - h[:, None, :]
            covariance = (amplitude**2) * jnp.exp(
                -0.5 * (difference / lengthscale) ** 2
            ) + jitter * eye_g[None, :, :]
            cholesky = jnp.linalg.cholesky(covariance)
            h = jnp.einsum("pij,pj->pi", cholesky, xi_k)
        return h

    if chunk_size >= total_particles:
        return chunk_fn(state)
    n_chunks = total_particles // chunk_size
    chunks = state.reshape(n_chunks, chunk_size, state.shape[-1])
    h_chunks = jax.lax.map(chunk_fn, chunks)
    return h_chunks.reshape(total_particles, G)


def _broadcast_per_layer(value: Sequence[float] | float, depth: int, name: str) -> np.ndarray:
    if np.isscalar(value):
        return np.full(depth, float(value), dtype=np.float64)
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (depth,):
        raise ValueError(
            f"{name} must be a scalar or a length-{depth} sequence, got shape {array.shape}"
        )
    return array


def draw_deep_teacher(
    warped_x: np.ndarray,
    depth: int,
    amplitude: float,
    layer1_lengthscale: float,
    inner_lengthscale: float,
    jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact precommitted RNG-order teacher draw (task shared context).

    ``rng = np.random.default_rng(teacher_seed)``; ``stable_cholesky`` with
    jitter at every layer::

        h = chol(RBF(warped_x, amplitude, layer1_lengthscale)) @ rng.normal(size=64)
        for k = 2..D-1: h = chol(RBF(h, amplitude, inner_lengthscale)) @ rng.normal(size=64)
        truth = chol(RBF(h, amplitude, inner_lengthscale)) @ rng.normal(size=64)
        noise = np.random.default_rng(noise_seed).normal(scale=noise_std, size=64)

    For D=2 this is byte-identical to
    ``u13_matched_calibration.draw_matched_teacher``'s F1 path (both draw
    ``first_cholesky @ rng.normal(...)`` then ``second_cholesky @
    rng.normal(...)`` from the same stream). Returns ``(h_last, truth,
    noise, hidden_stack)`` where ``hidden_stack`` has shape
    ``(depth-1, len(warped_x))`` and ``hidden_stack[-1] == h_last``.
    """
    if depth < 2:
        raise ValueError(f"depth must be >= 2, got {depth}")
    rng = np.random.default_rng(teacher_seed)
    grid = len(warped_x)
    first_covariance = rbf_covariance(warped_x, amplitude, layer1_lengthscale)
    first_cholesky, _ = stable_cholesky(first_covariance, jitter)
    h = first_cholesky @ rng.normal(size=grid)
    hidden = [h.copy()]
    for _ in range(2, depth):
        inner_covariance = rbf_covariance(h, amplitude, inner_lengthscale)
        inner_cholesky, _ = stable_cholesky(inner_covariance, jitter)
        h = inner_cholesky @ rng.normal(size=grid)
        hidden.append(h.copy())
    last_covariance = rbf_covariance(h, amplitude, inner_lengthscale)
    last_cholesky, _ = stable_cholesky(last_covariance, jitter)
    truth = last_cholesky @ rng.normal(size=grid)
    noise = np.random.default_rng(noise_seed).normal(scale=noise_std, size=grid)
    hidden_stack = np.asarray(hidden, dtype=np.float64)
    return h, truth, noise, hidden_stack


class DeepGpnGpuBackend:
    """JAX kernels for a depth-D whitened GP network, RB last layer, multi-GPU SMC."""

    def __init__(
        self,
        warped_x: np.ndarray,
        depth: int,
        amplitudes: Sequence[float] | float,
        lengthscales: Sequence[float] | float,
        noise_variance: float,
        kernel_jitter: float,
        n_particles: int,
        pcn_steps: int,
        *,
        chunk_target_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        """``amplitudes``/``lengthscales`` are each either a scalar
        (broadcast to all ``depth`` layers) or a length-``depth`` sequence,
        indexed 1-based-layer-minus-one: index 0 is layer 1's hyperparameter
        (applied to the fixed ``warped_x`` input), indices ``1..depth-2``
        are the ``depth-2`` inner layers' hyperparameters (layer k uses
        index ``k-1``), and index ``depth-1`` is the last (RB'd) layer's
        hyperparameter. The precommitted U14 families pass
        ``amplitudes=0.70`` (scalar, broadcasts) and
        ``lengthscales=[1.0] + [0.50]*(depth-1)``.
        """
        if depth < 2:
            raise ValueError(f"depth must be >= 2, got {depth}")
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
        self.depth = int(depth)
        self.n_candidates = int(warped_x.shape[0])
        # Following u13_rff_backend's precedent: grid_size is the *state
        # width* (the host_particles/shard_particles reshape target), not
        # the candidate-grid size -- those differ here, so the candidate
        # count is exposed separately as n_candidates.
        self.grid_size = (self.depth - 1) * self.n_candidates
        self.pcn_steps = pcn_steps
        self.particle_sharding = NamedSharding(
            Mesh(np.asarray(devices), ("device",)), P("device")
        )

        amp_arr = _broadcast_per_layer(amplitudes, self.depth, "amplitudes")
        ls_arr = _broadcast_per_layer(lengthscales, self.depth, "lengthscales")
        self.amplitudes = amp_arr
        self.lengthscales = ls_arr

        first_amplitude = float(amp_arr[0])
        first_lengthscale = float(ls_arr[0])
        first_covariance = rbf_covariance(warped_x, first_amplitude, first_lengthscale)
        first_cholesky_np, first_jitter_used = stable_cholesky(
            first_covariance, kernel_jitter
        )
        self.first_jitter_used = first_jitter_used
        first_cholesky = jnp.asarray(first_cholesky_np, dtype=jnp.float64)

        last_amplitude = float(amp_arr[-1])
        last_lengthscale = float(ls_arr[-1])
        sf2_sq = last_amplitude**2
        ell2 = last_lengthscale
        noise_var = float(noise_variance)
        jitter_const = float(kernel_jitter)

        inner_amplitudes = jnp.asarray(
            amp_arr[1:-1] if self.depth > 2 else np.zeros(0), dtype=jnp.float64
        )
        inner_lengthscales = jnp.asarray(
            ls_arr[1:-1] if self.depth > 2 else np.zeros(0), dtype=jnp.float64
        )
        candidate_count = self.n_candidates
        depth_static = self.depth

        # Stash everything sample_prior_h needs to call pushforward_h
        # directly, outside any pmap'd closure.
        self._first_cholesky = first_cholesky
        self._inner_amplitudes = inner_amplitudes
        self._inner_lengthscales = inner_lengthscales
        self._jitter_const = jitter_const

        chunk_size_local = compute_chunk_size(
            self.local_particles, candidate_count, chunk_target_bytes
        )
        self.chunk_size_local = chunk_size_local

        def pushforward(state: jax.Array) -> jax.Array:
            return pushforward_h(
                state,
                first_cholesky,
                inner_amplitudes,
                inner_lengthscales,
                jitter_const,
                candidate_count,
                depth_static,
                chunk_size_local,
            )

        def covariance_from_difference(difference: jax.Array) -> jax.Array:
            return sf2_sq * jnp.exp(-0.5 * (difference / ell2) ** 2)

        eye_max = jnp.eye(N_MAX, dtype=jnp.float64)
        levels = jnp.asarray(EXTENDED_QUANTILE_LEVELS, dtype=jnp.float64)
        n_levels = levels.shape[0]

        def loglik_from_h(
            h_last: jax.Array,
            obs_indices: jax.Array,
            y_padded: jax.Array,
            active: jax.Array,
        ) -> jax.Array:
            """Line-for-line port of ExactGpnGpuBackend.loglik_local, with
            ``latent`` (the exact backend's first-layer draw) replaced by
            ``h_last`` (this backend's pushed-forward last hidden layer)."""
            z_obs = h_last[:, obs_indices]
            difference = z_obs[:, :, None] - z_obs[:, None, :]
            covariance = covariance_from_difference(difference)
            pair_mask = active[None, :, None] * active[None, None, :]
            covariance = covariance * pair_mask
            diagonal = (noise_var + jitter_const) * active + (1.0 - active)
            covariance = covariance + eye_max[None, :, :] * diagonal[None, :, None]
            cholesky = jnp.linalg.cholesky(covariance)
            rhs = jnp.broadcast_to(
                y_padded[None, :, None], (h_last.shape[0], N_MAX, 1)
            )
            solved = jax.scipy.linalg.solve_triangular(
                cholesky, rhs, lower=True
            )[..., 0]
            quadratic = jnp.sum(solved * solved, axis=1)
            logdet = 2.0 * jnp.sum(
                jnp.log(jnp.diagonal(cholesky, axis1=1, axis2=2)), axis=1
            )
            return -0.5 * (quadratic + logdet + jnp.sum(active) * LOG2PI)

        def loglik_local(
            state: jax.Array,
            obs_indices: jax.Array,
            y_padded: jax.Array,
            active: jax.Array,
        ) -> jax.Array:
            h_last = pushforward(state)
            return loglik_from_h(h_last, obs_indices, y_padded, active)

        def initialise_local(key: jax.Array) -> jax.Array:
            return jax.random.normal(
                key, (self.local_particles, self.grid_size), dtype=jnp.float64
            )

        def pcn_local(
            state: jax.Array,
            loglik: jax.Array,
            key: jax.Array,
            obs_indices: jax.Array,
            y_padded: jax.Array,
            active: jax.Array,
            beta: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            """Isotropic whitened pCN: no covariance factor (prior is
            standard normal by construction). Recomputes the full
            pushforward from scratch inside ``loglik_local`` on every
            proposal -- never stores per-particle 64x64 factors across
            steps (see the module docstring's "Memory" paragraph)."""
            shrink = jnp.sqrt(1.0 - beta * beta)

            def body(_, carry):
                current, current_loglik, state_key, accepted_total = carry
                state_key, normal_key, uniform_key = jax.random.split(state_key, 3)
                white = jax.random.normal(
                    normal_key, current.shape, dtype=jnp.float64
                )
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

            state, loglik, _, accepted_total = jax.lax.fori_loop(
                0,
                self.pcn_steps,
                body,
                (state, loglik, key, jnp.asarray(0.0, dtype=jnp.float64)),
            )
            return state, loglik, accepted_total / (
                self.pcn_steps * state.shape[0]
            )

        def moments_local(
            state: jax.Array,
            local_weights: jax.Array,
            obs_indices: jax.Array,
            y_padded: jax.Array,
            active: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            """Mean/variance only -- line-for-line port of
            ``ExactGpnGpuBackend.moments_local``, with ``latent`` replaced
            by ``h_last = pushforward(state)``. Stops before the
            quantile/PIT bisection that ``summary_extended_local`` below
            performs, for callers (e.g. the per-round UCB acquisition loop)
            that only need the posterior mean/variance and would otherwise
            pay for 42 unused bisection iterations every round."""
            h_last = pushforward(state)
            z_obs = h_last[:, obs_indices]
            difference_oo = z_obs[:, :, None] - z_obs[:, None, :]
            covariance = covariance_from_difference(difference_oo)
            pair_mask = active[None, :, None] * active[None, None, :]
            covariance = covariance * pair_mask
            diagonal = (noise_var + jitter_const) * active + (1.0 - active)
            covariance = covariance + eye_max[None, :, :] * diagonal[None, :, None]
            cholesky = jnp.linalg.cholesky(covariance)

            difference_xo = h_last[:, :, None] - z_obs[:, None, :]
            cross_covariance = covariance_from_difference(difference_xo)
            cross_covariance = cross_covariance * active[None, None, :]
            rhs = jnp.broadcast_to(
                y_padded[None, :, None], (h_last.shape[0], N_MAX, 1)
            )
            intermediate = jax.scipy.linalg.solve_triangular(
                cholesky, rhs, lower=True
            )
            alpha = jax.scipy.linalg.solve_triangular(
                jnp.swapaxes(cholesky, 1, 2), intermediate, lower=False
            )[..., 0]
            conditional_mean = jnp.einsum("pmn,pn->pm", cross_covariance, alpha)
            whitened_cross = jax.scipy.linalg.solve_triangular(
                cholesky,
                jnp.swapaxes(cross_covariance, 1, 2),
                lower=True,
            )
            conditional_variance = jnp.maximum(
                sf2_sq - jnp.sum(whitened_cross * whitened_cross, axis=1),
                0.0,
            )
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
            return weighted_mean, weighted_second, weighted_within

        def summary_extended_local(
            state: jax.Array,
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
            """Line-for-line port of
            ExactGpnGpuBackend.summary_extended_local: moments, all 10
            precommitted equal-tail mixture quantiles, and PIT, with
            ``latent`` replaced by ``h_last = pushforward(state)``. Every
            reduction/bisection step below is byte-identical logic to the
            exact backend's; only the source of the per-particle "first
            layer" draw differs."""
            h_last = pushforward(state)
            z_obs = h_last[:, obs_indices]
            difference_oo = z_obs[:, :, None] - z_obs[:, None, :]
            covariance = covariance_from_difference(difference_oo)
            pair_mask = active[None, :, None] * active[None, None, :]
            covariance = covariance * pair_mask
            diagonal = (noise_var + jitter_const) * active + (1.0 - active)
            covariance = covariance + eye_max[None, :, :] * diagonal[None, :, None]
            cholesky = jnp.linalg.cholesky(covariance)

            difference_xo = h_last[:, :, None] - z_obs[:, None, :]
            cross_covariance = covariance_from_difference(difference_xo)
            cross_covariance = cross_covariance * active[None, None, :]
            rhs = jnp.broadcast_to(
                y_padded[None, :, None],
                (h_last.shape[0], N_MAX, 1),
            )
            intermediate = jax.scipy.linalg.solve_triangular(
                cholesky, rhs, lower=True
            )
            alpha = jax.scipy.linalg.solve_triangular(
                jnp.swapaxes(cholesky, 1, 2), intermediate, lower=False
            )[..., 0]
            conditional_mean = jnp.einsum("pmn,pn->pm", cross_covariance, alpha)
            whitened_cross = jax.scipy.linalg.solve_triangular(
                cholesky,
                jnp.swapaxes(cross_covariance, 1, 2),
                lower=True,
            )
            conditional_variance = jnp.maximum(
                sf2_sq - jnp.sum(whitened_cross * whitened_cross, axis=1),
                0.0,
            )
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
        self._moments = jax.pmap(
            moments_local,
            in_axes=(0, 0, None, None, None),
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

    def posterior_moments(
        self,
        latent: jax.Array,
        weights: np.ndarray,
        obs_indices: np.ndarray,
        y_padded: np.ndarray,
        active: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Mean/variance only, no quantiles/PIT -- the cheap counterpart to
        ``posterior_summary_extended`` below, paralleling
        ``ExactGpnGpuBackend.posterior_moments``. Intended for callers (e.g.
        a per-round UCB acquisition loop) that never consume quantiles or
        PIT and would otherwise pay for the 42-iteration bisection every
        round for no benefit."""
        local_weights = weights.reshape(self.n_devices, self.local_particles)
        result = self._moments(latent, local_weights, obs_indices, y_padded, active)
        mean_sum, second_sum, within_sum = [
            np.sum(np.asarray(value), axis=0) for value in result
        ]
        variance = np.maximum(second_sum - mean_sum * mean_sum, 0.0)
        return mean_sum, variance, within_sum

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
        """Same return convention as
        ``ExactGpnGpuBackend.posterior_summary_extended``: ``(mean,
        variance, within_variance, quantiles, cdf_at_quantiles, pit)`` where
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
        return np.asarray(latent).reshape(self.n_particles, self.grid_size)

    def shard_particles(self, particles: np.ndarray) -> jax.Array:
        shaped = np.asarray(particles, dtype=np.float64).reshape(
            self.n_devices, self.local_particles, self.grid_size
        )
        return jax.device_put(shaped, self.particle_sharding)

    def sample_prior_h(self, key: jax.Array, n_samples: int | None = None) -> np.ndarray:
        """Push ``n_samples`` (default ``self.n_particles``) fresh whitened
        prior draws through to ``h_{D-1}``. Test utility only: runs eagerly
        on the default device (no ``pmap`` sharding, no dependence on
        ``self.local_particles``), calling the SAME pure ``pushforward_h``
        used inside the production pmap'd closures. Returns a host
        ``(n_samples, n_candidates)`` array.
        """
        n = self.n_particles if n_samples is None else int(n_samples)
        state = jax.random.normal(key, (n, self.grid_size), dtype=jnp.float64)
        chunk_size = compute_chunk_size(n, self.n_candidates, 256 * 1024 * 1024)
        h_last = pushforward_h(
            state,
            self._first_cholesky,
            self._inner_amplitudes,
            self._inner_lengthscales,
            self._jitter_const,
            self.n_candidates,
            self.depth,
            chunk_size,
        )
        h_last.block_until_ready()
        return np.asarray(h_last)
