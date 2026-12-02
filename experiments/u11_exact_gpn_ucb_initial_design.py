#!/usr/bin/env python3
"""Exact-on-grid depth-2 GPN UCB with multi-GPU Rao--Blackwellised SMC.

This experiment reuses the fixed teacher, candidate grid, and noise realization
from U10, but removes random-feature approximation from the learner:

    f1 ~ GP(0, k1),  f2 ~ GP(0, k2),  G(x) = f2(f1(x)).

On the 64-point candidate grid, each particle carries an exact draw of the
first-layer GP marginal.  Conditional on that draw, the second-layer GP is
integrated analytically.  Thus only the non-Gaussian first-layer posterior is
approximated by SMC.  Particles are sharded over every visible GPU; ESS and
systematic resampling are global across all shards.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("JAX_ENABLE_X64", "true")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/cx-bayes-matplotlib")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402


THIS_FILE = Path(__file__).resolve()
EXPERIMENT_ROOT = THIS_FILE.parents[1]
DEFAULT_SOURCE = (
    EXPERIMENT_ROOT
    / "results"
    / "u10_gpn_ucb_initial_design"
    / "u10_gpn_ucb_initial_design.json"
)
DEFAULT_OUTPUT = EXPERIMENT_ROOT / "results" / "u11_exact_gpn_ucb_initial_design"
N_MAX = 20
LOG2PI = math.log(2.0 * math.pi)

# Precommitted U13 equal-tail quantile levels (10), in reporting order.
# 50/80/90/95/99% central bands are formed from adjacent pairs of these.
EXTENDED_QUANTILE_LEVELS: tuple[float, ...] = (
    0.005,
    0.025,
    0.05,
    0.10,
    0.25,
    0.75,
    0.90,
    0.95,
    0.975,
    0.995,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-json", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--particles", type=int, default=262144)
    parser.add_argument("--initial-designs", default="1,2,4")
    parser.add_argument("--total-observations", type=int, default=20)
    parser.add_argument("--ess-fraction", type=float, default=0.65)
    parser.add_argument("--pcn-steps", type=int, default=24)
    parser.add_argument("--pcn-beta", type=float, default=0.30)
    parser.add_argument("--first-amplitude", type=float, default=0.70)
    parser.add_argument("--second-amplitude", type=float, default=0.70)
    parser.add_argument("--second-lengthscale", type=float, default=0.50)
    parser.add_argument("--kernel-jitter", type=float, default=1e-8)
    parser.add_argument("--inference-seed", type=int, default=202608192)
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--dpi", type=int, default=105)
    parser.add_argument("--frame-ms", type=int, default=650)
    args = parser.parse_args()
    args.initial_designs = tuple(
        int(value.strip()) for value in args.initial_designs.split(",") if value.strip()
    )
    if not args.initial_designs or any(value not in (1, 2, 4) for value in args.initial_designs):
        parser.error("--initial-designs must be a comma-separated subset of 1,2,4")
    if not (4 <= args.total_observations <= N_MAX):
        parser.error(f"--total-observations must be in [4,{N_MAX}]")
    if not (0.0 < args.ess_fraction < 1.0):
        parser.error("--ess-fraction must be in (0,1)")
    if not (0.0 < args.pcn_beta < 1.0):
        parser.error("--pcn-beta must be in (0,1)")
    return args


def rbf_covariance(values: np.ndarray, amplitude: float, lengthscale: float) -> np.ndarray:
    difference = values[:, None] - values[None, :]
    return amplitude**2 * np.exp(-0.5 * (difference / lengthscale) ** 2)


def matern_covariance(
    values: np.ndarray, amplitude: float, lengthscale: float, kind: str
) -> np.ndarray:
    """Matern 1/2, 3/2, or 5/2 covariance on scalar inputs, with r = |d|/ell.

    1/2: sf2*exp(-r); 3/2: sf2*(1+sqrt(3)r)*exp(-sqrt(3)r);
    5/2: sf2*(1+sqrt(5)r+5r^2/3)*exp(-sqrt(5)r).
    """
    difference = values[:, None] - values[None, :]
    r = np.abs(difference) / lengthscale
    sf2 = amplitude**2
    if kind == "matern12":
        return sf2 * np.exp(-r)
    if kind == "matern32":
        sqrt3 = math.sqrt(3.0)
        scaled = sqrt3 * r
        return sf2 * (1.0 + scaled) * np.exp(-scaled)
    if kind == "matern52":
        sqrt5 = math.sqrt(5.0)
        scaled = sqrt5 * r
        return sf2 * (1.0 + scaled + scaled * scaled / 3.0) * np.exp(-scaled)
    raise ValueError(
        f"Unknown Matern kind={kind!r}; expected one of "
        "'matern12','matern32','matern52'"
    )


def stable_cholesky(matrix: np.ndarray, initial_jitter: float) -> tuple[np.ndarray, float]:
    jitter = initial_jitter
    identity = np.eye(len(matrix), dtype=np.float64)
    for _ in range(8):
        try:
            return np.linalg.cholesky(matrix + jitter * identity), jitter
        except np.linalg.LinAlgError:
            jitter *= 10.0
    raise np.linalg.LinAlgError(f"Cholesky failed through jitter={jitter:g}")


def initial_indices(x: np.ndarray, n_initial: int) -> list[int]:
    if n_initial == 1:
        return [int(np.argmin(np.abs(x)))]
    targets = np.linspace(-0.92, 0.92, n_initial)
    selected: list[int] = []
    for target in targets:
        order = np.argsort(np.abs(x - target))
        selected.append(next(int(value) for value in order if int(value) not in selected))
    return selected


def padded_observations(
    observed: list[int], noisy_truth: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.zeros(N_MAX, dtype=np.int32)
    values = np.zeros(N_MAX, dtype=np.float64)
    active = np.zeros(N_MAX, dtype=np.float64)
    n = len(observed)
    indices[:n] = np.asarray(observed, dtype=np.int32)
    values[:n] = noisy_truth[np.asarray(observed, dtype=int)]
    active[:n] = 1.0
    return indices, values, active


class ExactGpnGpuBackend:
    """JAX kernels for an exact-on-grid two-layer GP network."""

    def __init__(
        self,
        first_cholesky: np.ndarray,
        second_amplitude: float,
        second_lengthscale: float,
        noise_variance: float,
        kernel_jitter: float,
        n_particles: int,
        pcn_steps: int,
        *,
        second_kernel: str = "rbf",
    ) -> None:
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
        self.grid_size = int(first_cholesky.shape[0])
        self.pcn_steps = pcn_steps
        self.particle_sharding = NamedSharding(
            Mesh(np.asarray(devices), ("device",)), P("device")
        )
        first_chol = jnp.asarray(first_cholesky, dtype=jnp.float64)
        sf2_sq = float(second_amplitude**2)
        ell2 = float(second_lengthscale)
        noise_var = float(noise_variance)
        jitter = float(kernel_jitter)

        if second_kernel == "rbf":
            def covariance_from_difference(difference: jax.Array) -> jax.Array:
                return sf2_sq * jnp.exp(-0.5 * (difference / ell2) ** 2)
        elif second_kernel == "matern12":
            def covariance_from_difference(difference: jax.Array) -> jax.Array:
                scaled = jnp.abs(difference) / ell2
                return sf2_sq * jnp.exp(-scaled)
        elif second_kernel == "matern32":
            sqrt3 = math.sqrt(3.0)

            def covariance_from_difference(difference: jax.Array) -> jax.Array:
                scaled = sqrt3 * jnp.abs(difference) / ell2
                return sf2_sq * (1.0 + scaled) * jnp.exp(-scaled)
        elif second_kernel == "matern52":
            sqrt5 = math.sqrt(5.0)

            def covariance_from_difference(difference: jax.Array) -> jax.Array:
                scaled = sqrt5 * jnp.abs(difference) / ell2
                return sf2_sq * (1.0 + scaled + scaled * scaled / 3.0) * jnp.exp(-scaled)
        else:
            raise ValueError(
                f"Unknown second_kernel={second_kernel!r}; expected one of "
                "'rbf','matern12','matern32','matern52'"
            )

        eye_max = jnp.eye(N_MAX, dtype=jnp.float64)
        levels = jnp.asarray(EXTENDED_QUANTILE_LEVELS, dtype=jnp.float64)
        n_levels = levels.shape[0]

        def loglik_local(
            latent: jax.Array,
            obs_indices: jax.Array,
            y_padded: jax.Array,
            active: jax.Array,
        ) -> jax.Array:
            z_obs = latent[:, obs_indices]
            difference = z_obs[:, :, None] - z_obs[:, None, :]
            covariance = covariance_from_difference(difference)
            pair_mask = active[None, :, None] * active[None, None, :]
            covariance = covariance * pair_mask
            diagonal = (noise_var + jitter) * active + (1.0 - active)
            covariance = covariance + eye_max[None, :, :] * diagonal[None, :, None]
            cholesky = jnp.linalg.cholesky(covariance)
            rhs = jnp.broadcast_to(
                y_padded[None, :, None],
                (latent.shape[0], N_MAX, 1),
            )
            solved = jax.scipy.linalg.solve_triangular(
                cholesky, rhs, lower=True
            )[..., 0]
            quadratic = jnp.sum(solved * solved, axis=1)
            logdet = 2.0 * jnp.sum(
                jnp.log(jnp.diagonal(cholesky, axis1=1, axis2=2)), axis=1
            )
            return -0.5 * (
                quadratic + logdet + jnp.sum(active) * LOG2PI
            )

        def initialise_local(key: jax.Array) -> jax.Array:
            white = jax.random.normal(
                key, (self.local_particles, self.grid_size), dtype=jnp.float64
            )
            return white @ first_chol.T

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
                prior_draw = white @ first_chol.T
                proposal = shrink * current + beta * prior_draw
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

        def moments_local(
            latent: jax.Array,
            local_weights: jax.Array,
            obs_indices: jax.Array,
            y_padded: jax.Array,
            active: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            z_obs = latent[:, obs_indices]
            difference_oo = z_obs[:, :, None] - z_obs[:, None, :]
            covariance = covariance_from_difference(difference_oo)
            pair_mask = active[None, :, None] * active[None, None, :]
            covariance = covariance * pair_mask
            diagonal = (noise_var + jitter) * active + (1.0 - active)
            covariance = covariance + eye_max[None, :, :] * diagonal[None, :, None]
            cholesky = jnp.linalg.cholesky(covariance)

            difference_xo = latent[:, :, None] - z_obs[:, None, :]
            cross_covariance = covariance_from_difference(difference_xo)
            cross_covariance = cross_covariance * active[None, None, :]
            rhs = jnp.broadcast_to(
                y_padded[None, :, None],
                (latent.shape[0], N_MAX, 1),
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

        def summary_local(
            latent: jax.Array,
            local_weights: jax.Array,
            obs_indices: jax.Array,
            y_padded: jax.Array,
            active: jax.Array,
        ) -> tuple[
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
        ]:
            """Moments and equal-tail quantiles of the Gaussian mixture."""
            z_obs = latent[:, obs_indices]
            difference_oo = z_obs[:, :, None] - z_obs[:, None, :]
            covariance = covariance_from_difference(difference_oo)
            pair_mask = active[None, :, None] * active[None, None, :]
            covariance = covariance * pair_mask
            diagonal = (noise_var + jitter) * active + (1.0 - active)
            covariance = covariance + eye_max[None, :, :] * diagonal[None, :, None]
            cholesky = jnp.linalg.cholesky(covariance)

            difference_xo = latent[:, :, None] - z_obs[:, None, :]
            cross_covariance = covariance_from_difference(difference_xo)
            cross_covariance = cross_covariance * active[None, None, :]
            rhs = jnp.broadcast_to(
                y_padded[None, :, None],
                (latent.shape[0], N_MAX, 1),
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
            lower = jax.lax.pmin(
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
            upper = jax.lax.pmax(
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

            def mixture_cdf(threshold: jax.Array) -> jax.Array:
                standardized = (
                    threshold[None, :] - conditional_mean
                ) / conditional_sd
                local_cdf = jnp.sum(
                    local_weights[:, None]
                    * jax.scipy.special.ndtr(standardized),
                    axis=0,
                )
                return jax.lax.psum(local_cdf, axis_name="device")

            def mixture_quantile(probability: float) -> jax.Array:
                def bisect_body(_, bounds):
                    low, high = bounds
                    midpoint = 0.5 * (low + high)
                    global_cdf = mixture_cdf(midpoint)
                    below = global_cdf < probability
                    return (
                        jnp.where(below, midpoint, low),
                        jnp.where(below, high, midpoint),
                    )

                low, high = jax.lax.fori_loop(
                    0, 42, bisect_body, (lower, upper)
                )
                return 0.5 * (low + high)

            lower_quantile = mixture_quantile(0.025)
            upper_quantile = mixture_quantile(0.975)
            return (
                weighted_mean,
                weighted_second,
                weighted_within,
                lower_quantile,
                upper_quantile,
                mixture_cdf(lower_quantile),
                mixture_cdf(upper_quantile),
            )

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
            """Moments, all 10 precommitted equal-tail mixture quantiles, and PIT.

            Generalises ``summary_local``'s fixed 2.5%/97.5% bisection to the
            full ``EXTENDED_QUANTILE_LEVELS`` vector, and additionally returns
            the mixture CDF evaluated at the teacher truth at every grid point
            (the PIT value).  Purely additive: does not call or mutate
            ``summary_local`` or any of its outputs.
            """
            z_obs = latent[:, obs_indices]
            difference_oo = z_obs[:, :, None] - z_obs[:, None, :]
            covariance = covariance_from_difference(difference_oo)
            pair_mask = active[None, :, None] * active[None, None, :]
            covariance = covariance * pair_mask
            diagonal = (noise_var + jitter) * active + (1.0 - active)
            covariance = covariance + eye_max[None, :, :] * diagonal[None, :, None]
            cholesky = jnp.linalg.cholesky(covariance)

            difference_xo = latent[:, :, None] - z_obs[:, None, :]
            cross_covariance = covariance_from_difference(difference_xo)
            cross_covariance = cross_covariance * active[None, None, :]
            rhs = jnp.broadcast_to(
                y_padded[None, :, None],
                (latent.shape[0], N_MAX, 1),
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
                """threshold shape (grid_size,) -> global CDF, same shape."""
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
                """threshold shape (n_levels, grid_size) -> same-shape CDF."""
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
        self._summary = jax.pmap(
            summary_local,
            in_axes=(0, 0, None, None, None),
            axis_name="device",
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
        local_weights = weights.reshape(self.n_devices, self.local_particles)
        result = self._moments(
            latent, local_weights, obs_indices, y_padded, active
        )
        mean_sum, second_sum, within_sum = [
            np.sum(np.asarray(value), axis=0) for value in result
        ]
        variance = np.maximum(second_sum - mean_sum * mean_sum, 0.0)
        return mean_sum, variance, within_sum

    def posterior_summary(
        self,
        latent: jax.Array,
        weights: np.ndarray,
        obs_indices: np.ndarray,
        y_padded: np.ndarray,
        active: np.ndarray,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """Integrate the conditional Gaussian mixture, including its quantiles."""
        local_weights = weights.reshape(self.n_devices, self.local_particles)
        result = self._summary(
            latent, local_weights, obs_indices, y_padded, active
        )
        mean_sum, second_sum, within_sum = [
            np.sum(np.asarray(result[index]), axis=0) for index in range(3)
        ]
        lower = np.asarray(result[3])[0]
        upper = np.asarray(result[4])[0]
        cdf_at_lower = np.asarray(result[5])[0]
        cdf_at_upper = np.asarray(result[6])[0]
        variance = np.maximum(second_sum - mean_sum * mean_sum, 0.0)
        return (
            mean_sum,
            variance,
            within_sum,
            lower,
            upper,
            cdf_at_lower,
            cdf_at_upper,
        )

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

        Returns ``(mean, variance, within_variance, quantiles, cdf_at_quantiles,
        pit)`` where ``quantiles`` and ``cdf_at_quantiles`` have shape
        ``(len(EXTENDED_QUANTILE_LEVELS), grid_size)`` in the order of
        ``EXTENDED_QUANTILE_LEVELS``, and ``pit`` has shape ``(grid_size,)``
        and equals the mixture CDF evaluated at ``truth``.  Additive: does not
        call or alter ``posterior_summary``.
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


def normalize_logweights(logweights: np.ndarray) -> tuple[np.ndarray, float]:
    shifted = logweights - float(np.max(logweights))
    weights = np.exp(shifted)
    weights /= np.sum(weights)
    ess = float(1.0 / np.sum(weights * weights))
    return weights, ess


def systematic_resample(weights: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    positions = (rng.random() + np.arange(len(weights))) / len(weights)
    cumulative = np.cumsum(weights)
    cumulative[-1] = 1.0
    return np.searchsorted(cumulative, positions).astype(np.int64)


def c_schedule(n_observations: int) -> float:
    return float(math.sqrt(math.log(n_observations + 2.0)))


def derive_stream_seed(
    inference_seed: int, n_initial: int, len_observed: int, purpose: int
) -> int:
    """Collision-resistant internal SMC RNG seed derivation.

    Pools ``(inference_seed, n_initial, len_observed, purpose)`` through
    ``numpy.random.SeedSequence`` instead of combining them with a small
    linear offset (the previous ``inference_seed + K*n_initial +
    len_observed`` scheme). A linear offset can alias: when a caller holds
    ``n_initial`` fixed across many runs and spaces ``inference_seed`` by a
    small constant step (as U13's replicate protocol does), two different
    (run, round) pairs can land on the exact same integer and therefore draw
    the identical resampling permutation / rejuvenation RNG stream, silently
    correlating supposedly-independent replicates. Seed pooling removes that
    failure mode without touching any top-level precommitted seed protocol.
    ``purpose`` distinguishes independent streams that would otherwise share
    the same (inference_seed, n_initial, len_observed) triple (e.g.
    resampling vs. pCN rejuvenation).
    """
    sequence = np.random.SeedSequence(
        [int(inference_seed), int(n_initial), int(len_observed), int(purpose)]
    )
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def assimilate(
    backend: ExactGpnGpuBackend,
    latent: jax.Array,
    old_loglik: np.ndarray,
    logweights: np.ndarray,
    observed: list[int],
    noisy_truth: np.ndarray,
    ess_fraction: float,
    pcn_beta: float,
    inference_seed: int,
    n_initial: int,
    resampling_count: int,
) -> tuple[jax.Array, np.ndarray, np.ndarray, float, float | None, int]:
    obs_indices, y_padded, active = padded_observations(observed, noisy_truth)
    loglik_device = backend.loglik(latent, obs_indices, y_padded, active)
    new_loglik = np.asarray(loglik_device).reshape(backend.n_particles)
    logweights = logweights + new_loglik - old_loglik
    weights, ess = normalize_logweights(logweights)
    acceptance = None
    if ess < ess_fraction * backend.n_particles:
        indices = systematic_resample(
            weights,
            derive_stream_seed(inference_seed, n_initial, len(observed), purpose=0),
        )
        particles = backend.host_particles(latent)[indices]
        latent = backend.shard_particles(particles)
        logweights = np.full(backend.n_particles, -math.log(backend.n_particles))
        weights = np.full(backend.n_particles, 1.0 / backend.n_particles)
        loglik_device = backend.loglik(latent, obs_indices, y_padded, active)
        latent, loglik_device, acceptance = backend.rejuvenate(
            latent,
            loglik_device,
            derive_stream_seed(inference_seed, n_initial, len(observed), purpose=1),
            obs_indices,
            y_padded,
            active,
            pcn_beta,
        )
        new_loglik = np.asarray(loglik_device).reshape(backend.n_particles)
        ess = float(backend.n_particles)
        resampling_count += 1
    return (
        latent,
        new_loglik,
        logweights,
        ess,
        acceptance,
        resampling_count,
    )


def run_trajectory(
    backend: ExactGpnGpuBackend,
    n_initial: int,
    x: np.ndarray,
    truth: np.ndarray,
    noisy_truth: np.ndarray,
    total_observations: int,
    ess_fraction: float,
    pcn_beta: float,
    inference_seed: int,
) -> dict[str, Any]:
    latent = backend.initialise(inference_seed)
    logweights = np.full(backend.n_particles, -math.log(backend.n_particles))
    old_loglik = np.zeros(backend.n_particles, dtype=np.float64)
    observed: list[int] = []
    initial = initial_indices(x, n_initial)
    resampling_count = 0
    last_acceptance = None
    for index in initial:
        observed.append(index)
        (
            latent,
            old_loglik,
            logweights,
            _,
            acceptance,
            resampling_count,
        ) = assimilate(
            backend,
            latent,
            old_loglik,
            logweights,
            observed,
            noisy_truth,
            ess_fraction,
            pcn_beta,
            inference_seed,
            n_initial,
            resampling_count,
        )
        if acceptance is not None:
            last_acceptance = acceptance

    acquired: list[int] = []
    frames: list[dict[str, Any]] = []
    true_maximum = float(np.max(truth))
    true_maximizer = int(np.argmax(truth))
    while len(observed) <= total_observations:
        weights, ess = normalize_logweights(logweights)
        obs_indices, y_padded, active = padded_observations(observed, noisy_truth)
        mean, variance, within_variance = backend.posterior_moments(
            latent, weights, obs_indices, y_padded, active
        )
        sd = np.sqrt(np.maximum(variance, 0.0))
        cn = c_schedule(len(observed))
        ucb = mean + cn * sd
        recommendation = int(np.argmax(mean))
        available = np.ones(len(x), dtype=bool)
        available[np.asarray(observed, dtype=int)] = False
        next_index = None
        if len(observed) < total_observations:
            candidates = np.flatnonzero(available)
            next_index = int(candidates[int(np.argmax(ucb[candidates]))])
        covered = (truth >= mean - 2.0 * sd) & (truth <= mean + 2.0 * sd)
        standardized = np.abs(truth - mean) / np.maximum(sd, 1e-12)
        frames.append(
            {
                "total_observations": int(len(observed)),
                "added": int(len(acquired)),
                "posterior_mean": mean.tolist(),
                "posterior_sd": sd.tolist(),
                "posterior_within_variance": within_variance.tolist(),
                "ucb": ucb.tolist(),
                "c_n": cn,
                "observed_indices": observed.copy(),
                "initial_indices": initial.copy(),
                "acquired_indices": acquired.copy(),
                "latest_index": acquired[-1] if acquired else None,
                "next_index": next_index,
                "recommendation_index": recommendation,
                "true_maximizer_index": true_maximizer,
                "rmse": float(np.sqrt(np.mean((mean - truth) ** 2))),
                "integrated_variance": float(np.mean(variance)),
                "simple_regret": float(true_maximum - truth[recommendation]),
                "query_regret": (
                    float(true_maximum - truth[next_index])
                    if next_index is not None
                    else None
                ),
                "coverage_fraction_2sd": float(np.mean(covered)),
                "simultaneous_coverage_2sd": bool(np.all(covered)),
                "true_peak_covered_2sd": bool(covered[true_maximizer]),
                "max_standardized_error": float(np.max(standardized)),
                "weighted_ess": ess,
                "resampling_count": resampling_count,
                "pcn_acceptance": last_acceptance,
            }
        )
        if next_index is None:
            break
        acquired.append(next_index)
        observed.append(next_index)
        (
            latent,
            old_loglik,
            logweights,
            _,
            acceptance,
            resampling_count,
        ) = assimilate(
            backend,
            latent,
            old_loglik,
            logweights,
            observed,
            noisy_truth,
            ess_fraction,
            pcn_beta,
            inference_seed,
            n_initial,
            resampling_count,
        )
        if acceptance is not None:
            last_acceptance = acceptance
        final_ess = normalize_logweights(logweights)[1]
        print(
            f"n0={n_initial} n={len(observed):2d} ESS={final_ess:10.1f} "
            f"resamples={resampling_count} pCN={last_acceptance}",
            flush=True,
        )
    return {"n_initial": n_initial, "initial_indices": initial, "frames": frames}


def validate_payload(payload: dict[str, Any]) -> None:
    x = np.asarray(payload["teacher"]["x"], dtype=float)
    expected_total = int(payload["configuration"]["total_observations"])
    for trajectory in payload["trajectories"]:
        n0 = int(trajectory["n_initial"])
        totals = [frame["total_observations"] for frame in trajectory["frames"]]
        if totals != list(range(n0, expected_total + 1)):
            raise ValueError(f"n0={n0}: nonconsecutive totals {totals}")
        for frame in trajectory["frames"]:
            if len(frame["observed_indices"]) != frame["total_observations"]:
                raise ValueError(f"n0={n0}: observation-count mismatch")
            if len(set(frame["observed_indices"])) != len(frame["observed_indices"]):
                raise ValueError(f"n0={n0}: repeated observation")
            for key in ("posterior_mean", "posterior_sd", "ucb"):
                values = np.asarray(frame[key], dtype=float)
                if len(values) != len(x) or not np.all(np.isfinite(values)):
                    raise ValueError(f"n0={n0}: invalid {key}")
            if np.min(frame["posterior_sd"]) < 0:
                raise ValueError(f"n0={n0}: negative SD")


def _frame_map(trajectory: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {
        int(frame["total_observations"]): frame for frame in trajectory["frames"]
    }


def _global_y_limits(payload: dict[str, Any]) -> tuple[float, float]:
    values = [np.asarray(payload["teacher"]["truth"], dtype=float)]
    for trajectory in payload["trajectories"]:
        for frame in trajectory["frames"]:
            mean = np.asarray(frame["posterior_mean"], dtype=float)
            sd = np.asarray(frame["posterior_sd"], dtype=float)
            if "posterior_q025" in frame:
                values.extend(
                    [
                        np.asarray(frame["posterior_q025"], dtype=float),
                        np.asarray(frame["posterior_q975"], dtype=float),
                    ]
                )
            else:
                values.extend([mean - 2.0 * sd, mean + 2.0 * sd])
    low = min(float(np.min(value)) for value in values)
    high = max(float(np.max(value)) for value in values)
    padding = 0.06 * max(high - low, 1e-8)
    return low - padding, high + padding


def _draw_panel(
    ax,
    payload: dict[str, Any],
    trajectory: dict[str, Any],
    frame: dict[str, Any] | None,
    y_limits: tuple[float, float],
) -> None:
    x = np.asarray(payload["teacher"]["x"], dtype=float)
    truth = np.asarray(payload["teacher"]["truth"], dtype=float)
    noisy = np.asarray(payload["teacher"]["noisy_truth"], dtype=float)
    n0 = int(trajectory["n_initial"])
    true_optimum = int(np.argmax(truth))
    ax.plot(x, truth, "--", color="black", linewidth=1.45, zorder=3)
    ax.axvline(x[true_optimum], color="tab:green", linestyle=":", linewidth=1.0)
    if frame is None:
        ax.text(
            0.5,
            0.5,
            f"Starts when n = {n0}",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=12,
            color="0.35",
        )
        ax.set_title(f"Initial design: {n0} point{'s' if n0 > 1 else ''}")
    else:
        mean = np.asarray(frame["posterior_mean"], dtype=float)
        sd = np.asarray(frame["posterior_sd"], dtype=float)
        ucb = np.asarray(frame["ucb"], dtype=float)
        if "posterior_q025" in frame:
            band_lower = np.asarray(frame["posterior_q025"], dtype=float)
            band_upper = np.asarray(frame["posterior_q975"], dtype=float)
            coverage = frame["mixture_coverage_fraction_95"]
        else:
            band_lower = mean - 2.0 * sd
            band_upper = mean + 2.0 * sd
            coverage = frame["coverage_fraction_2sd"]
        initial = np.asarray(frame["initial_indices"], dtype=int)
        acquired = np.asarray(frame["acquired_indices"], dtype=int)
        recommendation = int(frame["recommendation_index"])
        ax.fill_between(
            x,
            band_lower,
            band_upper,
            color="0.72",
            alpha=0.42,
            linewidth=0,
            zorder=1,
        )
        ax.plot(x, mean, color="black", linewidth=1.8, zorder=4)
        ax.plot(x, ucb, color="tab:blue", linewidth=1.0, alpha=0.82, zorder=2)
        ax.scatter(x[initial], noisy[initial], color="tab:red", s=28, zorder=7)
        if len(acquired):
            ax.scatter(x[acquired], noisy[acquired], color="black", s=23, zorder=7)
            latest = int(acquired[-1])
            ax.scatter(
                [x[latest]],
                [noisy[latest]],
                facecolors="none",
                edgecolors="black",
                linewidths=1.0,
                s=82,
                zorder=8,
            )
        ax.scatter(
            [x[recommendation]],
            [mean[recommendation]],
            marker="*",
            color="tab:orange",
            edgecolors="black",
            linewidths=0.35,
            s=105,
            zorder=9,
        )
        if frame["next_index"] is not None:
            next_index = int(frame["next_index"])
            ax.scatter(
                [x[next_index]],
                [ucb[next_index]],
                marker="v",
                color="tab:blue",
                s=48,
                zorder=9,
            )
        descriptor = {1: "centre", 2: "two ends", 4: "space-filling"}[n0]
        ax.set_title(
            f"Initial design: {n0} point{'s' if n0 > 1 else ''} ({descriptor})\n"
            f"{payload['configuration'].get('panel_method_label', 'exact-GP UCB')} "
            f"added {frame['added']}"
        )
        ax.text(
            0.975,
            0.965,
            f"IVar {frame['integrated_variance']:.4f}\n"
            f"RMSE {frame['rmse']:.4f}\n"
            f"cover {coverage:.0%}\n"
            f"regret {frame['simple_regret']:.4f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            family="monospace",
        )
    ax.set_xlim(float(x.min()), float(x.max()))
    ax.set_ylim(*y_limits)
    ax.set_xlabel(r"Input $x$")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)


def build_frame_figure(
    payload: dict[str, Any], total: int, y_limits: tuple[float, float], dpi: int
):
    fig, axes = plt.subplots(1, len(payload["trajectories"]), figsize=(15.4, 5.15), dpi=dpi, sharey=True)
    if len(payload["trajectories"]) == 1:
        axes = [axes]
    fig.suptitle(
        payload["configuration"].get(
            "figure_title",
            "Exact-GP-layer depth-2 GPN — latent UCB with multi-GPU RB-SMC",
        )
        + "\n"
        f"Total terminal observations: n = {total}",
        fontsize=14,
        y=0.985,
    )
    for ax, trajectory in zip(axes, payload["trajectories"]):
        _draw_panel(ax, payload, trajectory, _frame_map(trajectory).get(total), y_limits)
    axes[0].set_ylabel(r"Terminal output $g(x)$")
    from matplotlib.lines import Line2D  # noqa: PLC0415
    from matplotlib.patches import Patch  # noqa: PLC0415
    handles = [
        Patch(
            facecolor="0.72",
            alpha=0.42,
            label=payload["configuration"].get(
                "band_label", r"Posterior mean $\pm$ 2 SD"
            ),
        ),
        Line2D([0], [0], color="black", linewidth=1.8, label="RB-SMC mean"),
        Line2D([0], [0], color="tab:blue", linewidth=1.0, label="latent UCB"),
        Line2D([0], [0], color="black", linestyle="--", label="True function"),
        Line2D([0], [0], marker="o", color="tab:red", linestyle="none", label="Initial"),
        Line2D([0], [0], marker="o", color="black", linestyle="none", label="UCB query"),
        Line2D([0], [0], marker="*", color="tab:orange", markeredgecolor="black", linestyle="none", label="Recommendation"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.004), ncol=7, frameon=False)
    config = payload["configuration"]
    fig.text(
        0.995,
        0.012,
        config.get(
            "figure_footer",
            f"{config['particles']:,} particles on {config['gpu_count']} V100 GPUs | "
            "exact GP marginals on 64 candidates",
        ),
        ha="right",
        va="bottom",
        fontsize=7.5,
        color="0.35",
    )
    fig.tight_layout(rect=(0.015, 0.078, 0.995, 0.91), w_pad=1.35)
    return fig


def figure_to_image(fig, dpi: int) -> Image.Image:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, facecolor="white")
    buffer.seek(0)
    image = Image.open(buffer).convert("RGB")
    image.load()
    buffer.close()
    return image


def render_frame(
    payload: dict[str, Any], total: int, y_limits: tuple[float, float], dpi: int
) -> Image.Image:
    fig = build_frame_figure(payload, total, y_limits, dpi)
    image = figure_to_image(fig, dpi)
    plt.close(fig)
    return image


def write_visuals(
    payload: dict[str, Any],
    output_dir: Path,
    dpi: int,
    frame_ms: int,
    stem: str = "u11_exact_gpn_ucb_initial_1_2_4",
) -> tuple[Path, Path, Path, Path]:
    total = int(payload["configuration"]["total_observations"])
    y_limits = _global_y_limits(payload)
    rounds_pdf_path = output_dir / f"{stem}_all_rounds.pdf"
    final_pdf_path = output_dir / f"{stem}_final.pdf"
    images = []
    with PdfPages(rounds_pdf_path) as pdf:
        for n in range(1, total + 1):
            fig = build_frame_figure(payload, n, y_limits, dpi)
            pdf.savefig(fig, facecolor="white")
            if n == total:
                fig.savefig(final_pdf_path, format="pdf", facecolor="white")
            images.append(figure_to_image(fig, dpi))
            plt.close(fig)
    gif_images = [image.quantize(colors=192, method=Image.Quantize.MEDIANCUT) for image in images]
    durations = [frame_ms] * len(images)
    for n0 in payload["configuration"]["initial_designs"]:
        durations[n0 - 1] = int(frame_ms * 1.7)
    durations[-1] = int(frame_ms * 3.0)
    gif_path = output_dir / f"{stem}_comparison.gif"
    png_path = output_dir / f"{stem}_final.png"
    gif_images[0].save(
        gif_path,
        save_all=True,
        append_images=gif_images[1:],
        duration=durations,
        loop=0,
        disposal=1,
        optimize=False,
    )
    images[-1].save(png_path, format="PNG", optimize=True)
    return gif_path, png_path, rounds_pdf_path, final_pdf_path


def write_metrics(payload: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    x = np.asarray(payload["teacher"]["x"], dtype=float)
    columns = [
        "n_initial", "total_observations", "added", "c_n", "rmse",
        "integrated_variance", "simple_regret", "query_regret",
        "coverage_fraction_2sd", "simultaneous_coverage_2sd",
        "true_peak_covered_2sd", "max_standardized_error", "weighted_ess",
        "resampling_count", "pcn_acceptance", "recommendation_x", "next_query_x",
    ]
    rows = []
    for trajectory in payload["trajectories"]:
        for frame in trajectory["frames"]:
            next_index = frame["next_index"]
            row = {key: frame.get(key) for key in columns}
            row.update(
                n_initial=trajectory["n_initial"],
                recommendation_x=float(x[frame["recommendation_index"]]),
                next_query_x=float(x[next_index]) if next_index is not None else "",
            )
            rows.append(row)
    round_path = output_dir / "u11_round_metrics.csv"
    checkpoint_path = output_dir / "u11_checkpoint_metrics.csv"
    with round_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)
    checkpoints = {4, 8, int(payload["configuration"]["total_observations"])}
    with checkpoint_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader(); writer.writerows(
            row for row in rows if row["total_observations"] in checkpoints
        )
    return round_path, checkpoint_path


def main() -> None:
    args = parse_args()
    source = json.loads(args.source_json.resolve().read_text(encoding="utf-8"))
    x = np.asarray(source["teacher"]["x"], dtype=np.float64)
    warped_x = np.asarray(source["teacher"]["warped_x"], dtype=np.float64)
    truth = np.asarray(source["teacher"]["truth"], dtype=np.float64)
    noise = np.asarray(source["teacher"]["noise"], dtype=np.float64)
    noisy_truth = truth + noise
    if len(x) != 64:
        raise ValueError(f"Expected the same 64-point U10 instance, got {len(x)}")
    if args.total_observations > len(x):
        raise ValueError("total observations exceed candidate count")

    first_covariance = rbf_covariance(warped_x, args.first_amplitude, 1.0)
    first_cholesky, used_jitter = stable_cholesky(first_covariance, args.kernel_jitter)
    backend = ExactGpnGpuBackend(
        first_cholesky,
        args.second_amplitude,
        args.second_lengthscale,
        float(source["configuration"]["noise_std"]) ** 2,
        args.kernel_jitter,
        args.particles,
        args.pcn_steps,
    )
    print(
        f"JAX {jax.__version__} backend={jax.default_backend()} devices={backend.n_devices} "
        f"particles={args.particles} local={backend.local_particles} FP64=True",
        flush=True,
    )
    trajectories = []
    started = time.time()
    for n_initial in args.initial_designs:
        trajectory_started = time.time()
        trajectory = run_trajectory(
            backend,
            n_initial,
            x,
            truth,
            noisy_truth,
            args.total_observations,
            args.ess_fraction,
            args.pcn_beta,
            args.inference_seed,
        )
        trajectories.append(trajectory)
        final = trajectory["frames"][-1]
        print(
            f"n0={n_initial} complete seconds={time.time()-trajectory_started:.2f} "
            f"RMSE={final['rmse']:.6f} IVar={final['integrated_variance']:.6f} "
            f"coverage={final['coverage_fraction_2sd']:.3f} regret={final['simple_regret']:.6f}",
            flush=True,
        )

    payload: dict[str, Any] = {
        "schema": "exact_grid_gpn_rb_smc_latent_ucb_v1",
        "description": (
            "Same U10 teacher and noise, learned by a two-layer GP network with "
            "exact GP marginals on the 64-point candidate grid and multi-GPU "
            "Rao-Blackwellised SMC over the first layer."
        ),
        "configuration": {
            "source_json": str(args.source_json.resolve()),
            "grid_size": len(x),
            "total_observations": args.total_observations,
            "initial_designs": list(args.initial_designs),
            "particles": args.particles,
            "gpu_count": backend.n_devices,
            "local_particles_per_gpu": backend.local_particles,
            "precision": "float64",
            "ess_fraction": args.ess_fraction,
            "pcn_steps": args.pcn_steps,
            "pcn_beta": args.pcn_beta,
            "first_kernel": "RBF on fixed warped input",
            "first_amplitude": args.first_amplitude,
            "first_lengthscale_in_warped_coordinate": 1.0,
            "second_kernel": "RBF on random first-layer output",
            "second_amplitude": args.second_amplitude,
            "second_lengthscale": args.second_lengthscale,
            "observation_noise_std": float(source["configuration"]["noise_std"]),
            "kernel_jitter_requested": args.kernel_jitter,
            "first_kernel_jitter_used": used_jitter,
            "inference_seed": args.inference_seed,
            "ucb_schedule": "sqrt(log(n+2))",
            "random_feature_approximation": False,
            "first_layer_exact_on_candidate_grid": True,
            "second_layer_conditionally_integrated_exactly": True,
            "global_ess": True,
            "global_systematic_resampling": True,
            "same_teacher_as_u10": True,
            "same_noise_realization_as_u10": True,
        },
        "teacher": {
            "x": x.tolist(),
            "warped_x": warped_x.tolist(),
            "truth": truth.tolist(),
            "noise": noise.tolist(),
            "noisy_truth": noisy_truth.tolist(),
            "teacher_seed": source["configuration"]["teacher_seed"],
            "hard_instance_selection": source["hard_instance_selection"],
        },
        "trajectories": trajectories,
        "runtime_seconds": float(time.time() - started),
    }
    validate_payload(payload)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "u11_exact_gpn_ucb_initial_design.json"
    json_path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    round_path, checkpoint_path = write_metrics(payload, args.output_dir)
    print(f"wrote {json_path}")
    print(f"wrote {round_path}")
    print(f"wrote {checkpoint_path}")
    if not args.no_gif:
        gif_path, png_path, rounds_pdf_path, final_pdf_path = write_visuals(
            payload, args.output_dir, args.dpi, args.frame_ms
        )
        print(f"wrote {gif_path} ({gif_path.stat().st_size:,} bytes)")
        print(f"wrote {png_path} ({png_path.stat().st_size:,} bytes)")
        print(f"wrote {rounds_pdf_path} ({rounds_pdf_path.stat().st_size:,} bytes)")
        print(f"wrote {final_pdf_path} ({final_pdf_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
