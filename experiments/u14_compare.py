#!/usr/bin/env python3
"""U14 comparison driver: depth-3/5 GPN-UCB vs exact single-GP-UCB vs random.

Implements the precommitted M5 design (depth 3) and M6 design (depth 5) in
``U13_U14_PLAN.md`` ("U14 -- depth 3 and 5, GPN-UCB vs exact single-GP-UCB")
and the task shared context. Four teacher families, six arms, all sharing
each replicate's (teacher, noise, initial 4 points):

* ``TA3`` (family_index 72): depth-3 matched GPN teacher (amps 0.70; ls1=1.0
  warped, inner/last 0.50) -- depth-matched for GPN, outside a single GP's
  class. Preregistered expectation: GPN wins. GPN learner: depth-3, matched
  to TA3's own hypers.
* ``TB`` (family_index 81): single-layer RBF GP teacher, amp 0.70, ls 0.50 on
  the warped coordinate -- single-GP-representable. Preregistered
  expectation: single GP wins or ties. GPN learner: PINNED to the SAME
  depth-3 TA3-hyper learner (deliberately misspecified-in-structure on TB --
  that mismatch is the whole point of the TB arm; see
  ``FAMILY_REGISTRY["TB"]``'s comment before changing this).
* ``TA5`` (family_index 73, M6): depth-5 matched GPN teacher, amps 0.70,
  ls1=1.0 warped, inner/last 0.50 -- same recipe as TA3 one depth deeper.
  Preregistered expectation: GPN wins. GPN learner: depth-5, matched to
  TA5's own hypers.
* ``TC`` (family_index 82, M6): depth-5 matched GPN teacher, amps 0.70,
  ls1=1.0 warped, but SHORT inner/last lengthscale 0.25 -- typical draws have
  plateaus and cliffs. Preregistered expectation: strongest GPN margin of
  the program. GPN learner: depth-5, matched to TC's own (rougher) hypers.

Every family's GPN learner is matched to that family's own teacher hypers
EXCEPT TB, which is deliberately misspecified (pinned to TA3's learner) by
precommitted design -- see ``FAMILY_REGISTRY`` and each entry's
``"gpn_learner"`` key below.

Arms: ``gpn_p4096``/``gpn_p32768``/``gpn_p262144`` (``DeepGpnGpuBackend`` at
the requesting family's own ``"gpn_learner"`` spec), ``single_fixed`` (exact
conjugate RBF GP, hypers from the offline moment-matching procedure in
``u14_fit_single_gp_hypers.py``), ``single_mle`` (exact conjugate RBF GP,
per-round 5-start type-II MLE of (amplitude, lengthscale), noise fixed),
``random`` (uniform acquisition, recommend argmax observed y).

Two modes, one script, same orchestrator/worker split as
``u13_matched_calibration.py``:

* Orchestrator (default, no ``--worker-shard``): stdlib/numpy/scipy only --
  never imports JAX. Computes the (family, replicate) task list (family-major,
  replicate-minor, exactly ``u13_matched_calibration.enumerate_tasks``'s
  convention), shards it round-robin over ``--workers`` subprocesses, pins
  each worker's ``CUDA_VISIBLE_DEVICES``, waits, exits nonzero on any failure.
* Worker (``--worker-shard K``): imports ``u11_exact_gpn_ucb_initial_design``
  (deferred -- it imports JAX at module scope) and, only if a ``gpn_*`` arm is
  requested anywhere in this run, ``gpn_deep_backend`` too, building each
  requested (learner spec, particle count) pair's ``DeepGpnGpuBackend``
  exactly once before its replicate loop starts (see "GPN backend caching"
  below). Within one replicate, every requested arm runs sequentially on the
  SAME teacher draw and the SAME 4 initial points -- this is what makes the
  paired-bootstrap analysis in the plan valid. CPU arms
  (``single_fixed``/``single_mle``/``random``) run in the same worker
  process; a run using only CPU arms needs no GPU at all (only the ``u11``
  import still pulls in JAX, harmlessly).

Seed protocol (byte-identical formula to U13, per the task shared context --
this is what makes TA3/TA5 replicates r=0..127 reuse the SAME teachers as the
U13/M4 calibration sweep of the same family_index):
``teacher_seed = 41000000 + 100000*family_index + 10*r``, ``noise_seed =
teacher_seed + 1``, ``inference_seed = teacher_seed + 2``. No draw is ever
discarded, re-drawn, or selected. ``--replicate-start`` shifts the replicate
range exactly as in U13.

GPN backend caching: a ``DeepGpnGpuBackend`` is a pure function of its
learner spec (depth/amplitude/layer1_lengthscale/inner_lengthscale) and its
particle count. M5 cached by particle count alone because every family
requested used the identical depth-3 TA3-hyper learner (TA3 matched, TB
deliberately pinned to the same spec) -- a degenerate case of the general
rule. M6 adds families whose learner spec genuinely differs (TA5 at
inner_lengthscale=0.50, TC at 0.25), so the cache key is now
``(gpn_learner_key(learner), particles)``: at most one compiled backend per
distinct (learner spec, particles) pair per worker, still never rebuilding
the identical kernel twice when two families share a learner (as TA3/TB do).

Precommitted schema, one ``.npz`` per (family, arm, replicate) at
``results/u14_comparison/<run_name>/<family>/<arm>/rep_NNNN.npz``: ``truth``
(64,), ``rounds`` int64 (R,) [n from n0..total_observations], ``simple_regret``
(R,), ``recommendation_index`` int64 (R,), ``observed_indices`` int64
(total_observations,), ``seconds_by_round`` (R,) [wall-clock of the full
round: posterior/refit + UCB acquisition + (for GPN) assimilation of the
newly chosen point], ``config_json`` (family/arm/replicate/seeds/hypers).
``single_mle`` additionally stores ``mle_amplitude``/``mle_lengthscale`` (R,)
arrays (the per-round fitted hypers) -- purely additive, for diagnosing
whether the per-round MLE is stable or oscillating; no other arm gets them.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_ENABLE_X64", "true")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/cx-bayes-matplotlib")

import numpy as np  # noqa: E402 -- CPU-only, safe regardless of mode
import scipy.linalg  # noqa: E402 -- CPU-only
import scipy.optimize  # noqa: E402 -- CPU-only

# Safe: u13_matched_calibration imports nothing JAX-touching at module scope
# (its own JAX import is deferred inside run_worker, exactly like this file),
# so importing it here to reuse draw_deep_teacher is safe pre-CUDA-pinning.
from u13_matched_calibration import draw_deep_teacher  # noqa: E402

THIS_FILE = Path(__file__).resolve()
EXPERIMENT_ROOT = THIS_FILE.parents[1]
DEFAULT_GRID_SOURCE = (
    EXPERIMENT_ROOT
    / "results"
    / "u10_gpn_ucb_initial_design"
    / "u10_gpn_ucb_initial_design.json"
)
RUN_ROOT = EXPERIMENT_ROOT / "results" / "u14_comparison"

N_MAX = 20  # must match u11_exact_gpn_ucb_initial_design.N_MAX
N0 = 4  # precommitted initial design size, shared by every arm (task shared context)
DEFAULT_TOTAL_OBSERVATIONS = 20
LOG2PI = math.log(2.0 * math.pi)

# Seed protocol -- byte-identical to U13's amended formula (U13_U14_PLAN.md
# "Amendment (2026-08-19)"; U13_MATCHED_CALIBRATION.md).
SEED_BASE = 41_000_000
FAMILY_INDEX_SEED_SPACING = 100_000
# Moment-matching hyper-fit seeds (u14_fit_single_gp_hypers.py): disjoint from
# every U10-U14 production seed range (which all live at or above 41,000,000).
HYPERFIT_SEED_BASE = 39_000_000
HYPERFIT_SEED_SPACING = 1_000

DEFAULT_AVAILABLE_GPUS = 8
# Same particle-count safety ceiling as u13_matched_calibration.py (U11's own
# particle audit only verified up to 65,536/device as safe on a 16GB V100).
MAX_SAFE_LOCAL_PARTICLES = 150_000

# Precommitted depth-3 GPN learner hypers (task shared context, M5): all
# layers RBF, amplitude 0.70 throughout, layer-1 lengthscale 1.0 on the
# warped grid, every later layer (including the RB'd last layer) lengthscale
# 0.50 -- the TA3 depth-3 teacher's own hypers. Kept as named constants
# (rather than inlined literals) purely so FAMILY_REGISTRY's TA3/TB entries
# below can both spell out that they use this SAME learner spec without
# repeating the four numbers twice and risking a copy-paste drift between
# them -- TB's pin to TA3's learner is a precommitted design choice (see
# TB's entry), not a coincidence of equal literals.
GPN_DEPTH3_TA3_LEARNER: dict[str, Any] = {
    "depth": 3,
    "amplitude": 0.70,
    "layer1_lengthscale": 1.0,
    "inner_lengthscale": 0.50,
}

GPN_ARM_PARTICLES: dict[str, int] = {
    "gpn_p4096": 4096,
    "gpn_p32768": 32768,
    "gpn_p262144": 262144,
}
CPU_ARMS: tuple[str, ...] = ("single_fixed", "single_mle", "random")
ALL_ARMS: tuple[str, ...] = (*GPN_ARM_PARTICLES.keys(), *CPU_ARMS)

# Precommitted family registry (task shared context / U13_U14_PLAN.md "Teacher
# taxonomy"). family_index values match U13's own TA3/TA5 registry entries
# exactly (72/73), so TA3/TA5 replicates r=0..127 here reuse the SAME
# teachers as the U13/M4 calibration sweep at the same family_index. TB/TC
# have no U13 counterpart (new to U14).
#
# Every entry carries its own "gpn_learner" spec (depth/amplitude/
# layer1_lengthscale/inner_lengthscale) used to build that family's
# gpn_p4096/gpn_p32768/gpn_p262144 backends. TA3/TA5/TC are matched families
# (gpn_learner == teacher hypers, at the teacher's own depth); TB is the one
# deliberate exception -- see its comment below.
FAMILY_REGISTRY: dict[str, dict[str, Any]] = {
    "TA3": {
        "family_index": 72,
        "teacher_kind": "deep",
        "depth": 3,
        "teacher": {
            "amplitude": 0.70,
            "layer1_lengthscale": 1.0,
            "inner_lengthscale": 0.50,
        },
        # Matched: the GPN learner equals TA3's own teacher hypers.
        "gpn_learner": GPN_DEPTH3_TA3_LEARNER,
    },
    "TB": {
        "family_index": 81,
        "teacher_kind": "single_rbf",
        "teacher": {"amplitude": 0.70, "lengthscale": 0.50},
        # DELIBERATELY MISSPECIFIED (M5 design, task shared context): TB's
        # GPN learner is NOT matched to TB's own (single-layer) teacher --
        # it stays pinned to the SAME depth-3 TA3-hyper learner used on TA3.
        # This mismatch is the whole point of the TB arm: it measures
        # whether an over-parameterised depth-3 GPN pays a variance premium
        # against exact single-GP-UCB when the truth is actually
        # single-GP-representable. Do NOT change this to TB's own teacher
        # hypers, and do NOT couple it to TA5/TC's learners either -- TB's
        # pin to TA3 specifically is a fixed feature of the precommitted M5
        # design, unrelated to depth-5 M6 additions.
        "gpn_learner": GPN_DEPTH3_TA3_LEARNER,
    },
    # TA5 (M6, precommitted U13_U14_PLAN.md / task shared context): depth-5
    # matched GPN family, family_index 73 -- matches U13's own TA5 entry, so
    # TA5 replicates r=0..127 here reuse the SAME teachers as the U13/M4
    # calibration sweep at family_index=73.
    "TA5": {
        "family_index": 73,
        "teacher_kind": "deep",
        "depth": 5,
        "teacher": {
            "amplitude": 0.70,
            "layer1_lengthscale": 1.0,
            "inner_lengthscale": 0.50,
        },
        # Matched: the GPN learner equals TA5's own teacher hypers (depth 5).
        "gpn_learner": {
            "depth": 5,
            "amplitude": 0.70,
            "layer1_lengthscale": 1.0,
            "inner_lengthscale": 0.50,
        },
    },
    # TC (M6, precommitted U13_U14_PLAN.md / task shared context): depth-5
    # matched GPN family with SHORT inner/last lengthscale 0.25 (rougher than
    # TA5's 0.50 -- typical draws have plateaus and cliffs). family_index 82,
    # a fresh U14-only index (no U13 counterpart, unlike TA3/TA5).
    "TC": {
        "family_index": 82,
        "teacher_kind": "deep",
        "depth": 5,
        "teacher": {
            "amplitude": 0.70,
            "layer1_lengthscale": 1.0,
            "inner_lengthscale": 0.25,
        },
        # Matched: the GPN learner equals TC's own (rougher) teacher hypers.
        "gpn_learner": {
            "depth": 5,
            "amplitude": 0.70,
            "layer1_lengthscale": 1.0,
            "inner_lengthscale": 0.25,
        },
    },
}

# Precommitted 5 fixed L-BFGS-B starts for the type-II MLE used by both the
# single_mle arm (refit every round) and u14_fit_single_gp_hypers.py (the
# single_fixed moment-matching procedure): the 4 corners plus the centre of
# the {0.3, 0.7, 1.5} amplitude x {0.25, 0.5, 1.0} lengthscale 3x3 grid (5 of
# the 9 combos, task shared context: "pick any fixed 5 of the 9 combos,
# precommit in code").
FIVE_STARTS: tuple[tuple[float, float], ...] = (
    (0.3, 0.25),
    (0.3, 1.0),
    (0.7, 0.5),
    (1.5, 0.25),
    (1.5, 1.0),
)


_GPN_LEARNER_REQUIRED_KEYS = ("depth", "amplitude", "layer1_lengthscale", "inner_lengthscale")


def _validate_family_registry(registry: dict[str, dict[str, Any]]) -> None:
    seen_indices: dict[int, str] = {}
    for family, entry in registry.items():
        family_index = entry["family_index"]
        if family_index in seen_indices:
            raise ValueError(
                f"family_index {family_index} used by both "
                f"{seen_indices[family_index]!r} and {family!r}"
            )
        seen_indices[family_index] = family
        kind = entry["teacher_kind"]
        if kind == "deep":
            required = ("amplitude", "layer1_lengthscale", "inner_lengthscale")
            depth = entry.get("depth")
            if not isinstance(depth, int) or isinstance(depth, bool) or depth < 2:
                raise ValueError(f"{family}: teacher_kind='deep' requires an int 'depth' >= 2, got {depth!r}")
        elif kind == "single_rbf":
            required = ("amplitude", "lengthscale")
        else:
            raise ValueError(f"{family}: unknown teacher_kind {kind!r}")
        missing = [key for key in required if key not in entry["teacher"]]
        if missing:
            raise ValueError(f"{family}.teacher missing keys {missing}")
        # Every family (matched or deliberately misspecified, like TB) needs
        # a "gpn_learner" spec -- the gpn_p4096/gpn_p32768/gpn_p262144 arms
        # run on every family in the registry.
        learner = entry.get("gpn_learner")
        if not isinstance(learner, dict):
            raise ValueError(f"{family}: missing 'gpn_learner' dict")
        missing_learner = [key for key in _GPN_LEARNER_REQUIRED_KEYS if key not in learner]
        if missing_learner:
            raise ValueError(f"{family}.gpn_learner missing keys {missing_learner}")
        learner_depth = learner["depth"]
        if not isinstance(learner_depth, int) or isinstance(learner_depth, bool) or learner_depth < 2:
            raise ValueError(f"{family}.gpn_learner['depth'] must be an int >= 2, got {learner_depth!r}")


_validate_family_registry(FAMILY_REGISTRY)


def gpn_learner_key(learner: dict[str, Any]) -> tuple[int, float, float, float]:
    """Hashable identity of a GPN learner spec, for backend-cache keying.

    Two families whose ``"gpn_learner"`` dicts compare equal on these four
    fields (e.g. TA3 and TB, both pinned to the same depth-3 TA3 spec) share
    one compiled ``DeepGpnGpuBackend`` per particle count rather than
    building it twice.
    """
    return (
        int(learner["depth"]),
        float(learner["amplitude"]),
        float(learner["layer1_lengthscale"]),
        float(learner["inner_lengthscale"]),
    )


def gpn_learner_lengthscales(learner: dict[str, Any]) -> list[float]:
    """``[layer1_lengthscale] + [inner_lengthscale]*(depth-1)``, the
    per-layer lengthscale list ``DeepGpnGpuBackend`` expects (length
    ``depth``; see its docstring's ``lengthscales=[1.0] + [0.50]*(depth-1)``
    example)."""
    return [learner["layer1_lengthscale"]] + [learner["inner_lengthscale"]] * (learner["depth"] - 1)


# ---------------------------------------------------------------------------
# Teacher draws (shared by the compare driver and the hyper-fit script)
# ---------------------------------------------------------------------------


def draw_family_teacher(
    base_module: Any,
    family: str,
    entry: dict[str, Any],
    warped_x: np.ndarray,
    kernel_jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Dispatch to the family's precommitted teacher draw; returns ``(truth, noise)``.

    ``teacher_kind="deep"`` (TA3/TA5/TC) calls the imported
    ``u13_matched_calibration.draw_deep_teacher`` at the family's own
    ``entry["depth"]`` (reused, not duplicated, per the task shared context;
    TA3 is depth 3, TA5/TC are depth 5). ``teacher_kind="single_rbf"`` (TB)
    is the driver-local single-layer draw precommitted in the task shared
    context: ``truth = chol(RBF(warped_x, amplitude, lengthscale)) @
    rng.normal(64)``, same ``stable_cholesky`` and two-stream (teacher/noise)
    RNG convention as every other teacher draw in this project.
    """
    kind = entry["teacher_kind"]
    hypers = entry["teacher"]
    if kind == "deep":
        _, truth, noise, _ = draw_deep_teacher(
            base_module,
            warped_x,
            entry["depth"],
            hypers["amplitude"],
            hypers["layer1_lengthscale"],
            hypers["inner_lengthscale"],
            kernel_jitter,
            teacher_seed,
            noise_seed,
            noise_std,
        )
        return truth, noise
    if kind == "single_rbf":
        covariance = base_module.rbf_covariance(
            warped_x, hypers["amplitude"], hypers["lengthscale"]
        )
        cholesky, _ = base_module.stable_cholesky(covariance, kernel_jitter)
        rng = np.random.default_rng(teacher_seed)
        truth = cholesky @ rng.normal(size=len(warped_x))
        noise = np.random.default_rng(noise_seed).normal(
            scale=noise_std, size=len(warped_x)
        )
        return truth, noise
    raise ValueError(f"unknown teacher_kind {kind!r} for family {family!r}")


# ---------------------------------------------------------------------------
# Exact single-GP conjugate posterior + type-II MLE (numpy/scipy, CPU)
# ---------------------------------------------------------------------------


def single_gp_posterior(
    base_module: Any,
    covariance: np.ndarray,
    obs_indices: np.ndarray,
    y_obs: np.ndarray,
    noise_var: float,
    jitter: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact GP regression posterior mean/variance at every grid point.

    ``covariance`` is the full (grid, grid) RBF prior covariance already
    built from the arm's current hypers; ``obs_indices``/``y_obs`` are the
    current observation set (noisy). Recomputed from scratch every call (the
    single-GP arms are stateless -- exact conjugate closed form, no particle
    state to carry between rounds).
    """
    obs_indices = np.asarray(obs_indices, dtype=int)
    n_obs = len(obs_indices)
    k_oo = covariance[np.ix_(obs_indices, obs_indices)] + noise_var * np.eye(n_obs)
    cholesky, _ = base_module.stable_cholesky(k_oo, jitter)
    k_xo = covariance[:, obs_indices]
    alpha = scipy.linalg.cho_solve((cholesky, True), y_obs)
    mean = k_xo @ alpha
    whitened = scipy.linalg.solve_triangular(cholesky, k_xo.T, lower=True)
    variance = np.maximum(np.diag(covariance) - np.sum(whitened * whitened, axis=0), 0.0)
    return mean, variance


def _nll_rbf(
    log_params: np.ndarray,
    base_module: Any,
    x_used: np.ndarray,
    y_used: np.ndarray,
    noise_var: float,
    jitter: float,
) -> float:
    # L-BFGS-B's unconstrained line search can probe a log-parameter extreme
    # enough that plain-Python float arithmetic overflows/underflows in ways
    # numpy array ops would not (numpy silently saturates to inf/0; a bare
    # Python float, as `amplitude`/`lengthscale` are here via math.exp, raises
    # OverflowError instead): `math.exp(log_params[i])` itself can overflow
    # for log-amplitude/log-lengthscale > ~709; `amplitude**2` inside
    # rbf_covariance can overflow for amplitude > ~1.3e154 even though
    # math.exp(log_params[0]) itself did not; and lengthscale underflowing to
    # exactly 0.0 makes rbf_covariance's diagonal divide 0/0 -> NaN, which
    # np.linalg.cholesky does not reliably reject (LAPACK's positive-
    # definiteness check can pass spuriously on NaN input), so a NaN can
    # silently survive stable_cholesky and only surface later as an uncaught
    # ValueError from scipy.linalg.solve_triangular's finite-check. Wrap the
    # whole numerical path and fall back to the same 1e10 sentinel in every
    # case -- this only pushes the optimizer away from a numerically
    # pathological probe point, it does not change the precommitted 5-start
    # L-BFGS-B recipe or search space.
    try:
        amplitude = math.exp(log_params[0])
        lengthscale = math.exp(log_params[1])
        n = len(x_used)
        covariance = base_module.rbf_covariance(x_used, amplitude, lengthscale) + noise_var * np.eye(n)
        if not np.all(np.isfinite(covariance)):
            return 1e10
        cholesky, _ = base_module.stable_cholesky(covariance, jitter)
        if not np.all(np.isfinite(cholesky)):
            return 1e10
        alpha = scipy.linalg.solve_triangular(cholesky, y_used, lower=True)
        quadratic = float(np.dot(alpha, alpha))
        logdet = 2.0 * float(np.sum(np.log(np.diagonal(cholesky))))
        nll = 0.5 * (quadratic + logdet + n * LOG2PI)
    except (OverflowError, ValueError, FloatingPointError, np.linalg.LinAlgError):
        return 1e10
    return nll if math.isfinite(nll) else 1e10


def fit_type2_mle(
    base_module: Any,
    x_used: np.ndarray,
    y_used: np.ndarray,
    noise_var: float,
    jitter: float = 1e-8,
    starts: tuple[tuple[float, float], ...] = FIVE_STARTS,
) -> tuple[float, float, float]:
    """Type-II MLE of (amplitude, lengthscale) via the precommitted 5-start
    L-BFGS-B recipe; noise is fixed (not optimized). Returns ``(amplitude,
    lengthscale, nll)`` of the best of the 5 local optima found.
    """
    best_nll = math.inf
    best_amplitude, best_lengthscale = starts[0]
    for amp0, ls0 in starts:
        x0 = np.array([math.log(amp0), math.log(ls0)])
        result = scipy.optimize.minimize(
            _nll_rbf,
            x0,
            args=(base_module, x_used, y_used, noise_var, jitter),
            method="L-BFGS-B",
        )
        nll = float(result.fun)
        if nll < best_nll:
            best_nll = nll
            best_amplitude = math.exp(result.x[0])
            best_lengthscale = math.exp(result.x[1])
    return best_amplitude, best_lengthscale, best_nll


# ---------------------------------------------------------------------------
# Per-arm trajectory runners: each returns rounds/simple_regret/
# recommendation_index/observed_indices/seconds_by_round (+ arm-specific extras)
# ---------------------------------------------------------------------------


def run_gpn_arm(
    base_module: Any,
    backend: Any,
    truth: np.ndarray,
    noisy_truth: np.ndarray,
    initial: list[int],
    total_observations: int,
    ess_fraction: float,
    pcn_beta: float,
    inference_seed: int,
) -> dict[str, np.ndarray]:
    """Depth-3 GPN-UCB trajectory: reuses ``base_module.assimilate`` exactly
    like ``u13_matched_calibration.run_replicate``, trimmed to the U14
    schema (no quantiles/PIT/ESS/diagnostics kept -- only what the U14 npz
    record needs)."""
    n0 = len(initial)
    grid_size = backend.n_candidates
    latent = backend.initialise(inference_seed)
    logweights = np.full(backend.n_particles, -math.log(backend.n_particles))
    old_loglik = np.zeros(backend.n_particles, dtype=np.float64)
    observed: list[int] = []
    resampling_count = 0

    # Timed from before the first assimilation so the n0 initial points'
    # ESS-driven resampling/pCN cost (up to 262,144 particles) is counted
    # exactly once, folded into seconds_by_round[0] below -- mirroring
    # run_single_gp_arm's round 0, which fully costs its equivalent initial
    # n0-point fit (that arm recomputes from scratch every round, round 0
    # included). Left untimed, this loop's cost would vanish from every
    # recorded round, understating GPN's true cumulative wall-clock cost.
    warmup_start = time.time()
    for index in initial:
        observed.append(index)
        effective_beta = pcn_beta * min(1.0, math.sqrt(4.0 / len(observed)))
        latent, old_loglik, logweights, _, _, resampling_count = base_module.assimilate(
            backend,
            latent,
            old_loglik,
            logweights,
            observed,
            noisy_truth,
            ess_fraction,
            effective_beta,
            inference_seed,
            n0,
            resampling_count,
        )
    warmup_seconds = time.time() - warmup_start

    n_rounds = total_observations - n0 + 1
    rounds = np.arange(n0, total_observations + 1, dtype=np.int64)
    simple_regret = np.zeros(n_rounds, dtype=np.float64)
    recommendation_index = np.zeros(n_rounds, dtype=np.int64)
    seconds_by_round = np.zeros(n_rounds, dtype=np.float64)
    true_maximum = float(np.max(truth))

    round_i = 0
    while len(observed) <= total_observations:
        round_start = time.time()
        weights, _ = base_module.normalize_logweights(logweights)
        obs_indices, y_padded, active = base_module.padded_observations(observed, noisy_truth)
        mean, variance, _ = backend.posterior_moments(
            latent, weights, obs_indices, y_padded, active
        )
        sd = np.sqrt(np.maximum(variance, 0.0))
        cn = base_module.c_schedule(len(observed))
        ucb = mean + cn * sd
        recommendation = int(np.argmax(mean))
        available = np.ones(grid_size, dtype=bool)
        available[np.asarray(observed, dtype=int)] = False
        next_index: int | None = None
        if len(observed) < total_observations:
            candidates = np.flatnonzero(available)
            next_index = int(candidates[int(np.argmax(ucb[candidates]))])

        recommendation_index[round_i] = recommendation
        simple_regret[round_i] = true_maximum - truth[recommendation]

        if next_index is not None:
            observed.append(next_index)
            effective_beta = pcn_beta * min(1.0, math.sqrt(4.0 / len(observed)))
            latent, old_loglik, logweights, _, _, resampling_count = base_module.assimilate(
                backend,
                latent,
                old_loglik,
                logweights,
                observed,
                noisy_truth,
                ess_fraction,
                effective_beta,
                inference_seed,
                n0,
                resampling_count,
            )
        seconds_by_round[round_i] = time.time() - round_start
        if round_i == 0:
            seconds_by_round[round_i] += warmup_seconds
        round_i += 1
        if next_index is None:
            break

    assert round_i == n_rounds, f"expected {n_rounds} rounds, recorded {round_i}"
    return {
        "rounds": rounds,
        "simple_regret": simple_regret,
        "recommendation_index": recommendation_index,
        "seconds_by_round": seconds_by_round,
        "observed_indices": np.asarray(observed, dtype=np.int64),
    }


def run_single_gp_arm(
    base_module: Any,
    warped_x: np.ndarray,
    truth: np.ndarray,
    noisy_truth: np.ndarray,
    initial: list[int],
    total_observations: int,
    noise_std: float,
    kernel_jitter: float,
    refit: bool,
    fixed_amplitude: float | None = None,
    fixed_lengthscale: float | None = None,
) -> dict[str, np.ndarray]:
    """Exact conjugate single-GP-UCB trajectory (RBF on the warped grid,
    noise known/fixed). ``refit=False`` is ``single_fixed`` (hypers constant,
    covariance built once); ``refit=True`` is ``single_mle`` (5-start type-II
    MLE refit every round on the currently observed subset, noise fixed).
    """
    n0 = len(initial)
    noise_var = noise_std**2
    grid_size = warped_x.shape[0]
    observed: list[int] = list(initial)

    fixed_covariance = None
    if not refit:
        fixed_covariance = base_module.rbf_covariance(warped_x, fixed_amplitude, fixed_lengthscale)

    n_rounds = total_observations - n0 + 1
    rounds = np.arange(n0, total_observations + 1, dtype=np.int64)
    simple_regret = np.zeros(n_rounds, dtype=np.float64)
    recommendation_index = np.zeros(n_rounds, dtype=np.int64)
    seconds_by_round = np.zeros(n_rounds, dtype=np.float64)
    mle_amplitude = np.zeros(n_rounds, dtype=np.float64) if refit else None
    mle_lengthscale = np.zeros(n_rounds, dtype=np.float64) if refit else None
    true_maximum = float(np.max(truth))

    for round_i in range(n_rounds):
        round_start = time.time()
        obs_indices = np.asarray(observed, dtype=int)
        y_obs = noisy_truth[obs_indices]
        if refit:
            amplitude, lengthscale, _ = fit_type2_mle(
                base_module, warped_x[obs_indices], y_obs, noise_var, jitter=kernel_jitter
            )
            covariance = base_module.rbf_covariance(warped_x, amplitude, lengthscale)
            mle_amplitude[round_i] = amplitude
            mle_lengthscale[round_i] = lengthscale
        else:
            covariance = fixed_covariance
        mean, variance = single_gp_posterior(
            base_module, covariance, obs_indices, y_obs, noise_var, kernel_jitter
        )
        sd = np.sqrt(np.maximum(variance, 0.0))
        cn = base_module.c_schedule(len(observed))
        ucb = mean + cn * sd
        recommendation = int(np.argmax(mean))
        available = np.ones(grid_size, dtype=bool)
        available[obs_indices] = False
        next_index: int | None = None
        if len(observed) < total_observations:
            candidates = np.flatnonzero(available)
            next_index = int(candidates[int(np.argmax(ucb[candidates]))])

        recommendation_index[round_i] = recommendation
        simple_regret[round_i] = true_maximum - truth[recommendation]
        if next_index is not None:
            observed.append(next_index)
        seconds_by_round[round_i] = time.time() - round_start

    result: dict[str, np.ndarray] = {
        "rounds": rounds,
        "simple_regret": simple_regret,
        "recommendation_index": recommendation_index,
        "seconds_by_round": seconds_by_round,
        "observed_indices": np.asarray(observed, dtype=np.int64),
    }
    if refit:
        result["mle_amplitude"] = mle_amplitude
        result["mle_lengthscale"] = mle_lengthscale
    return result


def run_random_arm(
    grid_size: int,
    truth: np.ndarray,
    noisy_truth: np.ndarray,
    initial: list[int],
    total_observations: int,
    inference_seed: int,
) -> dict[str, np.ndarray]:
    """Uniform-without-replacement acquisition; recommend argmax observed
    (noisy) y, per the precommitted design (not argmax posterior mean --
    there is no model)."""
    n0 = len(initial)
    observed: list[int] = list(initial)
    rng = np.random.default_rng(inference_seed + 7)

    n_rounds = total_observations - n0 + 1
    rounds = np.arange(n0, total_observations + 1, dtype=np.int64)
    simple_regret = np.zeros(n_rounds, dtype=np.float64)
    recommendation_index = np.zeros(n_rounds, dtype=np.int64)
    seconds_by_round = np.zeros(n_rounds, dtype=np.float64)
    true_maximum = float(np.max(truth))

    for round_i in range(n_rounds):
        round_start = time.time()
        obs_indices = np.asarray(observed, dtype=int)
        recommendation = int(obs_indices[np.argmax(noisy_truth[obs_indices])])
        recommendation_index[round_i] = recommendation
        simple_regret[round_i] = true_maximum - truth[recommendation]
        if len(observed) < total_observations:
            available = np.setdiff1d(np.arange(grid_size), obs_indices, assume_unique=True)
            next_index = int(rng.choice(available))
            observed.append(next_index)
        seconds_by_round[round_i] = time.time() - round_start

    return {
        "rounds": rounds,
        "simple_regret": simple_regret,
        "recommendation_index": recommendation_index,
        "seconds_by_round": seconds_by_round,
        "observed_indices": np.asarray(observed, dtype=np.int64),
    }


# ---------------------------------------------------------------------------
# One replicate, every requested arm, shared teacher (preserves pairing)
# ---------------------------------------------------------------------------


def run_replicate_all_arms(
    base_module: Any,
    backend_cache: dict[tuple[tuple[int, float, float, float], int], Any],
    family: str,
    replicate: int,
    x: np.ndarray,
    warped_x: np.ndarray,
    arms: list[str],
    total_observations: int,
    noise_std: float,
    kernel_jitter: float,
    ess_fraction: float,
    pcn_beta: float,
    run_name: str,
    fixed_hypers: dict[str, dict[str, float]] | None,
    fixed_hypers_paths: dict[str, str] | None,
) -> dict[str, dict[str, Any]]:
    entry = FAMILY_REGISTRY[family]
    family_index = entry["family_index"]
    teacher_seed = SEED_BASE + FAMILY_INDEX_SEED_SPACING * family_index + 10 * replicate
    noise_seed = teacher_seed + 1
    inference_seed = teacher_seed + 2

    truth, noise = draw_family_teacher(
        base_module, family, entry, warped_x, kernel_jitter, teacher_seed, noise_seed, noise_std
    )
    noisy_truth = truth + noise
    initial = base_module.initial_indices(x, N0)
    grid_size = warped_x.shape[0]

    def base_config(arm: str, extra: dict[str, Any]) -> str:
        config = {
            "family": family,
            "family_index": family_index,
            "arm": arm,
            "replicate": replicate,
            "seeds": {
                "teacher_seed": teacher_seed,
                "noise_seed": noise_seed,
                "inference_seed": inference_seed,
            },
            "n0": N0,
            "total_observations": total_observations,
            "noise_std": noise_std,
            "kernel_jitter_requested": kernel_jitter,
            "run_name": run_name,
        }
        config.update(extra)
        return json.dumps(config)

    gpn_learner = entry["gpn_learner"]
    records: dict[str, dict[str, Any]] = {}
    for arm in arms:
        if arm in GPN_ARM_PARTICLES:
            particles = GPN_ARM_PARTICLES[arm]
            backend = backend_cache[(gpn_learner_key(gpn_learner), particles)]
            result = run_gpn_arm(
                base_module, backend, truth, noisy_truth, initial, total_observations,
                ess_fraction, pcn_beta, inference_seed,
            )
            extra = {
                "particles": particles,
                "depth": gpn_learner["depth"],
                "amplitude": gpn_learner["amplitude"],
                "layer1_lengthscale": gpn_learner["layer1_lengthscale"],
                "inner_lengthscale": gpn_learner["inner_lengthscale"],
                "ess_fraction": ess_fraction,
                "pcn_steps": backend.pcn_steps,
                "pcn_beta": pcn_beta,
                "pcn_beta_schedule": "beta*min(1,sqrt(4/n_observations))",
            }
        elif arm == "single_fixed":
            hypers = fixed_hypers[family]
            result = run_single_gp_arm(
                base_module, warped_x, truth, noisy_truth, initial, total_observations,
                noise_std, kernel_jitter, refit=False,
                fixed_amplitude=hypers["amplitude"], fixed_lengthscale=hypers["lengthscale"],
            )
            extra = {
                "amplitude": hypers["amplitude"],
                "lengthscale": hypers["lengthscale"],
                "hyper_source": fixed_hypers_paths[family] if fixed_hypers_paths else None,
            }
        elif arm == "single_mle":
            result = run_single_gp_arm(
                base_module, warped_x, truth, noisy_truth, initial, total_observations,
                noise_std, kernel_jitter, refit=True,
            )
            extra = {
                "mle_starts": [list(pair) for pair in FIVE_STARTS],
                "mle_noise_var_fixed": noise_std**2,
            }
        elif arm == "random":
            result = run_random_arm(
                grid_size, truth, noisy_truth, initial, total_observations, inference_seed
            )
            extra = {"random_seed": inference_seed + 7}
        else:
            raise ValueError(f"unknown arm {arm!r}")

        assert np.all(np.isfinite(result["simple_regret"])), f"{family}/{arm}/{replicate}: non-finite regret"
        assert result["observed_indices"].shape[0] == total_observations
        record: dict[str, Any] = {
            "truth": truth.astype(np.float64),
            "rounds": result["rounds"],
            "simple_regret": result["simple_regret"],
            "recommendation_index": result["recommendation_index"],
            "observed_indices": result["observed_indices"],
            "seconds_by_round": result["seconds_by_round"],
            "config_json": base_config(arm, extra),
        }
        if "mle_amplitude" in result:
            record["mle_amplitude"] = result["mle_amplitude"]
            record["mle_lengthscale"] = result["mle_lengthscale"]
        records[arm] = record
    return records


# ---------------------------------------------------------------------------
# CLI / orchestrator / worker
# ---------------------------------------------------------------------------


def resolve_visible_gpu_ids() -> list[int]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw:
        return [int(token) for token in raw.split(",") if token.strip() != ""]
    return list(range(DEFAULT_AVAILABLE_GPUS))


def parse_fixed_hypers_tokens(tokens: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for token in tokens:
        if "=" not in token:
            raise ValueError(f"--fixed-hypers-json entries must be FAMILY=PATH, got {token!r}")
        family, path = token.split("=", 1)
        mapping[family] = path
    return mapping


def enumerate_tasks(
    families: list[str], replicates: int, replicate_start: int = 0
) -> list[tuple[str, int]]:
    return [
        (family, r)
        for family in families
        for r in range(replicate_start, replicate_start + replicates)
    ]


def shard_tasks(tasks: list[tuple[str, int]], workers: int, shard: int) -> list[tuple[str, int]]:
    return tasks[shard::workers]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="+", default=list(FAMILY_REGISTRY))
    parser.add_argument("--arms", nargs="+", default=list(ALL_ARMS))
    parser.add_argument("--replicates", type=int, required=True)
    parser.add_argument(
        "--replicate-start",
        type=int,
        default=0,
        help="First absolute replicate index r (same semantics as u13_matched_calibration.py)",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--gpus-per-worker", type=int, default=1)
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--total-observations", type=int, default=DEFAULT_TOTAL_OBSERVATIONS)
    parser.add_argument(
        "--fixed-hypers-json",
        nargs="+",
        default=[],
        metavar="FAMILY=PATH",
        help=(
            "One FAMILY=PATH token per family, pointing at that family's "
            "results/u14_comparison/single_fixed_hypers_<family>.json (from "
            "u14_fit_single_gp_hypers.py). Required when 'single_fixed' is "
            "among --arms; must cover every family in --families."
        ),
    )
    parser.add_argument("--grid-source-json", type=Path, default=DEFAULT_GRID_SOURCE)
    parser.add_argument("--ess-fraction", type=float, default=0.65)
    parser.add_argument("--pcn-steps", type=int, default=48)
    parser.add_argument("--pcn-beta", type=float, default=0.30)
    parser.add_argument("--noise-std", type=float, default=0.10)
    parser.add_argument("--kernel-jitter", type=float, default=1e-8)
    parser.add_argument(
        "--allow-large-local-particles",
        action="store_true",
        help=f"Bypass the local-particle safety ceiling ({MAX_SAFE_LOCAL_PARTICLES:,}/device).",
    )
    parser.add_argument(
        "--worker-shard",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()

    unknown_families = [f for f in args.families if f not in FAMILY_REGISTRY]
    if unknown_families:
        parser.error(f"--families: unknown {unknown_families}; choices are {sorted(FAMILY_REGISTRY)}")
    unknown_arms = [a for a in args.arms if a not in ALL_ARMS]
    if unknown_arms:
        parser.error(f"--arms: unknown {unknown_arms}; choices are {sorted(ALL_ARMS)}")
    if not args.arms:
        parser.error("--arms must be non-empty")
    if args.replicates <= 0:
        parser.error("--replicates must be positive")
    if args.replicate_start < 0:
        parser.error("--replicate-start must be >= 0")
    if args.replicate_start + args.replicates > 9999:
        parser.error(
            f"--replicate-start={args.replicate_start} + --replicates={args.replicates} "
            f"exceeds 9999; family spacing ({FAMILY_INDEX_SEED_SPACING:,}) only supports "
            "replicate indices r in [0, 9999] with no cross-family collision"
        )
    if args.workers <= 0 or args.gpus_per_worker <= 0:
        parser.error("--workers and --gpus-per-worker must be positive")
    if not (N0 <= args.total_observations <= N_MAX):
        parser.error(f"--total-observations must be in [{N0},{N_MAX}]")
    if not (0.0 < args.ess_fraction < 1.0):
        parser.error("--ess-fraction must be in (0,1)")
    if not (0.0 < args.pcn_beta < 1.0):
        parser.error("--pcn-beta must be in (0,1)")
    if args.noise_std <= 0.0:
        parser.error("--noise-std must be positive")
    if args.kernel_jitter <= 0.0:
        parser.error("--kernel-jitter must be positive")
    if not args.grid_source_json.exists():
        parser.error(f"--grid-source-json not found: {args.grid_source_json}")

    gpn_arms_requested = [arm for arm in args.arms if arm in GPN_ARM_PARTICLES]
    if gpn_arms_requested:
        for arm in gpn_arms_requested:
            particles = GPN_ARM_PARTICLES[arm]
            if particles % args.gpus_per_worker != 0:
                parser.error(
                    f"--gpus-per-worker={args.gpus_per_worker} does not evenly divide "
                    f"{arm} particles={particles}"
                )
            local_particles = particles // args.gpus_per_worker
            if local_particles > MAX_SAFE_LOCAL_PARTICLES and not args.allow_large_local_particles:
                parser.error(
                    f"{arm}: particles={particles:,} // --gpus-per-worker={args.gpus_per_worker} "
                    f"= {local_particles:,} local particles per device, above the safety "
                    f"ceiling of {MAX_SAFE_LOCAL_PARTICLES:,}. Increase --gpus-per-worker "
                    "(e.g. 2 for gpn_p262144), or pass --allow-large-local-particles to "
                    "override at your own risk."
                )
        if args.worker_shard is None:
            visible = resolve_visible_gpu_ids()
            needed = args.workers * args.gpus_per_worker
            if needed > len(visible):
                parser.error(
                    f"workers*gpus_per_worker={needed} exceeds visible GPUs={len(visible)} ({visible})"
                )

    if "single_fixed" in args.arms:
        try:
            mapping = parse_fixed_hypers_tokens(args.fixed_hypers_json)
        except ValueError as exc:
            parser.error(str(exc))
            raise
        missing = [f for f in args.families if f not in mapping]
        if missing:
            parser.error(
                f"--fixed-hypers-json missing entries for families {missing}; "
                "'single_fixed' requires one FAMILY=PATH token per family in --families"
            )
        for family, path in mapping.items():
            if not Path(path).exists():
                parser.error(f"--fixed-hypers-json: {family}={path} does not exist")

    if args.worker_shard is not None and not (0 <= args.worker_shard < args.workers):
        parser.error(f"--worker-shard must be in [0,{args.workers})")
    return args


def build_worker_argv(args: argparse.Namespace, shard: int) -> list[str]:
    argv = ["--families", *args.families, "--arms", *args.arms]
    argv += [
        "--replicates", str(args.replicates),
        "--replicate-start", str(args.replicate_start),
        "--workers", str(args.workers),
        "--gpus-per-worker", str(args.gpus_per_worker),
        "--run-name", args.run_name,
        "--total-observations", str(args.total_observations),
        "--grid-source-json", str(args.grid_source_json),
        "--ess-fraction", str(args.ess_fraction),
        "--pcn-steps", str(args.pcn_steps),
        "--pcn-beta", str(args.pcn_beta),
        "--noise-std", str(args.noise_std),
        "--kernel-jitter", str(args.kernel_jitter),
        "--worker-shard", str(shard),
    ]
    if args.fixed_hypers_json:
        argv += ["--fixed-hypers-json", *args.fixed_hypers_json]
    if args.allow_large_local_particles:
        argv.append("--allow-large-local-particles")
    return argv


def run_orchestrator(args: argparse.Namespace) -> None:
    visible_ids = resolve_visible_gpu_ids()
    run_dir = RUN_ROOT / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    tasks = enumerate_tasks(args.families, args.replicates, args.replicate_start)
    tasks_per_worker = {k: shard_tasks(tasks, args.workers, k) for k in range(args.workers)}

    run_config: dict[str, Any] = {
        "run_name": args.run_name,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": socket.gethostname(),
        "script": str(THIS_FILE),
        "cli_args": {
            "families": list(args.families),
            "arms": list(args.arms),
            "replicates": args.replicates,
            "replicate_start": args.replicate_start,
            "workers": args.workers,
            "gpus_per_worker": args.gpus_per_worker,
            "run_name": args.run_name,
            "total_observations": args.total_observations,
            "fixed_hypers_json": list(args.fixed_hypers_json),
            "grid_source_json": str(args.grid_source_json.resolve()),
            "ess_fraction": args.ess_fraction,
            "pcn_steps": args.pcn_steps,
            "pcn_beta": args.pcn_beta,
            "noise_std": args.noise_std,
            "kernel_jitter": args.kernel_jitter,
            "allow_large_local_particles": args.allow_large_local_particles,
        },
        "n0": N0,
        "family_registry": FAMILY_REGISTRY,
        "gpn_arm_particles": GPN_ARM_PARTICLES,
        # Per-family GPN learner spec (M6: no longer a single global spec --
        # TA5/TC each get their OWN matched learner; TB stays pinned to
        # TA3's, see FAMILY_REGISTRY["TB"]'s comment). Duplicates what's
        # already in "family_registry" above; kept as a flat top-level
        # summary for quick inspection without digging into each entry.
        "gpn_learners": {
            family: FAMILY_REGISTRY[family]["gpn_learner"] for family in args.families
        },
        "five_starts": [list(pair) for pair in FIVE_STARTS],
        "seed_protocol": (
            "teacher_seed = 41000000 + 100000*family_index + 10*replicate; "
            "noise_seed = teacher_seed + 1; inference_seed = teacher_seed + 2 "
            "(byte-identical to U13's amended formula)."
        ),
        "visible_gpu_ids": visible_ids,
        "total_tasks": len(tasks),
        "tasks_per_worker": {
            str(k): [[family, r] for family, r in v] for k, v in tasks_per_worker.items()
        },
    }
    config_path = run_dir / "run_config.json"
    config_path.write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {config_path}", flush=True)
    print(
        f"total tasks={len(tasks)} families={args.families} arms={args.arms} "
        f"replicates={args.replicates} workers={args.workers} "
        f"gpus_per_worker={args.gpus_per_worker}",
        flush=True,
    )

    processes: list[tuple[int, subprocess.Popen]] = []
    log_handles: list[Any] = []
    started = time.time()
    for k in range(args.workers):
        gpu_ids = visible_ids[k * args.gpus_per_worker : (k + 1) * args.gpus_per_worker]
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpu_ids)
        cmd = [sys.executable, str(THIS_FILE), *build_worker_argv(args, k)]
        log_path = run_dir / f"driver_log_worker{k}.txt"
        log_handle = log_path.open("w", encoding="utf-8")
        print(
            f"launching worker {k}: gpus={gpu_ids} tasks={len(tasks_per_worker[k])} log={log_path}",
            flush=True,
        )
        proc = subprocess.Popen(cmd, env=env, stdout=log_handle, stderr=subprocess.STDOUT)
        processes.append((k, proc))
        log_handles.append(log_handle)

    failures: list[tuple[int, int]] = []
    for k, proc in processes:
        returncode = proc.wait()
        if returncode != 0:
            failures.append((k, returncode))
    for handle in log_handles:
        handle.close()

    elapsed = time.time() - started
    print(f"all workers finished in {elapsed:.2f}s", flush=True)
    if failures:
        for k, rc in failures:
            print(f"WORKER {k} FAILED rc={rc}; see {run_dir / f'driver_log_worker{k}.txt'}", flush=True)
        raise SystemExit(1)
    print("all workers succeeded", flush=True)


def run_worker(args: argparse.Namespace) -> None:
    import u11_exact_gpn_ucb_initial_design as base  # noqa: E402 -- deferred: imports jax

    assert base.N_MAX == N_MAX, "u11 N_MAX drifted from u14's local copy"

    gpn_arms_requested = sorted({arm for arm in args.arms if arm in GPN_ARM_PARTICLES})
    needs_gpu = bool(gpn_arms_requested)
    deep = None
    if needs_gpu:
        import gpn_deep_backend as deep_module  # noqa: E402

        deep = deep_module

    shard = args.worker_shard
    run_dir = RUN_ROOT / args.run_name
    source = json.loads(args.grid_source_json.resolve().read_text(encoding="utf-8"))
    x = np.asarray(source["teacher"]["x"], dtype=np.float64)
    warped_x = np.asarray(source["teacher"]["warped_x"], dtype=np.float64)
    if len(x) != 64:
        raise ValueError(f"expected the 64-point U10 grid, got {len(x)}")

    fixed_hypers: dict[str, dict[str, float]] | None = None
    fixed_hypers_paths: dict[str, str] | None = None
    if "single_fixed" in args.arms:
        fixed_hypers_paths = parse_fixed_hypers_tokens(args.fixed_hypers_json)
        fixed_hypers = {}
        for family, path in fixed_hypers_paths.items():
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            fixed_hypers[family] = {
                "amplitude": float(payload["median_amplitude"]),
                "lengthscale": float(payload["median_lengthscale"]),
            }

    tasks = enumerate_tasks(args.families, args.replicates, args.replicate_start)
    my_tasks = shard_tasks(tasks, args.workers, shard)

    backend_cache: dict[tuple[tuple[int, float, float, float], int], Any] = {}
    if needs_gpu:
        import jax  # noqa: E402 -- deferred, CUDA_VISIBLE_DEVICES already fixed

        print(
            f"[worker {shard}] JAX {jax.__version__} backend={jax.default_backend()} "
            f"gpu_devices={len(jax.devices('gpu'))} "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} "
            f"gpn_arms={gpn_arms_requested} tasks={len(my_tasks)}",
            flush=True,
        )
        # Built once per (learner spec, particle count) for the whole worker
        # (see module docstring's "GPN backend caching"). M6 families can
        # have distinct learner specs (TA5 vs TC), so the cache key is no
        # longer particle count alone; families that SHARE a spec (TA3/TB)
        # still only compile it once.
        distinct_learners: dict[tuple[int, float, float, float], dict[str, Any]] = {}
        for family in args.families:
            learner = FAMILY_REGISTRY[family]["gpn_learner"]
            distinct_learners[gpn_learner_key(learner)] = learner
        for learner_key in sorted(distinct_learners):
            learner = distinct_learners[learner_key]
            lengthscales = gpn_learner_lengthscales(learner)
            for particles in sorted({GPN_ARM_PARTICLES[arm] for arm in gpn_arms_requested}):
                t0 = time.time()
                backend = deep.DeepGpnGpuBackend(
                    warped_x,
                    learner["depth"],
                    learner["amplitude"],
                    lengthscales,
                    args.noise_std**2,
                    args.kernel_jitter,
                    particles,
                    args.pcn_steps,
                )
                backend_cache[(learner_key, particles)] = backend
                print(
                    f"[worker {shard}] compiled GPN backend learner={learner_key} "
                    f"particles={particles:,} seconds={time.time() - t0:.2f}",
                    flush=True,
                )
    else:
        print(f"[worker {shard}] CPU-only worker (no gpn_* arm requested) tasks={len(my_tasks)}", flush=True)

    started = time.time()
    for family, replicate in my_tasks:
        rep_started = time.time()
        records = run_replicate_all_arms(
            base,
            backend_cache,
            family,
            replicate,
            x,
            warped_x,
            args.arms,
            args.total_observations,
            args.noise_std,
            args.kernel_jitter,
            args.ess_fraction,
            args.pcn_beta,
            args.run_name,
            fixed_hypers,
            fixed_hypers_paths,
        )
        summary_parts = []
        for arm, record in records.items():
            arm_dir = run_dir / family / arm
            arm_dir.mkdir(parents=True, exist_ok=True)
            out_path = arm_dir / f"rep_{replicate:04d}.npz"
            np.savez_compressed(out_path, **record)
            summary_parts.append(f"{arm}:regret={float(record['simple_regret'][-1]):.4f}")
        print(
            f"[worker {shard}] family={family} rep={replicate:04d} "
            f"seconds={time.time() - rep_started:.2f} " + " ".join(summary_parts),
            flush=True,
        )

    print(f"[worker {shard}] done: {len(my_tasks)} replicates in {time.time() - started:.2f}s", flush=True)


def main() -> None:
    args = parse_args()
    if args.worker_shard is None:
        run_orchestrator(args)
    else:
        run_worker(args)


if __name__ == "__main__":
    main()
