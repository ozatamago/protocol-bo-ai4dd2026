#!/usr/bin/env python3
"""U13 multi-teacher matched-calibration replication driver.

Runs many independent teacher/noise/inference replicates of the matched
exact two-layer GPN (U11/U12 machinery) across a small family registry of
teacher/learner hyperparameter settings, and writes one compact ``.npz``
record per replicate for later aggregation by ``u13_aggregate.py``.

Two modes, one script:

* Orchestrator (default, no ``--worker-shard``): pure-Python/argparse/stdlib
  only -- never imports JAX.  Computes the full (family, replicate) task
  list from the precommitted seed protocol, shards it round-robin over
  ``--workers`` subprocesses, and launches each worker as a subprocess of
  ``sys.executable`` running this same file with ``--worker-shard K``, with
  ``CUDA_VISIBLE_DEVICES`` pinned to that worker's GPU slice.  Waits for all
  workers, exits nonzero if any failed.
* Worker (``--worker-shard K``): imports JAX only after ``CUDA_VISIBLE_DEVICES``
  is already fixed (inherited from the parent's subprocess environment) and
  after the ``JAX_ENABLE_X64`` / ``XLA_PYTHON_CLIENT_PREALLOCATE`` env vars are
  set (module import time, following the U11/U12 pattern).  Builds one
  ``ExactGpnGpuBackend`` per family (compiled once), then loops its shard of
  replicates, running one BO trajectory per replicate with a single
  ``--initial-design`` (1, 2, or 4; default 4) shared by every family in the
  run, and writing the precommitted per-replicate record.

Seed protocol (precommitted, U13_U14_PLAN.md; AMENDED 2026-08-19 -- see
U13_U14_PLAN.md's "Amendment (2026-08-19)" note under the seed-protocol
bullet): replicate r (absolute index, i.e. ``--replicate-start`` +
position-within-run; 0-based when ``--replicate-start`` defaults to 0) of
family F with integer ``family_index`` uses
``teacher_seed = 41000000 + 100000*family_index + 10*r``,
``noise_seed = teacher_seed + 1``, ``inference_seed = teacher_seed + 2``.
No draw is ever discarded, re-drawn, or selected.  ``--replicate-start``
(default 0) shifts the replicate list to ``range(replicate_start,
replicate_start + replicates)`` so a rerun can draw fresh, never-before-used
seeds without colliding with any earlier replicate range for the same
family; output file naming (``rep_NNNN.npz``) always uses this absolute r,
never a 0-based position within the run.  The original formula
(``41300000 + 1000*family_index + 10*r``) aliased across families once
r >= 100 (e.g. F3a index 31 at r=100+j collided with F3b index 32 at
r=j); no production data was ever drawn under it, so the amendment carries
no migration burden -- only the M1 pilot used the original formula, and
only on F1 r=0..31, a collision-free range unaffected by the bug.

Family registry (M2): F1 (RBF/RBF), F2a-c (Matern-1/2, 3/2, 5/2 in both
layers), F3a-b (RBF at alternate hyperparameter levels), X1 (mismatched
hyperparameters, RBF/RBF throughout), X2 (mismatched kernel: Matern-1/2
teacher at F1 hypers, RBF learner at F1 hypers).  Every ``backend_type="exact"``
registry entry (the default; F1-F3/X1-X2 all leave it implicit) carries
explicit ``first_kernel``/``second_kernel`` kind strings (``"rbf"``,
``"matern12"``, ``"matern32"``, ``"matern52"``) plus
``amp1``/``ls1``/``amp2``/``ls2`` hypers for both ``teacher`` and ``learner``.

Family registry (M3): F4a-c add the degenerate random-Fourier-feature (RFF)
matched family (``experiments/u13_rff_backend.RffGpnGpuBackend``), one entry
per feature count ``m`` in ``{2, 8, 64}`` (family_index 41/42/43). These set
``backend_type="rff"`` and an integer ``m``; their ``teacher``/``learner``
hypers carry only ``amp1``/``ls1``/``amp2``/``ls2`` (no kernel-kind strings --
there is only one RFF feature construction, precommitted in
``u13_rff_backend.compute_features``). Teacher and learner hypers are
identical (a matched family) and equal to F1's: amp1=0.70, ls1=1.0, amp2=0.70,
ls2=0.50. As ``m -> infinity`` F4 converges in distribution to F1.

Family registry (M4, U14 depth families): TA2/TA3/TA5 add the matched
depth-general GPN family (``experiments/gpn_deep_backend.DeepGpnGpuBackend``),
one entry per depth in ``{2, 3, 5}`` (family_index 71/72/73; TA2 is the
depth-2 validation family, distributionally identical to F1 but drawn at
its own fresh, non-overlapping seed range). These set ``backend_type="deep"``
and an integer ``depth``; their ``teacher``/``learner`` hypers carry
``amplitude`` (scalar, broadcasts to every layer -- all layers are RBF at
amplitude 0.70), ``layer1_lengthscale`` (1.0, on the fixed warped input),
and ``inner_lengthscale`` (0.50, shared by every layer after the first,
including the Rao-Blackwellised last layer) -- precommitted in
U13_U14_PLAN.md's "Precommitted U14 depth families" and the task shared
context. Teacher and learner hypers are identical (a matched family). The
teacher draw (``draw_deep_teacher`` below) and the learner backend both stay
driver/backend-local mirrors of the exact same RNG-order recipe, exactly as
F4's ``draw_rff_teacher``/``u13_rff_backend.compute_features`` mirror each
other.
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


THIS_FILE = Path(__file__).resolve()
EXPERIMENT_ROOT = THIS_FILE.parents[1]
DEFAULT_GRID_SOURCE = (
    EXPERIMENT_ROOT
    / "results"
    / "u10_gpn_ucb_initial_design"
    / "u10_gpn_ucb_initial_design.json"
)
RUN_ROOT = EXPERIMENT_ROOT / "results" / "u13_matched_calibration"

DEFAULT_INITIAL_DESIGN = 4  # --initial-design default; U13 sweeps 1, 2, and 4
N_MAX = 20  # must match u11_exact_gpn_ucb_initial_design.N_MAX

# SEED AMENDMENT (2026-08-19, see U13_U14_PLAN.md "Amendment (2026-08-19)"):
# the original formula 41300000 + 1000*family_index + 10*r aliased across
# families once r >= 100 (e.g. F3a index 31 at r=100+j collided with F3b
# index 32 at r=j). No production data was ever drawn under it -- the M1
# pilot used only F1 r=0..31, a collision-free range -- so this amendment
# applies to every production run from M2 on, with no migration needed.
# Family spacing 100,000 supports up to 10,000 replicates per family with no
# cross-family collision, for every family_index up to 92.
SEED_BASE = 41_000_000
FAMILY_INDEX_SEED_SPACING = 100_000
DEFAULT_AVAILABLE_GPUS = 8

# U11's own particle audit (U11_EXACT_GPN.md, "Particle audit for the
# four-point initial design") only exercised up to 65,536 particles per
# device as safe on a 16GB V100; the U13 pilot's high arm intentionally goes
# beyond that (262,144 global particles split 131,072/device across
# --gpus-per-worker=2). Per-device HBM for the loglik/cross-covariance/
# quantile intermediates grows with local particle count, so silently
# running that same 262,144 total as a single-GPU local_particles=262,144
# (e.g. because a caller omitted --gpus-per-worker 2) is a real OOM risk.
# This ceiling sits strictly between the intended split (131,072/device,
# allowed) and the misconfigured one (262,144/device, blocked).
MAX_SAFE_LOCAL_PARTICLES = 150_000

# Kernel kind strings shared by the family registry below and by the
# driver-local kernel-aware covariance builders in the Worker section.
# "rbf" dispatches to u11.rbf_covariance byte-for-bit; the three matern*
# kinds dispatch to matern_covariance (Matern covariances on scalar inputs,
# r = |d|/ell):
#   matern12: sf2 * exp(-r)
#   matern32: sf2 * (1 + sqrt(3) r) * exp(-sqrt(3) r)
#   matern52: sf2 * (1 + sqrt(5) r + 5 r^2/3) * exp(-sqrt(5) r)
MATERN_ORDERS: tuple[str, ...] = ("matern12", "matern32", "matern52")
KERNEL_KINDS: tuple[str, ...] = ("rbf", *MATERN_ORDERS)

# Precommitted family registry (U13_U14_PLAN.md / task shared context).
# X1 is the deliberately mismatched-hyperparameter control: teacher drawn
# with F1 hypers, learner backend built with F3a hypers (both RBF/RBF). X2
# is the deliberately mismatched-kernel control: teacher drawn with F2a's
# Matern-1/2 kernels at F1's hypers, learner backend built as plain F1
# (RBF/RBF at F1 hypers).
FAMILY_REGISTRY: dict[str, dict[str, Any]] = {
    "F1": {
        "family_index": 1,
        "teacher": {
            "first_kernel": "rbf", "amp1": 0.70, "ls1": 1.0,
            "second_kernel": "rbf", "amp2": 0.70, "ls2": 0.50,
        },
        "learner": {
            "first_kernel": "rbf", "amp1": 0.70, "ls1": 1.0,
            "second_kernel": "rbf", "amp2": 0.70, "ls2": 0.50,
        },
    },
    "F2a": {
        "family_index": 21,
        "teacher": {
            "first_kernel": "matern12", "amp1": 0.70, "ls1": 1.0,
            "second_kernel": "matern12", "amp2": 0.70, "ls2": 0.50,
        },
        "learner": {
            "first_kernel": "matern12", "amp1": 0.70, "ls1": 1.0,
            "second_kernel": "matern12", "amp2": 0.70, "ls2": 0.50,
        },
    },
    "F2b": {
        "family_index": 22,
        "teacher": {
            "first_kernel": "matern32", "amp1": 0.70, "ls1": 1.0,
            "second_kernel": "matern32", "amp2": 0.70, "ls2": 0.50,
        },
        "learner": {
            "first_kernel": "matern32", "amp1": 0.70, "ls1": 1.0,
            "second_kernel": "matern32", "amp2": 0.70, "ls2": 0.50,
        },
    },
    "F2c": {
        "family_index": 23,
        "teacher": {
            "first_kernel": "matern52", "amp1": 0.70, "ls1": 1.0,
            "second_kernel": "matern52", "amp2": 0.70, "ls2": 0.50,
        },
        "learner": {
            "first_kernel": "matern52", "amp1": 0.70, "ls1": 1.0,
            "second_kernel": "matern52", "amp2": 0.70, "ls2": 0.50,
        },
    },
    "F3a": {
        "family_index": 31,
        "teacher": {
            "first_kernel": "rbf", "amp1": 0.70, "ls1": 0.5,
            "second_kernel": "rbf", "amp2": 0.70, "ls2": 0.25,
        },
        "learner": {
            "first_kernel": "rbf", "amp1": 0.70, "ls1": 0.5,
            "second_kernel": "rbf", "amp2": 0.70, "ls2": 0.25,
        },
    },
    "F3b": {
        "family_index": 32,
        "teacher": {
            "first_kernel": "rbf", "amp1": 1.20, "ls1": 1.0,
            "second_kernel": "rbf", "amp2": 1.20, "ls2": 0.50,
        },
        "learner": {
            "first_kernel": "rbf", "amp1": 1.20, "ls1": 1.0,
            "second_kernel": "rbf", "amp2": 1.20, "ls2": 0.50,
        },
    },
    "X1": {
        "family_index": 91,
        "teacher": {
            "first_kernel": "rbf", "amp1": 0.70, "ls1": 1.0,
            "second_kernel": "rbf", "amp2": 0.70, "ls2": 0.50,
        },
        "learner": {
            "first_kernel": "rbf", "amp1": 0.70, "ls1": 0.5,
            "second_kernel": "rbf", "amp2": 0.70, "ls2": 0.25,
        },
    },
    "X2": {
        "family_index": 92,
        "teacher": {
            "first_kernel": "matern12", "amp1": 0.70, "ls1": 1.0,
            "second_kernel": "matern12", "amp2": 0.70, "ls2": 0.50,
        },
        "learner": {
            "first_kernel": "rbf", "amp1": 0.70, "ls1": 1.0,
            "second_kernel": "rbf", "amp2": 0.70, "ls2": 0.50,
        },
    },
    # F4a-c (M3, precommitted U13_U14_PLAN.md / task shared context): matched
    # degenerate random-Fourier-feature 2-layer GP, backend_type="rff",
    # hypers equal to F1's throughout (teacher == learner, a matched family).
    # m -> infinity converges in distribution to F1's exact 2-layer RBF GP.
    "F4a": {
        "family_index": 41,
        "backend_type": "rff",
        "m": 2,
        "teacher": {"amp1": 0.70, "ls1": 1.0, "amp2": 0.70, "ls2": 0.50},
        "learner": {"amp1": 0.70, "ls1": 1.0, "amp2": 0.70, "ls2": 0.50},
    },
    "F4b": {
        "family_index": 42,
        "backend_type": "rff",
        "m": 8,
        "teacher": {"amp1": 0.70, "ls1": 1.0, "amp2": 0.70, "ls2": 0.50},
        "learner": {"amp1": 0.70, "ls1": 1.0, "amp2": 0.70, "ls2": 0.50},
    },
    "F4c": {
        "family_index": 43,
        "backend_type": "rff",
        "m": 64,
        "teacher": {"amp1": 0.70, "ls1": 1.0, "amp2": 0.70, "ls2": 0.50},
        "learner": {"amp1": 0.70, "ls1": 1.0, "amp2": 0.70, "ls2": 0.50},
    },
    # TA2/TA3/TA5 (M4, precommitted U13_U14_PLAN.md / task shared context):
    # matched depth-general GPN, backend_type="deep", all layers RBF at
    # amplitude 0.70, layer-1 lengthscale 1.0 on the warped grid, every
    # later layer (including the RB'd last layer) lengthscale 0.50 on the
    # previous layer's output. Teacher == learner throughout (a matched
    # family). TA2 is the depth-2 validation family: distributionally
    # identical to F1 but at fresh seeds (family_index 71, not 1).
    "TA2": {
        "family_index": 71,
        "backend_type": "deep",
        "depth": 2,
        "teacher": {"amplitude": 0.70, "layer1_lengthscale": 1.0, "inner_lengthscale": 0.50},
        "learner": {"amplitude": 0.70, "layer1_lengthscale": 1.0, "inner_lengthscale": 0.50},
    },
    "TA3": {
        "family_index": 72,
        "backend_type": "deep",
        "depth": 3,
        "teacher": {"amplitude": 0.70, "layer1_lengthscale": 1.0, "inner_lengthscale": 0.50},
        "learner": {"amplitude": 0.70, "layer1_lengthscale": 1.0, "inner_lengthscale": 0.50},
    },
    "TA5": {
        "family_index": 73,
        "backend_type": "deep",
        "depth": 5,
        "teacher": {"amplitude": 0.70, "layer1_lengthscale": 1.0, "inner_lengthscale": 0.50},
        "learner": {"amplitude": 0.70, "layer1_lengthscale": 1.0, "inner_lengthscale": 0.50},
    },
}

BACKEND_TYPES: tuple[str, ...] = ("exact", "rff", "deep")
_REQUIRED_HYPER_KEYS = ("first_kernel", "amp1", "ls1", "second_kernel", "amp2", "ls2")
_RFF_REQUIRED_HYPER_KEYS = ("amp1", "ls1", "amp2", "ls2")
_DEEP_REQUIRED_HYPER_KEYS = ("amplitude", "layer1_lengthscale", "inner_lengthscale")


def _validate_family_registry(registry: dict[str, dict[str, Any]]) -> None:
    """Catch registry typos early: unique family_index, complete kernel-aware hypers.

    Every entry's ``backend_type`` defaults to ``"exact"`` (the U11/U12
    ``ExactGpnGpuBackend`` path, used implicitly by F1-F3/X1-X2, which never
    set the key). ``backend_type="rff"`` (F4a-c) additionally requires a
    positive integer ``m`` and skips the kernel-kind check entirely -- there
    is no ``first_kernel``/``second_kernel`` choice for a random-Fourier-
    feature network, only the one fixed feature construction in
    ``u13_rff_backend.compute_features``. ``backend_type="deep"`` (TA2/TA3/TA5)
    additionally requires an integer ``depth >= 2`` and also skips the
    kernel-kind check -- every layer is hardcoded RBF in
    ``gpn_deep_backend.DeepGpnGpuBackend`` and this module's
    ``draw_deep_teacher``, so there is no kernel-kind choice to validate.
    """
    seen_indices: dict[int, str] = {}
    for family, entry in registry.items():
        family_index = entry["family_index"]
        if family_index in seen_indices:
            raise ValueError(
                f"family_index {family_index} used by both "
                f"{seen_indices[family_index]!r} and {family!r}"
            )
        seen_indices[family_index] = family
        backend_type = entry.get("backend_type", "exact")
        if backend_type not in BACKEND_TYPES:
            raise ValueError(
                f"{family}.backend_type={backend_type!r} not in {BACKEND_TYPES}"
            )
        if backend_type == "rff":
            m_value = entry.get("m")
            if not isinstance(m_value, int) or isinstance(m_value, bool) or m_value <= 0:
                raise ValueError(
                    f"{family}: backend_type='rff' requires a positive int 'm', "
                    f"got {m_value!r}"
                )
            required_keys = _RFF_REQUIRED_HYPER_KEYS
        elif backend_type == "deep":
            depth_value = entry.get("depth")
            if (
                not isinstance(depth_value, int)
                or isinstance(depth_value, bool)
                or depth_value < 2
            ):
                raise ValueError(
                    f"{family}: backend_type='deep' requires an int 'depth' >= 2, "
                    f"got {depth_value!r}"
                )
            required_keys = _DEEP_REQUIRED_HYPER_KEYS
        else:
            required_keys = _REQUIRED_HYPER_KEYS
        for role in ("teacher", "learner"):
            hypers = entry[role]
            missing = [key for key in required_keys if key not in hypers]
            if missing:
                raise ValueError(f"{family}.{role} missing keys {missing}")
            if backend_type == "exact":
                for kernel_key in ("first_kernel", "second_kernel"):
                    if hypers[kernel_key] not in KERNEL_KINDS:
                        raise ValueError(
                            f"{family}.{role}.{kernel_key}={hypers[kernel_key]!r} "
                            f"not in {KERNEL_KINDS}"
                        )


_validate_family_registry(FAMILY_REGISTRY)


def resolve_visible_gpu_ids() -> list[int]:
    """GPU ids visible to *this* process, honouring a preset CUDA_VISIBLE_DEVICES."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw:
        return [int(token) for token in raw.split(",") if token.strip() != ""]
    return list(range(DEFAULT_AVAILABLE_GPUS))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="+", default=["F1"])
    parser.add_argument("--replicates", type=int, required=True)
    parser.add_argument(
        "--replicate-start",
        type=int,
        default=0,
        help=(
            "First absolute replicate index r to run; the replicate list is "
            "range(replicate_start, replicate_start + replicates). File "
            "naming, config_json, and the seed formula all use the absolute "
            "index, so --replicate-start lets a rerun draw fresh, "
            "never-before-used teacher/noise/inference seeds without "
            "colliding with any earlier replicate range (default 0)."
        ),
    )
    parser.add_argument("--particles", type=int, default=65536)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--gpus-per-worker", type=int, default=1)
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument(
        "--initial-design",
        type=int,
        default=DEFAULT_INITIAL_DESIGN,
        choices=(1, 2, 4),
        help="initial design size n0, shared by every family in this run",
    )
    parser.add_argument("--total-observations", type=int, default=20)
    parser.add_argument("--grid-source-json", type=Path, default=DEFAULT_GRID_SOURCE)
    parser.add_argument("--ess-fraction", type=float, default=0.65)
    parser.add_argument("--pcn-steps", type=int, default=48)
    parser.add_argument("--pcn-beta", type=float, default=0.30)
    parser.add_argument("--noise-std", type=float, default=0.10)
    parser.add_argument("--kernel-jitter", type=float, default=1e-8)
    parser.add_argument(
        "--allow-large-local-particles",
        action="store_true",
        help=(
            "Bypass the safety check on --particles // --gpus-per-worker "
            f"(ceiling {MAX_SAFE_LOCAL_PARTICLES:,}); only U11's own particle "
            "audit up to 65,536/device is empirically verified safe on a "
            "16GB V100, so raising this requires knowingly accepting OOM risk."
        ),
    )
    parser.add_argument(
        "--worker-shard",
        type=int,
        default=None,
        help=argparse.SUPPRESS,  # internal: selects worker mode
    )
    args = parser.parse_args()

    unknown = [f for f in args.families if f not in FAMILY_REGISTRY]
    if unknown:
        parser.error(
            f"--families: unknown {unknown}; choices are {sorted(FAMILY_REGISTRY)}"
        )
    if args.replicates <= 0:
        parser.error("--replicates must be positive")
    if args.replicate_start < 0:
        parser.error("--replicate-start must be >= 0")
    if args.replicate_start + args.replicates > 9999:
        parser.error(
            f"--replicate-start={args.replicate_start} + --replicates="
            f"{args.replicates} = {args.replicate_start + args.replicates} "
            "exceeds 9999; the seed protocol's family spacing "
            f"({FAMILY_INDEX_SEED_SPACING:,}) only supports replicate "
            "indices r in [0, 9999] with no cross-family collision"
        )
    if args.workers <= 0 or args.gpus_per_worker <= 0:
        parser.error("--workers and --gpus-per-worker must be positive")
    if args.particles <= 0 or args.particles % args.gpus_per_worker != 0:
        parser.error(
            f"--particles={args.particles} must be positive and divisible by "
            f"--gpus-per-worker={args.gpus_per_worker}"
        )
    local_particles = args.particles // args.gpus_per_worker
    if local_particles > MAX_SAFE_LOCAL_PARTICLES and not args.allow_large_local_particles:
        parser.error(
            f"--particles={args.particles} // --gpus-per-worker="
            f"{args.gpus_per_worker} = {local_particles:,} local particles per "
            f"device, above the safety ceiling of {MAX_SAFE_LOCAL_PARTICLES:,} "
            "(U11's own particle audit only verified up to 65,536/device as "
            "safe on a 16GB V100; e.g. the U13 pilot's 262,144-particle high "
            "arm needs --gpus-per-worker 2, not the default 1). Increase "
            "--gpus-per-worker to match --particles, reduce --particles, or "
            "pass --allow-large-local-particles to override at your own risk."
        )
    if not (args.initial_design <= args.total_observations <= N_MAX):
        parser.error(
            f"--total-observations must be in [{args.initial_design},{N_MAX}] "
            f"(initial_design={args.initial_design})"
        )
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
    if args.worker_shard is not None and not (0 <= args.worker_shard < args.workers):
        parser.error(f"--worker-shard must be in [0,{args.workers})")
    if args.worker_shard is None:
        # Only the orchestrator needs (and can correctly check) the *total*
        # visible GPU budget; a worker's own CUDA_VISIBLE_DEVICES is already
        # narrowed to just its own slice by the time it parses args.
        visible = resolve_visible_gpu_ids()
        needed = args.workers * args.gpus_per_worker
        if needed > len(visible):
            parser.error(
                f"workers*gpus_per_worker={needed} exceeds visible GPUs="
                f"{len(visible)} ({visible})"
            )
    return args


def enumerate_tasks(
    families: list[str], replicates: int, replicate_start: int = 0
) -> list[tuple[str, int]]:
    """Full (family, replicate) task list, family-major, replicate-minor.

    ``replicate`` values are absolute indices in
    ``range(replicate_start, replicate_start + replicates)``, not 0-based
    positions within this run -- this is what makes file naming, seeds, and
    sharding all agree on the same absolute r.
    """
    return [
        (family, r)
        for family in families
        for r in range(replicate_start, replicate_start + replicates)
    ]


def shard_tasks(
    tasks: list[tuple[str, int]], workers: int, shard: int
) -> list[tuple[str, int]]:
    return tasks[shard::workers]


def build_worker_argv(args: argparse.Namespace, shard: int) -> list[str]:
    argv = ["--families", *args.families]
    argv += [
        "--replicates", str(args.replicates),
        "--replicate-start", str(args.replicate_start),
        "--particles", str(args.particles),
        "--workers", str(args.workers),
        "--gpus-per-worker", str(args.gpus_per_worker),
        "--run-name", args.run_name,
        "--initial-design", str(args.initial_design),
        "--total-observations", str(args.total_observations),
        "--grid-source-json", str(args.grid_source_json),
        "--ess-fraction", str(args.ess_fraction),
        "--pcn-steps", str(args.pcn_steps),
        "--pcn-beta", str(args.pcn_beta),
        "--noise-std", str(args.noise_std),
        "--kernel-jitter", str(args.kernel_jitter),
        "--worker-shard", str(shard),
    ]
    if args.allow_large_local_particles:
        argv.append("--allow-large-local-particles")
    return argv


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def run_orchestrator(args: argparse.Namespace) -> None:
    visible_ids = resolve_visible_gpu_ids()
    run_dir = RUN_ROOT / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    tasks = enumerate_tasks(args.families, args.replicates, args.replicate_start)
    tasks_per_worker = {
        k: shard_tasks(tasks, args.workers, k) for k in range(args.workers)
    }

    run_config: dict[str, Any] = {
        "run_name": args.run_name,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": socket.gethostname(),
        "script": str(THIS_FILE),
        "cli_args": {
            "families": list(args.families),
            "replicates": args.replicates,
            "replicate_start": args.replicate_start,
            "particles": args.particles,
            "workers": args.workers,
            "gpus_per_worker": args.gpus_per_worker,
            "run_name": args.run_name,
            "initial_design": args.initial_design,
            "total_observations": args.total_observations,
            "grid_source_json": str(args.grid_source_json.resolve()),
            "ess_fraction": args.ess_fraction,
            "pcn_steps": args.pcn_steps,
            "pcn_beta": args.pcn_beta,
            "noise_std": args.noise_std,
            "kernel_jitter": args.kernel_jitter,
            "allow_large_local_particles": args.allow_large_local_particles,
        },
        "initial_design": args.initial_design,
        "family_registry": FAMILY_REGISTRY,
        "seed_protocol": (
            "AMENDED 2026-08-19 (see U13_U14_PLAN.md 'Amendment (2026-08-19)'): "
            "teacher_seed = 41000000 + 100000*family_index + 10*replicate; "
            "noise_seed = teacher_seed + 1; inference_seed = teacher_seed + 2. "
            "Superseded formula, never used for production data (only the "
            "collision-free M1 pilot, F1 r=0..31): "
            "teacher_seed = 41300000 + 1000*family_index + 10*replicate."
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
        f"total tasks={len(tasks)} families={args.families} "
        f"replicates={args.replicates} workers={args.workers} "
        f"gpus_per_worker={args.gpus_per_worker} particles={args.particles}",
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
            f"launching worker {k}: gpus={gpu_ids} "
            f"tasks={len(tasks_per_worker[k])} log={log_path}",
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
            print(
                f"WORKER {k} FAILED rc={rc}; see {run_dir / f'driver_log_worker{k}.txt'}",
                flush=True,
            )
        raise SystemExit(1)
    print("all workers succeeded", flush=True)


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


def matern_covariance(
    values: np.ndarray, amplitude: float, lengthscale: float, order: str
) -> np.ndarray:
    """Matern covariance on scalar inputs; see ``MATERN_ORDERS`` comment above.

    ``order`` is one of the ``MATERN_ORDERS`` strings; ``r = |d|/ell`` where
    ``d`` is the pairwise difference of ``values``:
      matern12: sf2 * exp(-r)
      matern32: sf2 * (1 + sqrt(3) r) * exp(-sqrt(3) r)
      matern52: sf2 * (1 + sqrt(5) r + 5 r^2/3) * exp(-sqrt(5) r)
    """
    if order not in MATERN_ORDERS:
        raise ValueError(f"unknown matern order {order!r}; expected one of {MATERN_ORDERS}")
    difference = values[:, None] - values[None, :]
    r = np.abs(difference) / lengthscale
    sf2 = amplitude**2
    if order == "matern12":
        return sf2 * np.exp(-r)
    if order == "matern32":
        s3 = math.sqrt(3.0)
        return sf2 * (1.0 + s3 * r) * np.exp(-s3 * r)
    s5 = math.sqrt(5.0)
    return sf2 * (1.0 + s5 * r + (5.0 / 3.0) * r * r) * np.exp(-s5 * r)


def covariance_for_kernel(
    base_module: Any,
    kernel: str,
    values: np.ndarray,
    amplitude: float,
    lengthscale: float,
) -> np.ndarray:
    """Dispatch to ``base_module.rbf_covariance`` (RBF) or ``matern_covariance``.

    Kept driver-local rather than folded into u11/u12 so the RBF path stays
    a byte-identical call to the same ``base_module.rbf_covariance`` used
    throughout U11/U12/U13 to date -- no behaviour change for F1/F3a/F3b/X1.
    """
    if kernel == "rbf":
        return base_module.rbf_covariance(values, amplitude, lengthscale)
    return matern_covariance(values, amplitude, lengthscale, kernel)


def draw_matched_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    first_kernel: str,
    first_amplitude: float,
    first_lengthscale: float,
    second_kernel: str,
    second_amplitude: float,
    second_lengthscale: float,
    jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Driver-local, kernel-aware teacher draw. Draw once, no rejection/selection.

    Deliberately does NOT call ``u12_matched_exact_gpn_quantile_ucb`` (which
    hardcodes RBF) or modify it. Instead this reproduces its exact
    computation -- and exact RNG call order -- generalised only in how the
    two covariance matrices are built:
      1. ``first_value = first_cholesky @ teacher_rng.normal(...)``
      2. ``truth = second_cholesky @ teacher_rng.normal(...)`` (same
         ``teacher_rng`` stream, second call)
      3. ``noise`` from a separate ``noise_seed`` rng.
    When both kernels are ``"rbf"`` this is byte-identical to
    ``u12.draw_matched_teacher`` given the same arguments and seeds, so
    F1/F3a/F3b/X1 teachers are unchanged by this generalisation. F2a-c/X2
    route their covariance construction through ``matern_covariance``
    instead.
    """
    first_covariance = covariance_for_kernel(
        base_module, first_kernel, warped_x, first_amplitude, first_lengthscale
    )
    first_cholesky, first_jitter = base_module.stable_cholesky(
        first_covariance, jitter
    )
    teacher_rng = np.random.default_rng(teacher_seed)
    first_value = first_cholesky @ teacher_rng.normal(size=len(warped_x))
    second_covariance = covariance_for_kernel(
        base_module, second_kernel, first_value, second_amplitude, second_lengthscale
    )
    second_cholesky, second_jitter = base_module.stable_cholesky(
        second_covariance, jitter
    )
    truth = second_cholesky @ teacher_rng.normal(size=len(warped_x))
    noise = np.random.default_rng(noise_seed).normal(
        scale=noise_std, size=len(warped_x)
    )
    return first_value, truth, noise, first_jitter, second_jitter


def draw_rff_teacher(
    warped_x: np.ndarray,
    m: int,
    first_amplitude: float,
    first_lengthscale: float,
    second_amplitude: float,
    second_lengthscale: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Driver-local F4 teacher draw: degenerate 2-layer random-Fourier-feature GP.

    EXACT RNG call order precommitted in U13_U14_PLAN.md / the task shared
    context -- a single ``rng`` stream (seeded by ``teacher_seed``) for every
    latent draw, in this exact order, then a SEPARATE ``noise_seed`` stream
    for the observation noise (mirroring ``draw_matched_teacher``'s
    two-stream convention so F1/F4 teachers are seed-role-compatible)::

        omega1 = rng.normal(size=m) / ls1;  b1 = rng.uniform(0, 2*pi, size=m)
        a      = rng.normal(size=m)
        omega2 = rng.normal(size=m) / ls2;  b2 = rng.uniform(0, 2*pi, size=m)
        v      = rng.normal(size=m)
        h(x) = sqrt(2*amp1**2/m) * cos(warped_x*omega1 + b1) @ a
        g(x) = sqrt(2*amp2**2/m) * cos(h(x)*omega2 + b2) @ v

    The feature scale/phase construction is byte-identical to
    ``u13_rff_backend.compute_features`` (same ``scale1``/``scale2``
    formulas, same ``phase = value*omega + b`` convention) so the matched
    learner's degenerate kernel is exactly this teacher's data-generating
    process. As ``m -> infinity`` this converges in distribution to F1's
    exact 2-layer RBF GP. Returns ``(first_value, truth, noise)`` i.e.
    ``(h, g, noise)`` -- no jitter values, since an RFF feature draw never
    builds a covariance matrix that needs one.
    """
    rng = np.random.default_rng(teacher_seed)
    omega1 = rng.normal(size=m) / first_lengthscale
    b1 = rng.uniform(0.0, 2.0 * math.pi, size=m)
    a = rng.normal(size=m)
    omega2 = rng.normal(size=m) / second_lengthscale
    b2 = rng.uniform(0.0, 2.0 * math.pi, size=m)
    v = rng.normal(size=m)

    scale1 = math.sqrt(2.0 * first_amplitude**2 / m)
    scale2 = math.sqrt(2.0 * second_amplitude**2 / m)

    phase1 = warped_x[:, None] * omega1[None, :] + b1[None, :]
    first_value = scale1 * (np.cos(phase1) @ a)

    phase2 = first_value[:, None] * omega2[None, :] + b2[None, :]
    truth = scale2 * (np.cos(phase2) @ v)

    noise = np.random.default_rng(noise_seed).normal(
        scale=noise_std, size=len(warped_x)
    )
    return first_value, truth, noise


def draw_deep_teacher(
    base_module: Any,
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
    """Driver-local TA2/TA3/TA5 teacher draw: exact precommitted depth-D recipe.

    EXACT RNG call order (U13_U14_PLAN.md "Depth-general backend" / task
    shared context): a single ``rng`` stream seeded by ``teacher_seed`` draws
    every hidden layer and the last (truth) layer in sequence, then a
    SEPARATE ``noise_seed`` stream draws the observation noise (mirroring
    ``draw_matched_teacher``'s and ``draw_rff_teacher``'s two-stream
    convention)::

        rng = np.random.default_rng(teacher_seed)
        h = chol(RBF(warped_x, amplitude, layer1_lengthscale)) @ rng.normal(size=64)
        for k = 2..D-1: h = chol(RBF(h, amplitude, inner_lengthscale)) @ rng.normal(size=64)
        truth = chol(RBF(h, amplitude, inner_lengthscale)) @ rng.normal(size=64)
        noise = np.random.default_rng(noise_seed).normal(scale=noise_std, size=64)

    For ``depth=2`` this is byte-identical to ``draw_matched_teacher`` given
    RBF/RBF kernels at ``(amp1=amplitude, ls1=layer1_lengthscale,
    amp2=amplitude, ls2=inner_lengthscale)`` and the same seeds -- both draw
    ``first_cholesky @ rng.normal(...)`` then ``second_cholesky @
    rng.normal(...)`` from the same ``teacher_seed`` stream, then noise from
    a separate ``noise_seed`` stream; verified by this module's self-test
    (see U14_INTEGRATION notes / task report). Kept driver-local rather than
    imported from ``gpn_deep_backend.draw_deep_teacher`` (which implements
    the identical recipe for that module's own self-tests) for the same
    reason ``draw_rff_teacher`` is driver-local rather than calling into
    ``u13_rff_backend``: the driver owns every teacher draw, backend modules
    own only the matched learner.

    Returns ``(h_last, truth, noise, hidden_stack)`` where ``hidden_stack``
    has shape ``(depth-1, len(warped_x))`` and ``hidden_stack[-1] ==
    h_last``. ``h_last`` (``h_{D-1}``, the last hidden layer immediately
    before the Rao-Blackwellised output layer) is stored in the existing
    ``"first_layer"`` npz key -- its role there generalises from "the first
    hidden layer" at depth=2 to "the last hidden layer" at depth>2, per
    U13_U14_PLAN.md / the task shared context -- and the full
    ``hidden_stack`` is stored in the additive ``"hidden_stack"`` key.
    """
    if depth < 2:
        raise ValueError(f"depth must be >= 2, got {depth}")
    rng = np.random.default_rng(teacher_seed)
    grid = len(warped_x)
    first_covariance = base_module.rbf_covariance(warped_x, amplitude, layer1_lengthscale)
    first_cholesky, _ = base_module.stable_cholesky(first_covariance, jitter)
    h = first_cholesky @ rng.normal(size=grid)
    hidden = [h.copy()]
    for _ in range(2, depth):
        inner_covariance = base_module.rbf_covariance(h, amplitude, inner_lengthscale)
        inner_cholesky, _ = base_module.stable_cholesky(inner_covariance, jitter)
        h = inner_cholesky @ rng.normal(size=grid)
        hidden.append(h.copy())
    last_covariance = base_module.rbf_covariance(h, amplitude, inner_lengthscale)
    last_cholesky, _ = base_module.stable_cholesky(last_covariance, jitter)
    truth = last_cholesky @ rng.normal(size=grid)
    noise = np.random.default_rng(noise_seed).normal(scale=noise_std, size=grid)
    hidden_stack = np.asarray(hidden, dtype=np.float64)
    return h, truth, noise, hidden_stack


def build_backend(
    base_module: Any,
    warped_x: np.ndarray,
    learner: dict[str, Any],
    noise_std: float,
    kernel_jitter: float,
    particles: int,
    pcn_steps: int,
    backend_type: str = "exact",
    m: int | None = None,
    rff_module: Any = None,
    depth: int | None = None,
    deep_module: Any = None,
) -> tuple[Any, float]:
    if backend_type == "deep":
        if deep_module is None or depth is None:
            raise ValueError("backend_type='deep' requires both deep_module and depth")
        lengthscales = [learner["layer1_lengthscale"]] + [
            learner["inner_lengthscale"]
        ] * (depth - 1)
        backend = deep_module.DeepGpnGpuBackend(
            warped_x,
            depth,
            learner["amplitude"],
            lengthscales,
            noise_std**2,
            kernel_jitter,
            particles,
            pcn_steps,
        )
        return backend, backend.first_jitter_used
    if backend_type == "rff":
        if rff_module is None or m is None:
            raise ValueError("backend_type='rff' requires both rff_module and m")
        backend = rff_module.RffGpnGpuBackend(
            warped_x,
            learner["amp1"],
            learner["ls1"],
            learner["amp2"],
            learner["ls2"],
            noise_std**2,
            m,
            particles,
            pcn_steps,
        )
        # No jitter concept here (see RffGpnGpuBackend.__init__'s docstring):
        # every relevant matrix is strictly PD from noise_variance alone.
        return backend, 0.0
    first_covariance = covariance_for_kernel(
        base_module, learner["first_kernel"], warped_x, learner["amp1"], learner["ls1"]
    )
    first_cholesky, used_jitter = base_module.stable_cholesky(
        first_covariance, kernel_jitter
    )
    backend = base_module.ExactGpnGpuBackend(
        first_cholesky,
        learner["amp2"],
        learner["ls2"],
        noise_std**2,
        kernel_jitter,
        particles,
        pcn_steps,
        second_kernel=learner["second_kernel"],
    )
    return backend, used_jitter


def run_replicate(
    base_module: Any,
    backend: Any,
    x: np.ndarray,
    warped_x: np.ndarray,
    family: str,
    family_index: int,
    replicate: int,
    replicate_start: int,
    teacher_hypers: dict[str, Any],
    learner_hypers: dict[str, Any],
    noise_std: float,
    kernel_jitter: float,
    learner_first_jitter_used: float,
    n0: int,
    total_observations: int,
    ess_fraction: float,
    pcn_beta: float,
    particles: int,
    run_name: str,
    backend_type: str = "exact",
    m: int | None = None,
    depth: int | None = None,
) -> dict[str, Any]:
    """One matched teacher/noise/inference replicate -> precommitted record dict.

    ``replicate`` is the ABSOLUTE replicate index r (not a 0-based position
    within this run); the seed formula and output file naming both use this
    absolute index, so a rerun with ``--replicate-start`` draws fresh,
    never-before-used seeds. ``replicate_start`` is carried only for
    provenance in ``config_json``. ``backend_type``/``m``/``depth`` select the
    teacher draw path below; for ``backend_type="exact"`` (F1-F3/X1-X2)
    everything is byte-identical to before this parameter existed.
    """
    # SEED AMENDMENT (2026-08-19): teacher_seed = 41000000 + 100000*family_index
    # + 10*replicate, superseding the aliasing-prone 41300000 + 1000*family_index
    # + 10*replicate formula (see the module docstring and U13_U14_PLAN.md).
    teacher_seed = SEED_BASE + FAMILY_INDEX_SEED_SPACING * family_index + 10 * replicate
    noise_seed = teacher_seed + 1
    inference_seed = teacher_seed + 2

    hidden_stack: np.ndarray | None = None
    if backend_type == "deep":
        assert depth is not None, "backend_type='deep' requires depth"
        first_value, truth, noise, hidden_stack = draw_deep_teacher(
            base_module,
            warped_x,
            depth,
            teacher_hypers["amplitude"],
            teacher_hypers["layer1_lengthscale"],
            teacher_hypers["inner_lengthscale"],
            kernel_jitter,
            teacher_seed,
            noise_seed,
            noise_std,
        )
        # Per-layer jitter is not tracked separately for depth > 2 (every
        # layer's stable_cholesky call uses the same requested
        # kernel_jitter, already recorded verbatim in
        # config["kernel_jitter_requested"]); these two provenance fields
        # simply echo that nominal value rather than adding a third jitter
        # schema just for this backend_type.
        teacher_first_jitter = float(kernel_jitter)
        teacher_second_jitter = float(kernel_jitter)
    elif backend_type == "rff":
        assert m is not None, "backend_type='rff' requires m"
        first_value, truth, noise = draw_rff_teacher(
            warped_x,
            m,
            teacher_hypers["amp1"],
            teacher_hypers["ls1"],
            teacher_hypers["amp2"],
            teacher_hypers["ls2"],
            teacher_seed,
            noise_seed,
            noise_std,
        )
        teacher_first_jitter = 0.0
        teacher_second_jitter = 0.0
    else:
        (
            first_value,
            truth,
            noise,
            teacher_first_jitter,
            teacher_second_jitter,
        ) = draw_matched_teacher(
            base_module,
            warped_x,
            teacher_hypers["first_kernel"],
            teacher_hypers["amp1"],
            teacher_hypers["ls1"],
            teacher_hypers["second_kernel"],
            teacher_hypers["amp2"],
            teacher_hypers["ls2"],
            kernel_jitter,
            teacher_seed,
            noise_seed,
            noise_std,
        )
    noisy_truth = truth + noise

    latent = backend.initialise(inference_seed)
    logweights = np.full(backend.n_particles, -math.log(backend.n_particles))
    old_loglik = np.zeros(backend.n_particles, dtype=np.float64)
    observed: list[int] = []
    initial = base_module.initial_indices(x, n0)
    resampling_count = 0
    last_acceptance: float | None = None

    for index in initial:
        observed.append(index)
        effective_beta = pcn_beta * min(1.0, math.sqrt(4.0 / len(observed)))
        (
            latent,
            old_loglik,
            logweights,
            _,
            acceptance,
            resampling_count,
        ) = base_module.assimilate(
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
        if acceptance is not None:
            last_acceptance = acceptance

    n_rounds = total_observations - n0 + 1
    levels = np.asarray(base_module.EXTENDED_QUANTILE_LEVELS, dtype=np.float64)
    n_levels = levels.shape[0]
    grid_size = x.shape[0]

    rounds = np.arange(n0, total_observations + 1, dtype=np.int64)
    mean_arr = np.zeros((n_rounds, grid_size), dtype=np.float64)
    sd_arr = np.zeros((n_rounds, grid_size), dtype=np.float64)
    quantiles_arr = np.zeros((n_rounds, n_levels, grid_size), dtype=np.float64)
    pit_arr = np.zeros((n_rounds, grid_size), dtype=np.float64)
    rmse_arr = np.zeros(n_rounds, dtype=np.float64)
    integrated_variance_arr = np.zeros(n_rounds, dtype=np.float64)
    simple_regret_arr = np.zeros(n_rounds, dtype=np.float64)
    ess_arr = np.zeros(n_rounds, dtype=np.float64)
    resampling_count_arr = np.zeros(n_rounds, dtype=np.int64)
    pcn_acceptance_arr = np.full(n_rounds, np.nan, dtype=np.float64)
    max_cdf_error_arr = np.zeros(n_rounds, dtype=np.float64)
    recommendation_index_arr = np.zeros(n_rounds, dtype=np.int64)
    # Belt-and-braces per-round non-finite localizer (all backend_types):
    # u13_aggregate.py's isfinite guard already catches any non-finite value
    # anywhere in a whole family/run, but only names the offending field, not
    # the replicate/round -- see gpn_deep_backend.py's module docstring
    # ("Chunk-size floating-point sensitivity...") for why an ill-conditioned
    # per-particle inner-layer covariance could in principle push a silent
    # NaN through DeepGpnGpuBackend's pushforward (jnp.linalg.cholesky
    # returns NaN rather than raising). Counted directly from this round's
    # posterior_summary_extended outputs -- the earliest point any such NaN
    # becomes externally visible, regardless of which backend produced it.
    nonfinite_count_arr = np.zeros(n_rounds, dtype=np.int64)

    true_maximum = float(np.max(truth))
    true_maximizer = int(np.argmax(truth))

    round_i = 0
    while len(observed) <= total_observations:
        weights, ess = base_module.normalize_logweights(logweights)
        obs_indices, y_padded, active = base_module.padded_observations(
            observed, noisy_truth
        )
        (
            mean,
            variance,
            within_variance,
            quantiles,
            cdf_at_quantiles,
            pit,
        ) = backend.posterior_summary_extended(
            latent, weights, obs_indices, y_padded, active, truth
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

        mean_arr[round_i] = mean
        sd_arr[round_i] = sd
        quantiles_arr[round_i] = quantiles
        pit_arr[round_i] = pit
        rmse_arr[round_i] = float(np.sqrt(np.mean((mean - truth) ** 2)))
        integrated_variance_arr[round_i] = float(np.mean(variance))
        simple_regret_arr[round_i] = float(true_maximum - truth[recommendation])
        ess_arr[round_i] = ess
        resampling_count_arr[round_i] = resampling_count
        pcn_acceptance_arr[round_i] = (
            last_acceptance if last_acceptance is not None else np.nan
        )
        max_cdf_error_arr[round_i] = float(
            np.max(np.abs(cdf_at_quantiles - levels[:, None]))
        )
        recommendation_index_arr[round_i] = recommendation
        nonfinite_count_arr[round_i] = int(
            np.count_nonzero(~np.isfinite(mean))
            + np.count_nonzero(~np.isfinite(sd))
            + np.count_nonzero(~np.isfinite(quantiles))
            + np.count_nonzero(~np.isfinite(pit))
        )
        round_i += 1

        if next_index is None:
            break
        observed.append(next_index)
        effective_beta = pcn_beta * min(1.0, math.sqrt(4.0 / len(observed)))
        (
            latent,
            old_loglik,
            logweights,
            _,
            acceptance,
            resampling_count,
        ) = base_module.assimilate(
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
        if acceptance is not None:
            last_acceptance = acceptance

    assert round_i == n_rounds, f"expected {n_rounds} rounds, recorded {round_i}"
    observed_indices = np.asarray(observed, dtype=np.int64)
    initial_indices_arr = np.asarray(initial, dtype=np.int64)

    config = {
        "family": family,
        "family_index": family_index,
        "backend_type": backend_type,
        "m": m,
        "depth": depth,
        "replicate": replicate,
        "replicate_start": replicate_start,
        "seeds": {
            "teacher_seed": teacher_seed,
            "noise_seed": noise_seed,
            "inference_seed": inference_seed,
        },
        "hypers": {"teacher": teacher_hypers, "learner": learner_hypers},
        "particles": particles,
        "n0": n0,
        "total_observations": total_observations,
        "noise_std": noise_std,
        "kernel_jitter_requested": kernel_jitter,
        "jitter_used": {
            "teacher_first": teacher_first_jitter,
            "teacher_second": teacher_second_jitter,
            "learner_first": learner_first_jitter_used,
        },
        "ess_fraction": ess_fraction,
        "pcn_steps": backend.pcn_steps,
        "pcn_beta": pcn_beta,
        "pcn_beta_schedule": "beta*min(1,sqrt(4/n_observations))",
        "run_name": run_name,
    }

    record: dict[str, Any] = {
        "x": x.astype(np.float64),
        "truth": truth.astype(np.float64),
        "noisy_truth": noisy_truth.astype(np.float64),
        # For backend_type="deep" this holds h_{D-1} (the last hidden layer,
        # immediately before the RB'd output layer), not h_1 -- see
        # draw_deep_teacher's docstring. Unchanged for exact/rff families.
        "first_layer": first_value.astype(np.float64),
        "rounds": rounds,
        "mean": mean_arr,
        "sd": sd_arr,
        "quantiles": quantiles_arr,
        "pit": pit_arr,
        "rmse": rmse_arr,
        "integrated_variance": integrated_variance_arr,
        "simple_regret": simple_regret_arr,
        "ess": ess_arr,
        "resampling_count": resampling_count_arr,
        "pcn_acceptance": pcn_acceptance_arr,
        "max_cdf_error": max_cdf_error_arr,
        "observed_indices": observed_indices,
        "initial_indices": initial_indices_arr,
        "recommendation_index": recommendation_index_arr,
        "true_maximizer_index": np.int64(true_maximizer),
        "config_json": json.dumps(config),
        # Additive key, all backend_types (u13_aggregate.py's fixed
        # _STACK_KEYS ignores unknown keys, so this is safe for every
        # existing family/run): per-round count of non-finite entries across
        # this round's (mean, sd, quantiles, pit), localizing any future
        # non-finite occurrence to a specific replicate+round instead of only
        # the whole-family "some field somewhere is non-finite" guard in
        # u13_aggregate.compute_diagnostics.
        "nonfinite_count": nonfinite_count_arr,
    }
    if hidden_stack is not None:
        # Additive key (U13_U14_PLAN.md / task shared context): the full
        # (depth-1, 64) hidden-layer stack for backend_type="deep" families
        # only. u13_aggregate.py never reads this key (schema-driven, fixed
        # _STACK_KEYS), so its presence/absence across families is safe.
        record["hidden_stack"] = hidden_stack.astype(np.float64)
    return record


def run_worker(args: argparse.Namespace) -> None:
    import jax  # noqa: E402 -- deferred: CUDA_VISIBLE_DEVICES already fixed
    import u11_exact_gpn_ucb_initial_design as base  # noqa: E402
    import u13_rff_backend as rff  # noqa: E402 -- F4 backend, same deferred-import reason
    import gpn_deep_backend as deep  # noqa: E402 -- TA2/TA3/TA5 backend, same reason

    assert base.N_MAX == N_MAX, "u11 N_MAX drifted from u13's local copy"

    shard = args.worker_shard
    run_dir = RUN_ROOT / args.run_name
    source = json.loads(args.grid_source_json.resolve().read_text(encoding="utf-8"))
    x = np.asarray(source["teacher"]["x"], dtype=np.float64)
    warped_x = np.asarray(source["teacher"]["warped_x"], dtype=np.float64)
    if len(x) != 64:
        raise ValueError(f"expected the 64-point U10 grid, got {len(x)}")

    tasks = enumerate_tasks(args.families, args.replicates, args.replicate_start)
    my_tasks = shard_tasks(tasks, args.workers, shard)
    print(
        f"[worker {shard}] JAX {jax.__version__} backend={jax.default_backend()} "
        f"gpu_devices={len(jax.devices('gpu'))} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} "
        f"particles={args.particles} tasks={len(my_tasks)}",
        flush=True,
    )

    backend_cache: dict[str, tuple[Any, float]] = {}
    started = time.time()
    for family, replicate in my_tasks:
        entry = FAMILY_REGISTRY[family]
        backend_type = entry.get("backend_type", "exact")
        m = entry.get("m")
        depth = entry.get("depth")
        if family not in backend_cache:
            t0 = time.time()
            backend, used_jitter = build_backend(
                base,
                warped_x,
                entry["learner"],
                args.noise_std,
                args.kernel_jitter,
                args.particles,
                args.pcn_steps,
                backend_type=backend_type,
                m=m,
                rff_module=rff,
                depth=depth,
                deep_module=deep,
            )
            backend_cache[family] = (backend, used_jitter)
            print(
                f"[worker {shard}] compiled backend family={family} "
                f"backend_type={backend_type} "
                f"first_jitter_used={used_jitter:g} "
                f"seconds={time.time() - t0:.2f}",
                flush=True,
            )
        backend, learner_first_jitter_used = backend_cache[family]

        rep_started = time.time()
        record = run_replicate(
            base,
            backend,
            x,
            warped_x,
            family,
            entry["family_index"],
            replicate,
            args.replicate_start,
            entry["teacher"],
            entry["learner"],
            args.noise_std,
            args.kernel_jitter,
            learner_first_jitter_used,
            args.initial_design,
            args.total_observations,
            args.ess_fraction,
            args.pcn_beta,
            args.particles,
            args.run_name,
            backend_type=backend_type,
            m=m,
            depth=depth,
        )
        family_dir = run_dir / family
        family_dir.mkdir(parents=True, exist_ok=True)
        out_path = family_dir / f"rep_{replicate:04d}.npz"
        np.savez_compressed(out_path, **record)

        total_nonfinite = int(np.sum(record["nonfinite_count"]))
        if total_nonfinite:
            bad_rounds = np.flatnonzero(record["nonfinite_count"]).tolist()
            print(
                f"[worker {shard}] NON-FINITE VALUES DETECTED: family={family} "
                f"rep={replicate:04d} total_count={total_nonfinite} "
                f"round_indices_0based={bad_rounds} -> {out_path}",
                flush=True,
            )

        final_rmse = float(record["rmse"][-1])
        final_regret = float(record["simple_regret"][-1])
        final_ess = float(record["ess"][-1])
        print(
            f"[worker {shard}] family={family} rep={replicate:04d} "
            f"seconds={time.time() - rep_started:.2f} "
            f"rmse={final_rmse:.6f} regret={final_regret:.6f} "
            f"ess={final_ess:.1f} -> {out_path}",
            flush=True,
        )

    print(
        f"[worker {shard}] done: {len(my_tasks)} replicates in "
        f"{time.time() - started:.2f}s",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    if args.worker_shard is None:
        run_orchestrator(args)
    else:
        run_worker(args)


if __name__ == "__main__":
    main()
