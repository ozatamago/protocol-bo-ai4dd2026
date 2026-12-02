#!/usr/bin/env python3
"""U15 protocol-bandits calibration replication driver.

Runs many independent teacher/noise/inference replicates of the matched
Protocol-bandits shared learner (``u15_protocol_backend.SharedProtocolGpnBackend``)
over the joint 256-point (protocol, x) arm space precommitted in
``U15_PROTOCOL_BANDITS_PLAN.md``, and writes one compact ``.npz`` record per
replicate for later aggregation by ``u15_aggregate.py``. Follows the
``u13_matched_calibration.py`` orchestrator/worker pattern exactly (subprocess
sharding, CUDA pinning before jax import, ``derive_stream_seed``-based
internal SMC streams) generalised from the single-protocol 64-point grid to
the four-protocol 256-point joint arm space with its own ``N_MAX_U15 = 40``
padding capacity (owned by ``u15_protocol_backend.py``; u11/u12/u13/u14
production files are never imported at module scope and never modified).

Two modes, one script, exactly as ``u13_matched_calibration.py``:

* Orchestrator (default, no ``--worker-shard``): pure-Python/argparse/stdlib
  plus numpy only -- never imports JAX. Computes the full (family, replicate)
  task list, shards it round-robin over ``--workers`` subprocesses, launches
  each worker as a subprocess of ``sys.executable`` running this same file
  with ``--worker-shard K`` and ``CUDA_VISIBLE_DEVICES`` pinned to that
  worker's GPU slice. Waits for all workers, exits nonzero if any failed.
* Worker (``--worker-shard K``): imports JAX (and ``u11_exact_gpn_ucb_initial_design``,
  ``u15_protocol_backend``) only after ``CUDA_VISIBLE_DEVICES`` is already
  fixed. Builds one ``SharedProtocolGpnBackend`` per family (compiled once),
  then loops its shard of replicates, running one joint-space BO trajectory
  per replicate with the precommitted fixed initial design (4 observations:
  ``u11.initial_indices(x, 1)``'s single grid position, applied to each of
  the four protocols), and writes the precommitted per-replicate record.

Family registry (precommitted, ``U15_PROTOCOL_BANDITS_PLAN.md`` / task shared
context): three teacher families sharing the seed formula ``teacher_seed =
41,000,000 + 100,000*family_index + 10*r`` (noise +1, inference +2, same
formula and same ``SEED_BASE``/``FAMILY_INDEX_SEED_SPACING`` constants as
``u13_matched_calibration.py``, redefined locally here rather than imported
so this module stays a self-contained new file per the task's hard rules):

  - **PB-A** (family_index 101): the shared-library teacher -- per replicate
    ONE draw of (f_A, f_D, f_B, f_C, f_R) composed into all four protocols
    (see ``draw_pba_teacher`` for the exact RNG order). Its matched learner
    backend wired into this driver is ``SharedProtocolGpnBackend``, whose
    induced joint prior over the 256 points equals PB-A's teacher law
    INCLUDING cross-protocol covariances -- the U13-style tower argument for
    exact calibration applies to this pair unchanged. Worked seed example:
    r=0 -> teacher_seed 51,100,000.
  - **PB-IND** (family_index 102): the no-sharing control -- each protocol
    draws its own independent depth-3 stack, all four sharing one
    ``np.random.default_rng(teacher_seed)`` stream in protocol order
    P1..P4, layer1/layer2/terminal within each protocol (see
    ``draw_pbind_teacher``). Its matched learner backend wired into this
    driver is ``IndependentProtocolGpnBackend`` (``n_protocols=4``
    independent depth-3 GPN stacks, no sharing -- the "indep_gpn" ablation
    arm's own inference model), whose induced joint prior over the 256
    points matches PB-IND's teacher law exactly (block-diagonal across
    protocols, by construction -- no cross-protocol covariance, unlike
    PB-A). Worked seed example: r=0 -> teacher_seed 51,200,000.
  - **PB-B** (family_index 103): four independent single-layer RBF draws
    (amp 0.70, ls 0.50), one per protocol, same shared rng stream (see
    ``draw_pbb_teacher``). Worked seed example: r=0 -> teacher_seed
    51,300,000.

Per the task shared context ("PB-IND and PB-B are teachers only for M8, but
implement their teacher generators now per the precommitted RNG order"):
``draw_pbind_teacher``/``draw_pbb_teacher`` are implemented and exercised by
this module's own CPU-only seed/shape self-checks. ``FAMILY_REGISTRY`` now
wires PB-IND's (and M9's PB-IND8's) matched no-sharing learner
(``IndependentProtocolGpnBackend``) into this driver's own calibration
trajectory -- the pairing precommitted for the "indep_gpn" comparison arm --
so only ``PB-B`` still marks its ``"backend"`` entry ``None``: requesting
``--families PB-B`` on THIS calibration driver remains a clear
``parser.error`` pointing at ``experiments/u15_compare.py`` (M8), since no
GPN-shaped matched learner for its single-layer teacher law is wired into a
calibration trajectory here. PB-A, PB-IND, PB-A8, and PB-IND8 all run
end-to-end in this driver now.

Precommitted calibration npz schema (exact; ``U15_PROTOCOL_BANDITS_PLAN.md``
/ task shared context), one ``rep_NNNN.npz`` per replicate under
``<run_dir>/<family>/``::

    "x" f8[256]                  grid values, tiled per protocol (np.tile(x, 4))
    "protocol_index" i8[256]     flat_index // 64, i.e. np.repeat(range(4), 64)
    "truth" f8[256]              noiseless teacher value, protocol order P1..P4
    "noisy_truth" f8[256]        truth + noise
    "rounds" i8[R]                observation counts n = 4..total_observations
    "mean" f8[R,256]             posterior mean per round
    "sd" f8[R,256]               posterior sd per round
    "quantiles" f8[R,10,256]     the 10 EXTENDED_QUANTILE_LEVELS, in order
    "pit" f8[R,256]              mixture CDF at the noiseless truth
    "rmse" f8[R]
    "integrated_variance" f8[R]
    "simple_regret" f8[R]        true_max - truth[recommendation]
    "ess" f8[R]
    "resampling_count" i8[R]
    "pcn_acceptance" f8[R]       nan allowed (rounds with no rejuvenation);
                                 in --pcn-mode segment/segment-blocked, the
                                 LAST segment's population-mean acceptance
    "pcn_beta" f8[R]             M7b ADDITIVE key: beta used by the last
                                 rejuvenation (mean over blocks in
                                 --pcn-mode=adaptive-blocked/segment-blocked;
                                 in segment/segment-blocked, the beta used
                                 by the LAST segment); nan alongside
                                 pcn_acceptance's own nan rounds
    "pcn_beta_blocks" f8[R,4]    M7b ADDITIVE key, present ONLY when
                                 --pcn-mode is adaptive-blocked or
                                 segment-blocked: the 4 per-block (type
                                 A,D,B,C) betas, unreduced (last segment's,
                                 in segment-blocked)
    "pcn_acceptance_first_segment" f8[R]
                                 M7c ADDITIVE key, present ONLY when
                                 --pcn-mode is segment or segment-blocked:
                                 the FIRST segment's population-mean
                                 acceptance (mean over blocks in
                                 segment-blocked) -- diagnoses how far off
                                 the round's warm-started beta was
    "rejuvenated" i1[R]          M7c ADDITIVE key, ALWAYS present: whether
                                 this round's assimilation actually ran a
                                 rejuvenation (ESS-triggered, or forced by
                                 --rejuvenate-every-round)
    "max_cdf_error" f8[R]
    "observed_flat" i8[40]       N_MAX_U15-padded (zero-padded beyond the
                                  actual observation count; the SAME array
                                  ``padded_observations_u15`` builds for the
                                  final round, so this is populated for free)
    "initial_flat" i8[4]         the 4 fixed initial flat indices
    "recommendation_flat" i8[R]  argmax posterior mean, per round
    "true_maximizer_flat" i8     scalar, argmax(truth)
    "config_json" str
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
RUN_ROOT = EXPERIMENT_ROOT / "results" / "u15_protocol_bandits"

# ---------------------------------------------------------------------------
# Precommitted U15 constants (U15_PROTOCOL_BANDITS_PLAN.md / task shared
# context). Redefined locally (not imported) so this module never imports
# u11/u15_protocol_backend at orchestrator scope (both pull in JAX at module
# import time); the worker asserts these agree with u15_protocol_backend's
# own copies before using either.
# ---------------------------------------------------------------------------
N_MAX_U15 = 40
GRID_SIZE_PER_PROTOCOL = 64
# M8 default library (4 protocols); kept as the module-level default for
# backward compatibility (existing callers/assertions). M9's 8-protocol
# library (PB-A8/PB-IND8) carries its OWN n_protocols/n_l2_types per
# FAMILY_REGISTRY entry -- see family_n_protocols/family_n_candidates/
# family_n0 below, which every per-family code path now goes through
# instead of these bare constants.
N_PROTOCOLS = 4
N_CANDIDATES = N_PROTOCOLS * GRID_SIZE_PER_PROTOCOL  # 256
N_INITIAL = N_PROTOCOLS  # fixed: one point per protocol, never swept
# M7c: redefined locally (not imported), same rationale as N_MAX_U15 above --
# u15_protocol_backend.PCN_SEGMENT_LENGTH is the source of truth; the worker
# asserts they agree (see run_worker) before using either.
PCN_SEGMENT_LENGTH = 8

# Same seed formula and constants as u13_matched_calibration.py (task shared
# context: "teacher_seed = 41000000 + 100000*family_index + 10*r"); redefined
# here rather than imported to keep this a self-contained new file.
SEED_BASE = 41_000_000
FAMILY_INDEX_SEED_SPACING = 100_000
DEFAULT_AVAILABLE_GPUS = 8

# M13a posterior-screen additive: the known, fixed calibration input for
# LIB-B's (PB-BAT's) two ramp protocols S_B=R.B.w, S_C=R.C.w -- part of the
# model for both teacher and learner (never inferred). Redefined locally
# (bit-identical construction: same np.linspace call) rather than imported
# from u15_protocol_backend, keeping this module import-JAX-free at
# orchestrator scope; the worker asserts the two copies agree before using
# either (see run_worker's other such cross-module drift assertions).
RAMP_W_LIB_B = np.linspace(-2.0, 2.0, GRID_SIZE_PER_PROTOCOL)

# Per-particle cost here is heavier than U13/U14's backends (an un-chunked
# (P,256,40) cross-covariance and (P,40,40) covariance live in the
# Rao-Blackwellised terminal tail -- see u15_protocol_backend.py's
# build_terminal_rb_functions), so U13's own ceiling (150,000) is carried
# over as a starting safety valve, NOT re-verified for this backend's
# heavier footprint. The M7 particle-count gate is the actual empirical
# check; --allow-large-local-particles overrides this at the caller's risk.
MAX_SAFE_LOCAL_PARTICLES = 150_000

# family -> {family_index, backend, n_protocols, n_l2_types}. "backend" is
# "shared" for the families whose matched learner is
# u15_protocol_backend.SharedProtocolGpnBackend (PB-A, PB-A8), and
# "independent" for the families whose matched learner is
# u15_protocol_backend.IndependentProtocolGpnBackend, the no-sharing
# ablation learner (PB-IND, PB-IND8) -- both values run an end-to-end
# calibration trajectory in this driver (run_worker branches the backend
# construction on this field; run_replicate itself needs no branching
# beyond that, since both backend classes expose the identical duck-typed
# interface -- see u15_protocol_backend.py's module docstring). Only PB-B
# has no matched GPN-shaped learner (single-layer-RBF teacher; M8's
# u15_compare.py owns its "indep_single" comparison arm) and keeps
# "backend": None, rejected with a clear error in parse_args if requested
# via --families. "n_protocols" is the family's joint-space protocol count
# (4 for the M8 library, 8 for M9's) -- the initial design size n0 EQUALS
# n_protocols (one point per protocol, U15_PROTOCOL_BANDITS_PLAN.md's
# precommitted design for both M8 and M9), and n_candidates = n_protocols *
# GRID_SIZE_PER_PROTOCOL. "n_l2_types" (only meaningful for "shared"-backend
# families) is the u15_protocol_backend.SharedProtocolGpnBackend
# constructor's own n_l2_types keyword (2 for the M8 default, 4 for M9's
# 8-protocol library); "independent"-backend families instead pass their
# own "n_protocols" value straight through to
# IndependentProtocolGpnBackend's own n_protocols keyword (no n_l2_types
# concept applies there).
FAMILY_REGISTRY: dict[str, dict[str, Any]] = {
    "PB-A": {"family_index": 101, "backend": "shared", "n_protocols": 4, "n_l2_types": 2},
    "PB-IND": {"family_index": 102, "backend": "independent", "n_protocols": 4},
    "PB-B": {"family_index": 103, "backend": None, "n_protocols": 4},
    # M9 additive (U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-21 section):
    # 8-protocol library, L2 types B,C,G,H (n_l2_types=4).
    "PB-A8": {"family_index": 104, "backend": "shared", "n_protocols": 8, "n_l2_types": 4},
    "PB-IND8": {"family_index": 105, "backend": "independent", "n_protocols": 8},
    # M10 additive (U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-22 "wide
    # layer-1 sharing" section): 16-protocol library, L1 types A,B, L2
    # types C1..C8 (n_l2_types=8), L1-MAJOR protocol order (see
    # u15_protocol_backend.pushforward_shared_h_general's
    # protocol_order="l1_major"). PARTIAL initial design: only the
    # EVEN-indexed 8 protocols (0,2,4,...,14) get an initial observation --
    # "initial_protocols" below overrides the family_n0 default (= all
    # protocols) used by every earlier family.
    "PB-W16": {
        "family_index": 106,
        "backend": "shared",
        "n_protocols": 16,
        "n_l2_types": 8,
        "protocol_order": "l1_major",
        "initial_protocols": list(range(0, 16, 2)),
    },
    "PB-WIND16": {
        "family_index": 107,
        "backend": "independent",
        "n_protocols": 16,
        "initial_protocols": list(range(0, 16, 2)),
    },
    # M11 additive (U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-22 "widening
    # LAYER-2 sharing" section): 8-protocol libraries at fixed joint space
    # (8x64=512) contrasting layer-2 sharing width at fixed protocol count.
    # "n_l1_types" (new registry key; absent/None for every pre-M11
    # "shared"-backend family, which implicitly means n_l1_types=2 --
    # u15_protocol_backend.SharedProtocolGpnBackend's own default) selects
    # the SharedProtocolGpnBackend constructor's n_l1_types keyword.
    # PARTIAL initial design of 4 (even-indexed protocols 0,2,4,6), the M10
    # regime scaled to 8 protocols.
    "PB-L2W": {
        "family_index": 108,
        "backend": "shared",
        "n_protocols": 8,
        "n_l1_types": 4,
        "n_l2_types": 2,
        "protocol_order": "l1_major",
        "initial_protocols": [0, 2, 4, 6],
    },
    "PB-L2N": {
        "family_index": 109,
        "backend": "shared",
        "n_protocols": 8,
        "n_l1_types": 2,
        "n_l2_types": 4,
        "protocol_order": "l1_major",
        "initial_protocols": [0, 2, 4, 6],
    },
    "PB-L2W-IND": {
        "family_index": 110,
        "backend": "independent",
        "n_protocols": 8,
        "initial_protocols": [0, 2, 4, 6],
    },
    "PB-L2N-IND": {
        "family_index": 111,
        "backend": "independent",
        "n_protocols": 8,
        "initial_protocols": [0, 2, 4, 6],
    },
    # M12 additive (U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-22 "M12:
    # cross-depth warm-up" section): mixed-depth library -- SIMPLE protocols
    # 0-3 (depth 2, R.A_i) and TARGET protocols 4-7 (depth 4, R.C.B.A_i),
    # ONE shared B type and ONE shared C type ("n_l2_types": 1, "n_l3_types":
    # 1 select u15_protocol_backend.SharedProtocolGpnBackend's mixed_depth
    # construction path). The initial design is a DRIVER FLAG
    # (--initial-condition warm|direct), not baked into the registry as a
    # fixed protocol set -- "initial_condition_protocols" carries BOTH
    # conditions' protocol sets, and "initial_points_per_protocol"=2
    # (TWO grid positions per protocol, unlike every earlier family's one)
    # is read by family_n0/the run_worker initial_flat builder below.
    "PB-D24": {
        "family_index": 112,
        "backend": "shared",
        "n_protocols": 8,
        "n_l1_types": 4,
        "n_l2_types": 1,
        "n_l3_types": 1,
        "initial_points_per_protocol": 2,
        "initial_condition_protocols": {"warm": [0, 1, 2, 3], "direct": [4, 5, 6, 7]},
    },
    # M13a additive (u15_m13a_posterior_screen workflow / this file's
    # "M13a" constants block in u15_protocol_backend.py): two new libraries
    # for the conditioning-only posterior screen -- NOT run through this
    # driver's own adaptive-acquisition trajectory (that machinery assumes
    # an --initial-condition-style fixed design plus UCB rounds); their
    # matched learner is built directly by experiments/u15_posterior_screen.py.
    # Registry entries are still provided here (as instructed) so the
    # family_index/seed-formula/teacher-generator machinery is
    # centralised and shared with every other family.
    #
    # PB-SIB ("siblings"): 6 UNIFORM depth-4 protocols -- targets T_1..T_4
    # (i.e. n_l1_types=6, n_l3_types=2 selects
    # u15_protocol_backend.SharedProtocolGpnBackend's LIB-S construction)
    # PLUS 2 siblings U_1, U_2 sharing the entire downstream (B, C, R)
    # chain and differing only in their layer-1 type -- see
    # draw_pbsib_teacher. Candidate order: targets first, then siblings.
    "PB-SIB": {
        "family_index": 115,
        "backend": "shared",
        "n_protocols": 6,
        "n_l1_types": 6,
        "n_l2_types": 1,
        "n_l3_types": 2,
    },
    # PB-BAT ("coverage battery"): PB-D24's own 8-protocol mixed-depth
    # library (4 simple depth-2, 4 target depth-4) PLUS 2 ramp protocols
    # S_B=R.B.w, S_C=R.C.w evaluating the shared B/C types at the known
    # RAMP_W_LIB_B (n_l3_types=3 selects SharedProtocolGpnBackend's LIB-B
    # construction) -- see draw_pbbat_teacher. Candidate order: targets
    # first, then simple, then S_B, then S_C (protocols 8, 9) -- the
    # OPPOSITE of PB-D24's own simple-first convention, per the workflow's
    # explicit precommitment.
    "PB-BAT": {
        "family_index": 114,
        "backend": "shared",
        "n_protocols": 10,
        "n_l1_types": 4,
        "n_l2_types": 1,
        "n_l3_types": 3,
    },
}


def family_n_protocols(entry: dict[str, Any]) -> int:
    return int(entry["n_protocols"])


def family_n_candidates(entry: dict[str, Any]) -> int:
    return family_n_protocols(entry) * GRID_SIZE_PER_PROTOCOL


def family_initial_protocols(entry: dict[str, Any], condition: str | None = None) -> list[int]:
    """Protocol indices that receive an initial observation.
    Defaults to ALL protocols (the M8/M9 precommitment: one point per
    protocol) unless the registry entry overrides it via
    ``"initial_protocols"`` (M10's PARTIAL initial design: only the
    even-indexed 8 of 16 protocols -- U15_PROTOCOL_BANDITS_PLAN.md's M10
    section). Returning a list (not a range) keeps the JSON-serialised
    task metadata simple and keeps callers agnostic to how the subset was
    chosen.

    M12 additive: a family may instead carry ``"initial_condition_protocols"``
    -- a ``{"warm": [...], "direct": [...]}`` mapping (PB-D24) -- in which
    case ``condition`` (the driver's ``--initial-condition`` flag) selects
    which of the two protocol SETS is used; both sets get the SAME grid
    positions (``family_initial_points_per_protocol`` per protocol) applied
    identically, which is what makes warm vs. direct a PAIRED comparison
    (same teacher/noise/inference seeds at a given replicate index -- only
    the initial OBSERVATION SET differs).
    """
    if "initial_condition_protocols" in entry:
        if condition is None:
            raise ValueError(
                "this family requires --initial-condition (its "
                "'initial_condition_protocols' registry entry has no single "
                "default protocol set)"
            )
        return list(entry["initial_condition_protocols"][condition])
    if "initial_protocols" in entry:
        return list(entry["initial_protocols"])
    return list(range(family_n_protocols(entry)))


def family_initial_points_per_protocol(entry: dict[str, Any]) -> int:
    """Grid positions per initial-design protocol (M12 additive; default 1,
    the M8-M11 precommitment, unless the registry overrides it via
    ``"initial_points_per_protocol"`` -- PB-D24 uses 2, per
    ``U15_PROTOCOL_BANDITS_PLAN.md``'s M12 section: ``base.initial_indices(x,
    2)`` gives two grid points per protocol, applied identically to every
    protocol in ``family_initial_protocols(entry, condition)``)."""
    return int(entry.get("initial_points_per_protocol", 1))


def family_n0(entry: dict[str, Any], condition: str | None = None) -> int:
    """Initial design size: ``family_initial_points_per_protocol(entry)``
    points on each protocol in ``family_initial_protocols(entry, condition)``
    -- exactly ``family_n_protocols`` (full initial design, one point per
    protocol) for every family through M9, 8 (partial, even-indexed
    protocols only) for M10's PB-W16/PB-WIND16, and 8 (4 protocols x 2
    points) for M12's PB-D24 in either condition."""
    return len(family_initial_protocols(entry, condition)) * family_initial_points_per_protocol(
        entry
    )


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


_validate_family_registry(FAMILY_REGISTRY)


def resolve_visible_gpu_ids() -> list[int]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw:
        return [int(token) for token in raw.split(",") if token.strip() != ""]
    return list(range(DEFAULT_AVAILABLE_GPUS))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="+", default=["PB-A"])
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
            "colliding with any earlier replicate range for the same "
            "family (default 0)."
        ),
    )
    parser.add_argument("--particles", type=int, default=65536)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--gpus-per-worker", type=int, default=1)
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument(
        "--total-observations",
        type=int,
        default=40,
        help=(
            "Total observation budget (precommitted default 40). The "
            "initial design is FIXED at 4 (one point per protocol, not "
            "configurable -- U15_PROTOCOL_BANDITS_PLAN.md's bandit setting, "
            "unlike U13/U14's swept --initial-design)."
        ),
    )
    parser.add_argument("--grid-source-json", type=Path, default=DEFAULT_GRID_SOURCE)
    parser.add_argument("--ess-fraction", type=float, default=0.65)
    parser.add_argument("--pcn-steps", type=int, default=48)
    parser.add_argument("--pcn-beta", type=float, default=0.30)
    parser.add_argument(
        "--pcn-mode",
        type=str,
        choices=["fixed", "adaptive", "adaptive-blocked", "segment", "segment-blocked"],
        default="adaptive",
        help=(
            "pCN rejuvenation kernel (M7b/M7c remedies for the M7 gate "
            "failure -- see u15_protocol_backend.py's module docstring / "
            "PcnBetaState). 'fixed' reproduces the ORIGINAL M7 schedule "
            "exactly: beta = --pcn-beta * min(1, sqrt(4/n)), recomputed "
            "every round regardless of observed acceptance -- kept "
            "reachable for byte-for-byte reproducibility of the M7 runs. "
            "'adaptive' (default) instead maintains one running beta per "
            "replicate, seeded at 0.30 and updated after every "
            "rejuvenation via beta <- clip(beta*exp(0.5*(acc-0.23)), 0.01, "
            "0.5) using ONLY that rejuvenation's own observed mean "
            "acceptance (beta is frozen for the 48 pCN steps of any one "
            "rejuvenation, so per-round pCN invariance is untouched). "
            "'adaptive-blocked' additionally splits each pCN sweep into 4 "
            "sequential per-type block updates (SharedProtocolGpnBackend: "
            "A, D, B, C), each with its own adapted beta_k. 'segment' / "
            "'segment-blocked' (M7c) instead adapt WITHIN a round: "
            "pcn_steps is split into segments of 8 steps, beta frozen "
            "inside a segment and updated between segments from that "
            "segment's population-mean acceptance (floor lowered to "
            "0.002); 'segment-blocked' additionally uses the same 4-block "
            "structure as 'adaptive-blocked'."
        ),
    )
    parser.add_argument(
        "--rejuvenate-every-round",
        action="store_true",
        help=(
            "M7c ADDITIVE flag (default off): run a resampling-free pCN "
            "move step every round, even when the ESS trigger does not "
            "fire (rounds where the ESS trigger DOES fire are unaffected: "
            "resample-then-rejuvenate as always). See "
            "u15_protocol_backend.assimilate_u15's docstring for why this "
            "is a valid SMC move step without resampling first."
        ),
    )
    parser.add_argument("--noise-std", type=float, default=0.10)
    parser.add_argument("--kernel-jitter", type=float, default=1e-8)
    parser.add_argument(
        "--allow-large-local-particles",
        action="store_true",
        help=(
            "Bypass the safety check on --particles // --gpus-per-worker "
            f"(ceiling {MAX_SAFE_LOCAL_PARTICLES:,}, carried over from U13 -- "
            "see MAX_SAFE_LOCAL_PARTICLES's comment for why this backend's "
            "true safe ceiling has not been independently re-verified)."
        ),
    )
    parser.add_argument(
        "--initial-condition",
        type=str,
        choices=["warm", "direct"],
        default=None,
        help=(
            "M12 ADDITIVE flag (U15_PROTOCOL_BANDITS_PLAN.md's 'M12: "
            "cross-depth warm-up' section): required by any selected family "
            "whose registry entry carries 'initial_condition_protocols' "
            "(PB-D24) -- 'warm' puts the initial design on the SIMPLE "
            "protocols (0-3), 'direct' on the TARGET protocols (4-7), "
            "always 2 grid points per protocol (8 initial observations "
            "either way). Ignored (must be omitted) by every family without "
            "such an entry."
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
    no_backend = [
        f for f in args.families if FAMILY_REGISTRY[f]["backend"] is None
    ]
    if no_backend:
        parser.error(
            f"--families: {no_backend} have no matched-learner calibration "
            "backend in this driver (teacher generators only, precommitted "
            "for M8/M9's experiments/u15_compare.py comparison arms). Only "
            "'PB-A'/'PB-A8' (shared) and 'PB-IND'/'PB-IND8' (independent) "
            "run a calibration trajectory here."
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
            f"device, above the safety ceiling of {MAX_SAFE_LOCAL_PARTICLES:,}. "
            "Increase --gpus-per-worker to match --particles, reduce "
            "--particles, or pass --allow-large-local-particles to override "
            "at your own risk."
        )
    # M12 additive: any family requiring --initial-condition (its registry
    # entry carries "initial_condition_protocols") must receive one; every
    # other family must NOT (there is nothing for the flag to select).
    needs_condition = [
        f for f in args.families if "initial_condition_protocols" in FAMILY_REGISTRY[f]
    ]
    if needs_condition and args.initial_condition is None:
        parser.error(
            f"--families {needs_condition} require --initial-condition "
            "{warm,direct} (U15_PROTOCOL_BANDITS_PLAN.md's M12 section)"
        )
    no_condition = [
        f for f in args.families if "initial_condition_protocols" not in FAMILY_REGISTRY[f]
    ]
    if no_condition and args.initial_condition is not None:
        parser.error(
            f"--initial-condition was given but --families {no_condition} have no "
            "'initial_condition_protocols' registry entry to select from"
        )
    # M9 additive: n0 (== the initial design size, one point per protocol)
    # is now PER-FAMILY (4 for the M8 library, 8 for M9's) rather than the
    # fixed module constant N_INITIAL -- validate against the LARGEST n0
    # among the selected families (a single --total-observations value
    # applies to every family in one invocation).
    min_total_observations = max(
        family_n0(FAMILY_REGISTRY[f], args.initial_condition) for f in args.families
    )
    if not (min_total_observations <= args.total_observations <= N_MAX_U15):
        parser.error(
            f"--total-observations must be in [{min_total_observations},{N_MAX_U15}] "
            f"(fixed initial design size {min_total_observations} for "
            f"--families={args.families})"
        )
    if not (0.0 < args.ess_fraction < 1.0):
        parser.error("--ess-fraction must be in (0,1)")
    if not (0.0 < args.pcn_beta < 1.0):
        parser.error("--pcn-beta must be in (0,1)")
    if (
        args.pcn_mode in ("segment", "segment-blocked")
        and args.pcn_steps % PCN_SEGMENT_LENGTH != 0
    ):
        parser.error(
            f"--pcn-steps={args.pcn_steps} must be a multiple of "
            f"{PCN_SEGMENT_LENGTH} when --pcn-mode={args.pcn_mode!r}"
        )
    if args.noise_std <= 0.0:
        parser.error("--noise-std must be positive")
    if args.kernel_jitter <= 0.0:
        parser.error("--kernel-jitter must be positive")
    if not args.grid_source_json.exists():
        parser.error(f"--grid-source-json not found: {args.grid_source_json}")
    if args.worker_shard is not None and not (0 <= args.worker_shard < args.workers):
        parser.error(f"--worker-shard must be in [0,{args.workers})")
    if args.worker_shard is None:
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
        "--total-observations", str(args.total_observations),
        "--grid-source-json", str(args.grid_source_json),
        "--ess-fraction", str(args.ess_fraction),
        "--pcn-steps", str(args.pcn_steps),
        "--pcn-beta", str(args.pcn_beta),
        "--pcn-mode", args.pcn_mode,
        "--noise-std", str(args.noise_std),
        "--kernel-jitter", str(args.kernel_jitter),
        "--worker-shard", str(shard),
    ]
    if args.allow_large_local_particles:
        argv.append("--allow-large-local-particles")
    if args.rejuvenate_every_round:
        argv.append("--rejuvenate-every-round")
    if args.initial_condition is not None:
        argv += ["--initial-condition", args.initial_condition]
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
            "total_observations": args.total_observations,
            "grid_source_json": str(args.grid_source_json.resolve()),
            "ess_fraction": args.ess_fraction,
            "pcn_steps": args.pcn_steps,
            "pcn_beta": args.pcn_beta,
            "pcn_mode": args.pcn_mode,
            "rejuvenate_every_round": args.rejuvenate_every_round,
            "noise_std": args.noise_std,
            "kernel_jitter": args.kernel_jitter,
            "allow_large_local_particles": args.allow_large_local_particles,
            "initial_condition": args.initial_condition,
        },
        # M9 additive: n0/n_candidates/n_protocols are now PER-FAMILY (see
        # family_n0/family_n_candidates/family_n_protocols) since a run may
        # mix the M8 4-protocol library with M9's 8-protocol one; reported
        # per selected family rather than as a single (possibly misleading)
        # global value.
        "per_family": {
            family: {
                "n_initial": family_n0(FAMILY_REGISTRY[family], args.initial_condition),
                "n_candidates": family_n_candidates(FAMILY_REGISTRY[family]),
                "n_protocols": family_n_protocols(FAMILY_REGISTRY[family]),
            }
            for family in args.families
        },
        "grid_size_per_protocol": GRID_SIZE_PER_PROTOCOL,
        "family_registry": FAMILY_REGISTRY,
        "seed_protocol": (
            "teacher_seed = 41000000 + 100000*family_index + 10*replicate; "
            "noise_seed = teacher_seed + 1; inference_seed = teacher_seed + 2 "
            "(U15_PROTOCOL_BANDITS_PLAN.md; same formula/constants as "
            "u13_matched_calibration.py). Worked examples at r=0: "
            "PB-A -> 51100000, PB-IND -> 51200000, PB-B -> 51300000, "
            "PB-A8 -> 51400000, PB-IND8 -> 51500000."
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
# Teacher draws (driver-local, exact precommitted RNG order; task shared
# context / U15_PROTOCOL_BANDITS_PLAN.md "Teacher generation, EXACT RNG
# order"). Each takes ``base_module`` (deferred-imported u11) explicitly,
# following u13_matched_calibration.py's draw_matched_teacher/draw_rff_teacher
# pattern, so this module never imports u11 at its own top level.
# ---------------------------------------------------------------------------


def draw_pba_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    library_spec: Any,
    jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """PB-A (family_index 101): the shared-library teacher.

    ONE ``rng = np.random.default_rng(teacher_seed)`` stream draws, in
    order: f_A (64), f_D (64), f_B (128, jointly at [A-outputs, D-outputs],
    A block first), f_C (128, same joint inputs), f_R (256, jointly at the
    four protocols' penultimate outputs, protocol order P1,P2,P3,P4).
    Returns ``(truth[256], noise[256], joint_penultimate[256], jitters_used)``
    with ``truth``/``noise`` in flat protocol-major order (flat index =
    protocol*64 + x_index): P1=B(A(x)), P2=C(A(x)), P3=B(D(x)), P4=C(D(x)),
    matching ``u15_protocol_backend.pushforward_shared_h``'s output order
    exactly (the load-bearing agreement this family's calibration gate
    tests).
    """
    G = int(warped_x.shape[0])
    rng = np.random.default_rng(teacher_seed)

    layer1_cov = base_module.rbf_covariance(
        warped_x, library_spec.amplitude, library_spec.layer1_lengthscale
    )
    layer1_chol, layer1_jitter = base_module.stable_cholesky(layer1_cov, jitter)
    f_a = layer1_chol @ rng.normal(size=G)
    f_d = layer1_chol @ rng.normal(size=G)

    induced_ad = np.concatenate([f_a, f_d])  # A block first, then D block
    layer2_cov = base_module.rbf_covariance(
        induced_ad, library_spec.amplitude, library_spec.layer2_lengthscale
    )
    # B and C share the identical (amp, ls) hypers under the precommitted
    # spec, hence the identical covariance matrix -- computed (and
    # factorised) twice, matching u15_protocol_backend.pushforward_shared_h's
    # own design choice to keep the two Cholesky computations separate
    # (documented there as a hook for a future divergent-hyper sweep).
    layer2_chol_b, layer2_jitter_b = base_module.stable_cholesky(layer2_cov, jitter)
    layer2_chol_c, layer2_jitter_c = base_module.stable_cholesky(layer2_cov, jitter)
    f_b = layer2_chol_b @ rng.normal(size=2 * G)
    f_c = layer2_chol_c @ rng.normal(size=2 * G)

    # Protocol order P1,P2,P3,P4 = B(A),C(A),B(D),C(D).
    joint_penultimate = np.concatenate([f_b[:G], f_c[:G], f_b[G:], f_c[G:]])
    terminal_cov = base_module.rbf_covariance(
        joint_penultimate, library_spec.amplitude, library_spec.terminal_lengthscale
    )
    terminal_chol, terminal_jitter = base_module.stable_cholesky(terminal_cov, jitter)
    truth = terminal_chol @ rng.normal(size=N_CANDIDATES)

    noise = np.random.default_rng(noise_seed).normal(
        scale=noise_std, size=(N_PROTOCOLS, G)
    ).reshape(-1)
    jitters_used = {
        "layer1": float(layer1_jitter),
        "layer2_b": float(layer2_jitter_b),
        "layer2_c": float(layer2_jitter_c),
        "terminal": float(terminal_jitter),
    }
    return truth, noise, joint_penultimate, jitters_used


def draw_pbind_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    library_spec: Any,
    jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, float]]]:
    """PB-IND (family_index 102): no-sharing control.

    ONE shared ``rng`` stream draws four independent depth-3 stacks in
    protocol order P1..P4, within-protocol order layer1, layer2, terminal
    (each layer its own fresh independent type draw -- no type is reused
    across protocols, unlike PB-A). Returns
    ``(truth[256], noise[256], joint_penultimate[256], jitters_used_per_protocol)``.
    """
    G = int(warped_x.shape[0])
    rng = np.random.default_rng(teacher_seed)
    truths: list[np.ndarray] = []
    penultimates: list[np.ndarray] = []
    jitters_used: list[dict[str, float]] = []
    for _ in range(N_PROTOCOLS):
        layer1_cov = base_module.rbf_covariance(
            warped_x, library_spec.amplitude, library_spec.layer1_lengthscale
        )
        layer1_chol, layer1_jitter = base_module.stable_cholesky(layer1_cov, jitter)
        h1 = layer1_chol @ rng.normal(size=G)

        layer2_cov = base_module.rbf_covariance(
            h1, library_spec.amplitude, library_spec.layer2_lengthscale
        )
        layer2_chol, layer2_jitter = base_module.stable_cholesky(layer2_cov, jitter)
        h2 = layer2_chol @ rng.normal(size=G)
        penultimates.append(h2)

        terminal_cov = base_module.rbf_covariance(
            h2, library_spec.amplitude, library_spec.terminal_lengthscale
        )
        terminal_chol, terminal_jitter = base_module.stable_cholesky(terminal_cov, jitter)
        truth_p = terminal_chol @ rng.normal(size=G)
        truths.append(truth_p)
        jitters_used.append(
            {
                "layer1": float(layer1_jitter),
                "layer2": float(layer2_jitter),
                "terminal": float(terminal_jitter),
            }
        )
    truth = np.concatenate(truths)
    joint_penultimate = np.concatenate(penultimates)
    noise = np.random.default_rng(noise_seed).normal(
        scale=noise_std, size=(N_PROTOCOLS, G)
    ).reshape(-1)
    return truth, noise, joint_penultimate, jitters_used


def draw_pbb_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    library_spec: Any,
    jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """PB-B (family_index 103): four independent single-layer draws.

    ONE shared ``rng`` stream, protocol order P1..P4:
    ``truth_p = chol(RBF(warped_x, amp=0.70, ls=0.50)) @ rng.normal(64)``.
    The covariance matrix is identical across protocols (same grid, same
    fixed hypers), so it is built and factorised once. Uses
    ``library_spec.layer2_lengthscale`` for "ls 0.50" -- numerically
    identical to ``terminal_lengthscale`` under the precommitted spec;
    either would give the same value.
    """
    G = int(warped_x.shape[0])
    rng = np.random.default_rng(teacher_seed)
    cov = base_module.rbf_covariance(
        warped_x, library_spec.amplitude, library_spec.layer2_lengthscale
    )
    chol, jitter_used = base_module.stable_cholesky(cov, jitter)
    truths = [chol @ rng.normal(size=G) for _ in range(N_PROTOCOLS)]
    truth = np.concatenate(truths)
    noise = np.random.default_rng(noise_seed).normal(
        scale=noise_std, size=(N_PROTOCOLS, G)
    ).reshape(-1)
    return truth, noise, float(jitter_used)


# ---------------------------------------------------------------------------
# M9 additive teacher draws (U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-21
# section, task shared context "Teacher RNG order"): the 8-protocol library,
# L1 types A, D; L2 types B, C, G, H; terminal R shared by all 8. Protocol
# order is L2-major: P1=R.B.A, P2=R.B.D, P3=R.C.A, P4=R.C.D, P5=R.G.A,
# P6=R.G.D, P7=R.H.A, P8=R.H.D -- matching
# u15_protocol_backend.pushforward_shared_h_general's output order EXACTLY.
# ---------------------------------------------------------------------------

N_PROTOCOLS_M9 = 8
N_L2_TYPES_M9 = 4
N_CANDIDATES_M9 = N_PROTOCOLS_M9 * GRID_SIZE_PER_PROTOCOL  # 512
_M9_L2_TYPE_NAMES = ("B", "C", "G", "H")


def draw_pba8_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    library_spec: Any,
    jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """PB-A8 (family_index 104): the M9 shared-library teacher.

    ONE ``rng = np.random.default_rng(teacher_seed)`` stream draws, in
    EXACT order: f_A (64), f_D (64), f_B (128, jointly at [A-outputs,
    D-outputs], A block first), f_C (128, same joint inputs), f_G (128,
    same joint inputs), f_H (128, same joint inputs), f_R (512, jointly at
    the eight protocols' penultimate outputs, protocol order
    P1..P8 = L2-major [B.A,B.D,C.A,C.D,G.A,G.D,H.A,H.D]). Returns
    ``(truth[512], noise[512], joint_penultimate[512], jitters_used)`` in
    flat protocol-major order (flat index = protocol*64 + x_index), matching
    ``u15_protocol_backend.pushforward_shared_h_general``'s output order
    exactly (the load-bearing agreement this family's calibration gate
    tests).
    """
    G = int(warped_x.shape[0])
    rng = np.random.default_rng(teacher_seed)

    layer1_cov = base_module.rbf_covariance(
        warped_x, library_spec.amplitude, library_spec.layer1_lengthscale
    )
    layer1_chol, layer1_jitter = base_module.stable_cholesky(layer1_cov, jitter)
    f_a = layer1_chol @ rng.normal(size=G)
    f_d = layer1_chol @ rng.normal(size=G)

    induced_ad = np.concatenate([f_a, f_d])  # A block first, then D block
    layer2_cov = base_module.rbf_covariance(
        induced_ad, library_spec.amplitude, library_spec.layer2_lengthscale
    )
    # Each L2 type (B, C, G, H) gets its OWN separately-factorised copy of
    # the identical layer2_cov matrix (kept separate, not shared, even
    # though every type has numerically equal hypers under the
    # precommitted spec -- matching draw_pba_teacher's/
    # pushforward_shared_h_general's own precedent, a hook for a future
    # divergent-hyper sweep).
    l2_parts: list[np.ndarray] = []
    layer2_jitters: dict[str, float] = {}
    for name in _M9_L2_TYPE_NAMES:
        chol, jit = base_module.stable_cholesky(layer2_cov, jitter)
        f_l2 = chol @ rng.normal(size=2 * G)
        layer2_jitters[f"layer2_{name.lower()}"] = float(jit)
        l2_parts.append(f_l2[:G])   # that type at A
        l2_parts.append(f_l2[G:])  # that type at D

    # Protocol order P1..P8 = L2-major [B.A,B.D,C.A,C.D,G.A,G.D,H.A,H.D].
    joint_penultimate = np.concatenate(l2_parts)
    terminal_cov = base_module.rbf_covariance(
        joint_penultimate, library_spec.amplitude, library_spec.terminal_lengthscale
    )
    terminal_chol, terminal_jitter = base_module.stable_cholesky(terminal_cov, jitter)
    truth = terminal_chol @ rng.normal(size=N_CANDIDATES_M9)

    noise = np.random.default_rng(noise_seed).normal(
        scale=noise_std, size=(N_PROTOCOLS_M9, G)
    ).reshape(-1)
    jitters_used = {
        "layer1": float(layer1_jitter),
        **layer2_jitters,
        "terminal": float(terminal_jitter),
    }
    return truth, noise, joint_penultimate, jitters_used


def draw_pbind8_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    library_spec: Any,
    jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, float]]]:
    """PB-IND8 (family_index 105): no-sharing control, 8-protocol library.

    ONE shared ``rng`` stream draws eight independent depth-3 stacks in
    protocol order P1..P8 (the SAME single stream, protocol order matching
    PB-A8's own flat-index convention), within-protocol order layer1,
    layer2, terminal (each layer its own fresh independent type draw -- no
    type is reused across protocols, unlike PB-A8). Mirrors
    ``draw_pbind_teacher``'s recipe exactly, generalised from 4 to 8
    protocols. Returns
    ``(truth[512], noise[512], joint_penultimate[512], jitters_used_per_protocol)``.
    """
    G = int(warped_x.shape[0])
    rng = np.random.default_rng(teacher_seed)
    truths: list[np.ndarray] = []
    penultimates: list[np.ndarray] = []
    jitters_used: list[dict[str, float]] = []
    for _ in range(N_PROTOCOLS_M9):
        layer1_cov = base_module.rbf_covariance(
            warped_x, library_spec.amplitude, library_spec.layer1_lengthscale
        )
        layer1_chol, layer1_jitter = base_module.stable_cholesky(layer1_cov, jitter)
        h1 = layer1_chol @ rng.normal(size=G)

        layer2_cov = base_module.rbf_covariance(
            h1, library_spec.amplitude, library_spec.layer2_lengthscale
        )
        layer2_chol, layer2_jitter = base_module.stable_cholesky(layer2_cov, jitter)
        h2 = layer2_chol @ rng.normal(size=G)
        penultimates.append(h2)

        terminal_cov = base_module.rbf_covariance(
            h2, library_spec.amplitude, library_spec.terminal_lengthscale
        )
        terminal_chol, terminal_jitter = base_module.stable_cholesky(terminal_cov, jitter)
        truth_p = terminal_chol @ rng.normal(size=G)
        truths.append(truth_p)
        jitters_used.append(
            {
                "layer1": float(layer1_jitter),
                "layer2": float(layer2_jitter),
                "terminal": float(terminal_jitter),
            }
        )
    truth = np.concatenate(truths)
    joint_penultimate = np.concatenate(penultimates)
    noise = np.random.default_rng(noise_seed).normal(
        scale=noise_std, size=(N_PROTOCOLS_M9, G)
    ).reshape(-1)
    return truth, noise, joint_penultimate, jitters_used


# ---------------------------------------------------------------------------
# M10 additive teacher draws (U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-22 "M10:
# wide layer-1 sharing" section, task shared context "Teacher RNG order"):
# the 16-protocol library, L1 types A, B; L2 types C1..C8; terminal R shared
# by all 16. Protocol order is L1-major (a DIFFERENT convention from M9's
# L2-major order above): p = i*8 + (j-1) for i=0 -> A, i=1 -> B -- i.e.
# P0=C1.A, P1=C2.A, ..., P7=C8.A, P8=C1.B, ..., P15=C8.B, matching
# u15_protocol_backend.pushforward_shared_h_general's protocol_order=
# "l1_major" output order EXACTLY.
# ---------------------------------------------------------------------------

N_PROTOCOLS_M10 = 16
N_L2_TYPES_M10 = 8
N_CANDIDATES_M10 = N_PROTOCOLS_M10 * GRID_SIZE_PER_PROTOCOL  # 1024
_M10_L2_TYPE_NAMES = tuple(f"C{j}" for j in range(1, N_L2_TYPES_M10 + 1))


def draw_pbw16_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    library_spec: Any,
    jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """PB-W16 (family_index 106): the M10 shared-library teacher.

    ONE ``rng = np.random.default_rng(teacher_seed)`` stream draws, in
    EXACT order: f_A (64), f_B (64), then f_C1..f_C8 jointly at the
    concatenated [A-outputs, B-outputs] induced points (128-dim each, A
    block first), then f_R jointly at the 1024 protocol-ordered
    penultimate outputs (protocol order L1-major: (A,C1)..(A,C8),
    (B,C1)..(B,C8)). Per the MANDATORY shared-Cholesky-reuse cost control
    (U15_PROTOCOL_BANDITS_PLAN.md's "Cost control" section, also applied
    inside ``u15_protocol_backend.pushforward_shared_h_general``'s
    chunk_fn): the layer-2 covariance is factorised ONCE and its single
    Cholesky factor is reused for all 8 types' independent draws -- since
    ``stable_cholesky`` is a deterministic function of the (identical)
    covariance matrix, this changes nothing about the RNG STREAM (still
    exactly one ``rng.normal(size=128)`` draw per type, in type order) or
    the resulting numeric values versus factorising 8 separate (but
    numerically identical) copies; it only avoids repeating the O(G^3)
    factorisation work 8 times. Returns ``(truth[1024], noise[1024],
    joint_penultimate[1024], jitters_used)`` in flat protocol-major order
    (flat index = protocol*64 + x_index), matching
    ``u15_protocol_backend.pushforward_shared_h_general``'s
    ``protocol_order="l1_major"`` output order exactly (the load-bearing
    agreement this family's calibration gate tests).
    """
    G = int(warped_x.shape[0])
    rng = np.random.default_rng(teacher_seed)

    layer1_cov = base_module.rbf_covariance(
        warped_x, library_spec.amplitude, library_spec.layer1_lengthscale
    )
    layer1_chol, layer1_jitter = base_module.stable_cholesky(layer1_cov, jitter)
    f_a = layer1_chol @ rng.normal(size=G)
    f_b = layer1_chol @ rng.normal(size=G)

    induced_ab = np.concatenate([f_a, f_b])  # A block first, then B block
    layer2_cov = base_module.rbf_covariance(
        induced_ab, library_spec.amplitude, library_spec.layer2_lengthscale
    )
    # Shared-Cholesky reuse (mandatory): ONE factorisation serves every
    # one of the 8 layer-2 types (see docstring above).
    layer2_chol, layer2_jitter = base_module.stable_cholesky(layer2_cov, jitter)
    a_parts: list[np.ndarray] = []
    b_parts: list[np.ndarray] = []
    for _name in _M10_L2_TYPE_NAMES:
        f_l2 = layer2_chol @ rng.normal(size=2 * G)
        a_parts.append(f_l2[:G])   # that type at A
        b_parts.append(f_l2[G:])  # that type at B

    # Protocol order P0..P15 = L1-major [C1.A,...,C8.A, C1.B,...,C8.B].
    joint_penultimate = np.concatenate(a_parts + b_parts)
    terminal_cov = base_module.rbf_covariance(
        joint_penultimate, library_spec.amplitude, library_spec.terminal_lengthscale
    )
    terminal_chol, terminal_jitter = base_module.stable_cholesky(terminal_cov, jitter)
    truth = terminal_chol @ rng.normal(size=N_CANDIDATES_M10)

    noise = np.random.default_rng(noise_seed).normal(
        scale=noise_std, size=(N_PROTOCOLS_M10, G)
    ).reshape(-1)
    jitters_used = {
        "layer1": float(layer1_jitter),
        "layer2": float(layer2_jitter),
        "terminal": float(terminal_jitter),
    }
    return truth, noise, joint_penultimate, jitters_used


def draw_pbwind16_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    library_spec: Any,
    jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, float]]]:
    """PB-WIND16 (family_index 107): no-sharing control, 16-protocol
    library.

    ONE shared ``rng`` stream draws sixteen independent depth-3 stacks in
    protocol order P0..P15 (the SAME single stream, protocol order matching
    PB-W16's own flat-index convention), within-protocol order layer1,
    layer2, terminal (each layer its own fresh independent type draw -- no
    type is reused across protocols, unlike PB-W16). Mirrors
    ``draw_pbind8_teacher``'s recipe exactly, generalised from 8 to 16
    protocols. Returns ``(truth[1024], noise[1024], joint_penultimate[1024],
    jitters_used_per_protocol)``.
    """
    G = int(warped_x.shape[0])
    rng = np.random.default_rng(teacher_seed)
    truths: list[np.ndarray] = []
    penultimates: list[np.ndarray] = []
    jitters_used: list[dict[str, float]] = []
    for _ in range(N_PROTOCOLS_M10):
        layer1_cov = base_module.rbf_covariance(
            warped_x, library_spec.amplitude, library_spec.layer1_lengthscale
        )
        layer1_chol, layer1_jitter = base_module.stable_cholesky(layer1_cov, jitter)
        h1 = layer1_chol @ rng.normal(size=G)

        layer2_cov = base_module.rbf_covariance(
            h1, library_spec.amplitude, library_spec.layer2_lengthscale
        )
        layer2_chol, layer2_jitter = base_module.stable_cholesky(layer2_cov, jitter)
        h2 = layer2_chol @ rng.normal(size=G)
        penultimates.append(h2)

        terminal_cov = base_module.rbf_covariance(
            h2, library_spec.amplitude, library_spec.terminal_lengthscale
        )
        terminal_chol, terminal_jitter = base_module.stable_cholesky(terminal_cov, jitter)
        truth_p = terminal_chol @ rng.normal(size=G)
        truths.append(truth_p)
        jitters_used.append(
            {
                "layer1": float(layer1_jitter),
                "layer2": float(layer2_jitter),
                "terminal": float(terminal_jitter),
            }
        )
    truth = np.concatenate(truths)
    joint_penultimate = np.concatenate(penultimates)
    noise = np.random.default_rng(noise_seed).normal(
        scale=noise_std, size=(N_PROTOCOLS_M10, G)
    ).reshape(-1)
    return truth, noise, joint_penultimate, jitters_used



# ---------------------------------------------------------------------------
# M11 additive teacher draws (U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-22
# "widening LAYER-2 sharing" section): 8-protocol libraries with arbitrary
# (n_l1_types, n_l2_types), l1-major protocol order p = i*n_l2_types + j,
# generalising draw_pbw16_teacher's recipe (which is the n_l1_types=2,
# n_l2_types=8 special case) to arbitrary n_l1_types.  The layer-2
# Cholesky-reuse cost control applies identically (one factorisation of the
# (n_l1_types*G, n_l1_types*G) covariance, reused for every layer-2 type's
# independent draw).
# ---------------------------------------------------------------------------


def draw_shared_l1l2_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    library_spec: Any,
    jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
    n_l1_types: int,
    n_l2_types: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Shared-library teacher for arbitrary ``(n_l1_types, n_l2_types)`` at
    the l1-major protocol order (p = i*n_l2_types + j).  ONE ``rng =
    np.random.default_rng(teacher_seed)`` stream draws, in EXACT order: all
    ``n_l1_types`` layer-1 draws (each 64-dim, on the fixed grid, in type
    index order), then all ``n_l2_types`` layer-2 draws (each jointly at the
    concatenated ``n_l1_types*64`` induced points, in type index order --
    the covariance is factorised ONCE and its single Cholesky reused for
    every type, per the mandatory M10/M11 cost control), then f_R jointly at
    the ``n_l1_types*n_l2_types*64`` protocol-ordered penultimate outputs.
    Used (via thin per-family wrappers below) for PB-L2W
    (``n_l1_types=4, n_l2_types=2``) and PB-L2N (``n_l1_types=2,
    n_l2_types=4``); at ``n_l1_types=2`` this reproduces
    ``draw_pbw16_teacher``'s algebra exactly (verified by self-test 2's
    prior-predictive match, not by a byte-identity requirement -- unlike
    M8/M9/M10, M11 introduces no new byte-reproducibility obligation since
    it is new production code, not a rewrite of an existing path).
    """
    G = int(warped_x.shape[0])
    n_protocols = n_l1_types * n_l2_types
    rng = np.random.default_rng(teacher_seed)

    layer1_cov = base_module.rbf_covariance(
        warped_x, library_spec.amplitude, library_spec.layer1_lengthscale
    )
    layer1_chol, layer1_jitter = base_module.stable_cholesky(layer1_cov, jitter)
    layer1_outputs = [layer1_chol @ rng.normal(size=G) for _ in range(n_l1_types)]

    induced = np.concatenate(layer1_outputs)  # layer-1-index-major, n_l1_types*G
    layer2_cov = base_module.rbf_covariance(
        induced, library_spec.amplitude, library_spec.layer2_lengthscale
    )
    # Shared-Cholesky reuse (mandatory): ONE factorisation serves every one
    # of the n_l2_types layer-2 types.
    layer2_chol, layer2_jitter = base_module.stable_cholesky(layer2_cov, jitter)
    blocks_by_i: list[list[np.ndarray]] = [[] for _ in range(n_l1_types)]
    for _ in range(n_l2_types):
        f_l2 = layer2_chol @ rng.normal(size=n_l1_types * G)
        for i in range(n_l1_types):
            blocks_by_i[i].append(f_l2[i * G : (i + 1) * G])

    # l1-major protocol order: for i in range(n_l1_types): all j in order.
    joint_penultimate = np.concatenate([block for i_blocks in blocks_by_i for block in i_blocks])
    terminal_cov = base_module.rbf_covariance(
        joint_penultimate, library_spec.amplitude, library_spec.terminal_lengthscale
    )
    terminal_chol, terminal_jitter = base_module.stable_cholesky(terminal_cov, jitter)
    truth = terminal_chol @ rng.normal(size=n_protocols * G)

    noise = np.random.default_rng(noise_seed).normal(
        scale=noise_std, size=(n_protocols, G)
    ).reshape(-1)
    jitters_used = {
        "layer1": float(layer1_jitter),
        "layer2": float(layer2_jitter),
        "terminal": float(terminal_jitter),
    }
    return truth, noise, joint_penultimate, jitters_used


def draw_pbl2w_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    library_spec: Any,
    jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """PB-L2W (family_index 108): n_l1_types=4, n_l2_types=2 -- the wide
    layer-2-sharing structure (each layer-2 type shared by 4 protocols)."""
    return draw_shared_l1l2_teacher(
        base_module, warped_x, library_spec, jitter, teacher_seed, noise_seed, noise_std,
        n_l1_types=4, n_l2_types=2,
    )


def draw_pbl2n_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    library_spec: Any,
    jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """PB-L2N (family_index 109): n_l1_types=2, n_l2_types=4 -- reproduces
    M9's structure (each layer-2 type shared by 2 protocols)."""
    return draw_shared_l1l2_teacher(
        base_module, warped_x, library_spec, jitter, teacher_seed, noise_seed, noise_std,
        n_l1_types=2, n_l2_types=4,
    )


def draw_pbd24_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    library_spec: Any,
    jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """PB-D24 (family_index 112): the M12 mixed-depth cross-depth-warm-up
    teacher. ONE ``rng = np.random.default_rng(teacher_seed)`` stream, EXACT
    order: A1, A2, A3, A4 (each 64-dim, fixed grid, one shared Cholesky),
    then B (64*4=256-dim, jointly at the concatenated A-outputs
    A-index-major), then C (256-dim, jointly at the concatenated B-outputs,
    same order), then f_R jointly at the 512 protocol-ordered penultimate
    outputs -- SIMPLE protocols 0-3 (penultimate = h_A_i, depth 2) followed
    by TARGET protocols 4-7 (penultimate = h_C_i, depth 4), matching
    U15_PROTOCOL_BANDITS_PLAN.md's M12 section exactly.
    """
    G = int(warped_x.shape[0])
    n_l1 = 4  # precommitted N_L1_TYPES_M12
    n_protocols = 2 * n_l1
    rng = np.random.default_rng(teacher_seed)

    layer1_cov = base_module.rbf_covariance(
        warped_x, library_spec.amplitude, library_spec.layer1_lengthscale
    )
    layer1_chol, layer1_jitter = base_module.stable_cholesky(layer1_cov, jitter)
    layer1_outputs = [layer1_chol @ rng.normal(size=G) for _ in range(n_l1)]
    h_a = np.concatenate(layer1_outputs)  # A-index-major, n_l1*G = 256

    layer2_cov = base_module.rbf_covariance(h_a, library_spec.amplitude, library_spec.layer2_lengthscale)
    layer2_chol, layer2_jitter = base_module.stable_cholesky(layer2_cov, jitter)
    h_b = layer2_chol @ rng.normal(size=n_l1 * G)  # B jointly at h_a

    layer3_cov = base_module.rbf_covariance(h_b, library_spec.amplitude, library_spec.layer2_lengthscale)
    layer3_chol, layer3_jitter = base_module.stable_cholesky(layer3_cov, jitter)
    h_c = layer3_chol @ rng.normal(size=n_l1 * G)  # C jointly at h_b

    joint_penultimate = np.concatenate([h_a, h_c])  # simple (h_A) then target (h_C)
    terminal_cov = base_module.rbf_covariance(
        joint_penultimate, library_spec.amplitude, library_spec.terminal_lengthscale
    )
    terminal_chol, terminal_jitter = base_module.stable_cholesky(terminal_cov, jitter)
    truth = terminal_chol @ rng.normal(size=n_protocols * G)

    noise = np.random.default_rng(noise_seed).normal(
        scale=noise_std, size=(n_protocols, G)
    ).reshape(-1)
    jitters_used = {
        "layer1": float(layer1_jitter),
        "layer2_b": float(layer2_jitter),
        "layer3_c": float(layer3_jitter),
        "terminal": float(terminal_jitter),
    }
    return truth, noise, joint_penultimate, jitters_used


def draw_pbsib_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    library_spec: Any,
    jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """PB-SIB (family_index 115): the M13a "siblings" (LIB-S) teacher.  ONE
    ``rng = np.random.default_rng(teacher_seed)`` stream, EXACT order: A_1,
    A_2, A_3, A_4, A'_1, A'_2 (each 64-dim, fixed grid, one shared
    Cholesky -- 6 layer-1 draws total, targets first then siblings), then B
    (64*6=384-dim, jointly at the concatenated 6 layer-1 outputs, same
    order), then C (384-dim, jointly at the concatenated B-outputs), then
    f_R jointly at the 384 protocol-ordered penultimate outputs -- EVERY
    protocol here is depth 4 (targets T_1..T_4 THEN siblings U_1, U_2), so
    the penultimate assembly is h_C alone (no separate depth-2 set, unlike
    PB-D24)."""
    G = int(warped_x.shape[0])
    n_l1 = 6  # 4 targets + 2 siblings
    n_protocols = n_l1
    rng = np.random.default_rng(teacher_seed)

    layer1_cov = base_module.rbf_covariance(
        warped_x, library_spec.amplitude, library_spec.layer1_lengthscale
    )
    layer1_chol, layer1_jitter = base_module.stable_cholesky(layer1_cov, jitter)
    layer1_outputs = [layer1_chol @ rng.normal(size=G) for _ in range(n_l1)]
    h_a = np.concatenate(layer1_outputs)  # targets then siblings, n_l1*G = 384

    layer2_cov = base_module.rbf_covariance(h_a, library_spec.amplitude, library_spec.layer2_lengthscale)
    layer2_chol, layer2_jitter = base_module.stable_cholesky(layer2_cov, jitter)
    h_b = layer2_chol @ rng.normal(size=n_l1 * G)  # B jointly at h_a

    layer3_cov = base_module.rbf_covariance(h_b, library_spec.amplitude, library_spec.layer2_lengthscale)
    layer3_chol, layer3_jitter = base_module.stable_cholesky(layer3_cov, jitter)
    h_c = layer3_chol @ rng.normal(size=n_l1 * G)  # C jointly at h_b

    joint_penultimate = h_c  # every protocol depth 4: penultimate is h_C alone
    terminal_cov = base_module.rbf_covariance(
        joint_penultimate, library_spec.amplitude, library_spec.terminal_lengthscale
    )
    terminal_chol, terminal_jitter = base_module.stable_cholesky(terminal_cov, jitter)
    truth = terminal_chol @ rng.normal(size=n_protocols * G)

    noise = np.random.default_rng(noise_seed).normal(
        scale=noise_std, size=(n_protocols, G)
    ).reshape(-1)
    jitters_used = {
        "layer1": float(layer1_jitter),
        "layer2_b": float(layer2_jitter),
        "layer3_c": float(layer3_jitter),
        "terminal": float(terminal_jitter),
    }
    return truth, noise, joint_penultimate, jitters_used


def draw_pbbat_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    library_spec: Any,
    jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """PB-BAT (family_index 114): the M13a "coverage battery" (LIB-B)
    teacher.  ONE ``rng = np.random.default_rng(teacher_seed)`` stream,
    EXACT order: A_1..A_4 (each 64-dim, fixed grid), then B (256-dim,
    jointly at the concatenated 4 A-outputs, A-index-major -- SAME 256
    normals PB-D24's own B stage would consume), then C (256-dim, jointly
    at the concatenated B-outputs), then f_R jointly at the 640
    protocol-ordered penultimate outputs.

    S_B=R.B.w and S_C=R.C.w are the DETERMINISTIC GP-conditional-mean
    ("BLUP") readouts of B (resp. C) at the known ``RAMP_W_LIB_B`` GIVEN the
    realised h_A/h_B draws above -- consuming NO extra RNG draws (see
    u15_protocol_backend.py's "M13a posterior screen" constants-block
    docstring for why this, not an extra-residual draw, is the construction
    consistent with "w needs no whitened state" and with teacher/learner
    reproducing the same joint law). Penultimate order (matching
    u15_protocol_backend.pushforward_shared_h_battery exactly): ``[h_C
    (target, 256), h_A (simple, 256), b_w (64), c_w (64)]`` -- target-first,
    the OPPOSITE of PB-D24's own simple-first convention.
    """
    G = int(warped_x.shape[0])
    n_l1 = 4  # precommitted N_L1_TYPES_M12
    n_protocols = 2 * n_l1 + 2
    ls2 = library_spec.layer2_lengthscale
    amp2 = library_spec.amplitude**2
    w = RAMP_W_LIB_B
    rng = np.random.default_rng(teacher_seed)

    layer1_cov = base_module.rbf_covariance(
        warped_x, library_spec.amplitude, library_spec.layer1_lengthscale
    )
    layer1_chol, layer1_jitter = base_module.stable_cholesky(layer1_cov, jitter)
    layer1_outputs = [layer1_chol @ rng.normal(size=G) for _ in range(n_l1)]
    h_a = np.concatenate(layer1_outputs)  # A-index-major, n_l1*G = 256

    layer2_cov = base_module.rbf_covariance(h_a, library_spec.amplitude, ls2)
    layer2_chol, layer2_jitter = base_module.stable_cholesky(layer2_cov, jitter)
    xi_b = rng.normal(size=n_l1 * G)
    h_b = layer2_chol @ xi_b  # B jointly at h_a

    layer3_cov = base_module.rbf_covariance(h_b, library_spec.amplitude, ls2)
    layer3_chol, layer3_jitter = base_module.stable_cholesky(layer3_cov, jitter)
    xi_c = rng.normal(size=n_l1 * G)
    h_c = layer3_chol @ xi_c  # C jointly at h_b

    # Deterministic BLUP readouts at w: alpha = K_AA^{-1} h = chol^{-T} xi
    # (since h = chol @ xi) -- one triangular solve each, no extra RNG draws.
    alpha_b = np.linalg.solve(layer2_chol.T, xi_b)
    cross_aw = amp2 * np.exp(-0.5 * ((h_a[:, None] - w[None, :]) / ls2) ** 2)
    b_w = cross_aw.T @ alpha_b  # (64,)

    alpha_c = np.linalg.solve(layer3_chol.T, xi_c)
    cross_bw = amp2 * np.exp(-0.5 * ((h_b[:, None] - w[None, :]) / ls2) ** 2)
    c_w = cross_bw.T @ alpha_c  # (64,)

    joint_penultimate = np.concatenate([h_c, h_a, b_w, c_w])  # target, simple, S_B, S_C
    terminal_cov = base_module.rbf_covariance(
        joint_penultimate, library_spec.amplitude, library_spec.terminal_lengthscale
    )
    terminal_chol, terminal_jitter = base_module.stable_cholesky(terminal_cov, jitter)
    truth = terminal_chol @ rng.normal(size=n_protocols * G)

    noise = np.random.default_rng(noise_seed).normal(
        scale=noise_std, size=(n_protocols, G)
    ).reshape(-1)
    jitters_used = {
        "layer1": float(layer1_jitter),
        "layer2_b": float(layer2_jitter),
        "layer3_c": float(layer3_jitter),
        "terminal": float(terminal_jitter),
    }
    return truth, noise, joint_penultimate, jitters_used


TEACHER_DRAW_FUNCTIONS = {
    "PB-A": draw_pba_teacher,
    "PB-IND": draw_pbind_teacher,
    "PB-B": draw_pbb_teacher,
    "PB-A8": draw_pba8_teacher,
    "PB-IND8": draw_pbind8_teacher,
    "PB-W16": draw_pbw16_teacher,
    "PB-WIND16": draw_pbwind16_teacher,
    # M11: PB-L2W-IND/PB-L2N-IND are independent-type-draw controls over 8
    # protocols -- architecture (n_l1_types/n_l2_types) is irrelevant to an
    # independent-draw teacher (each protocol is its own from-scratch
    # depth-3 stack), so both reuse draw_pbind8_teacher's exact 8-protocol
    # recipe verbatim (same as PB-IND8's own construction); only the
    # family_index -> teacher_seed differs.
    "PB-L2W": draw_pbl2w_teacher,
    "PB-L2N": draw_pbl2n_teacher,
    "PB-L2W-IND": draw_pbind8_teacher,
    "PB-L2N-IND": draw_pbind8_teacher,
    # M12: PB-D24's own mixed-depth teacher (see draw_pbd24_teacher's
    # docstring).
    "PB-D24": draw_pbd24_teacher,
    # M13a: PB-SIB/PB-BAT's own teachers (see their docstrings).
    "PB-SIB": draw_pbsib_teacher,
    "PB-BAT": draw_pbbat_teacher,
}


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


def run_replicate(
    base_module: Any,
    u15_backend_module: Any,
    backend: Any,
    x: np.ndarray,
    warped_x: np.ndarray,
    library_spec: Any,
    family: str,
    family_index: int,
    replicate: int,
    replicate_start: int,
    initial_flat: list[int],
    noise_std: float,
    kernel_jitter: float,
    total_observations: int,
    ess_fraction: float,
    pcn_beta: float,
    pcn_mode: str,
    rejuvenate_every_round: bool,
    particles: int,
    run_name: str,
    initial_condition: str | None = None,
) -> dict[str, Any]:
    """One matched teacher/noise/inference replicate -> precommitted record dict.

    ``replicate`` is the ABSOLUTE replicate index r (not a 0-based position
    within this run). Only families with ``FAMILY_REGISTRY[family]["backend"]
    in ("shared", "independent")`` reach this function in practice
    (parse_args rejects the others) -- currently PB-A/PB-A8 (shared,
    ``SharedProtocolGpnBackend``) and PB-IND/PB-IND8 (independent,
    ``IndependentProtocolGpnBackend``) -- but the teacher draw is dispatched
    generically through ``TEACHER_DRAW_FUNCTIONS`` for symmetry and to
    exercise PB-B's teacher generator identically if this driver is ever
    extended to run its (M8-comparison-owned) "indep_single" baseline.
    ``backend.n_candidates``/``backend.n_protocols`` (set from the family's
    own ``n_protocols``/``n_l2_types`` at construction time -- see
    run_worker) drive every joint-space-sized array below, so this function
    needs no family-specific branching beyond the teacher-draw dispatch:
    both backend classes expose the identical duck-typed interface
    (``initialise``, ``posterior_summary_extended``, ``layer1_jitter_used``,
    ``pcn_steps``, ``n_pcn_blocks``, ...) used below; the record's own
    ``"backend"`` config field is filled in from ``type(backend).__name__``
    so it reflects whichever class was actually constructed.
    """
    teacher_seed = SEED_BASE + FAMILY_INDEX_SEED_SPACING * family_index + 10 * replicate
    noise_seed = teacher_seed + 1
    inference_seed = teacher_seed + 2

    teacher_draw_fn = TEACHER_DRAW_FUNCTIONS.get(family)
    if teacher_draw_fn is None or FAMILY_REGISTRY[family]["backend"] not in (
        "shared",
        "independent",
    ):
        # pragma: no cover -- unreachable via the CLI (parse_args guards this)
        raise ValueError(f"run_replicate has no calibration path for family={family!r}")
    truth, noise, _joint_penultimate, jitters_used = teacher_draw_fn(
        base_module, warped_x, library_spec, kernel_jitter, teacher_seed,
        noise_seed, noise_std,
    )
    noisy_truth = truth + noise
    n_candidates = backend.n_candidates
    n_protocols = backend.n_protocols

    latent = backend.initialise(inference_seed)
    logweights = np.full(backend.n_particles, -math.log(backend.n_particles))
    old_loglik = np.zeros(backend.n_particles, dtype=np.float64)
    observed: list[int] = list()
    resampling_count = 0
    last_acceptance: float | np.ndarray | None = None
    last_pcn_beta: float | np.ndarray | None = None
    last_first_segment_acceptance: float | np.ndarray | None = None
    last_rejuvenated = False
    is_segment_mode = pcn_mode in ("segment", "segment-blocked")
    # M7b remedy: one running pCN-beta state per REPLICATE trajectory (reset
    # fresh here even though `backend` itself is reused across many
    # replicates by run_worker's backend_cache -- see PcnBetaState's
    # docstring). `pcn_beta` is the --pcn-beta CLI value, used verbatim by
    # "fixed" mode's schedule; "adaptive"/"adaptive-blocked"/"segment"/
    # "segment-blocked" ignore it (their initial beta is PcnBetaState's own
    # ADAPTIVE_BETA_INITIAL).
    pcn_state = u15_backend_module.PcnBetaState(
        mode=pcn_mode, fixed_beta=pcn_beta, n_blocks=backend.n_pcn_blocks
    )

    def _consume_assimilate_result(acceptance: Any, effective_beta: float | np.ndarray) -> None:
        """Shared by both call sites below (initial design loop, main
        loop): unpack ``acceptance`` per the M7c ``SegmentRejuvenationInfo``
        shape in the two segment modes, else per the pre-M7c plain
        float/array convention, then warm-start ``pcn_state`` for the next
        round. No-op (only ``last_rejuvenated`` is set by the caller) when
        ``acceptance is None`` (no rejuvenation happened this call)."""
        nonlocal last_acceptance, last_pcn_beta, last_first_segment_acceptance
        if acceptance is None:
            return
        if is_segment_mode:
            last_acceptance = acceptance.last_segment_acceptance
            last_pcn_beta = acceptance.beta_used_final_segment
            last_first_segment_acceptance = acceptance.first_segment_acceptance
        else:
            last_acceptance = acceptance
            last_pcn_beta = effective_beta
        pcn_state.update(acceptance)

    for flat_index in initial_flat:
        observed.append(int(flat_index))
        effective_beta = pcn_state.current(len(observed))
        (
            latent,
            old_loglik,
            logweights,
            _,
            acceptance,
            resampling_count,
            last_rejuvenated,
        ) = u15_backend_module.assimilate_u15(
            backend,
            latent,
            old_loglik,
            logweights,
            observed,
            noisy_truth,
            ess_fraction,
            effective_beta,
            inference_seed,
            len(initial_flat),
            resampling_count,
            force_rejuvenate=rejuvenate_every_round,
        )
        _consume_assimilate_result(acceptance, effective_beta)

    n0 = len(initial_flat)
    n_rounds = total_observations - n0 + 1
    levels = np.asarray(base_module.EXTENDED_QUANTILE_LEVELS, dtype=np.float64)
    n_levels = levels.shape[0]

    rounds = np.arange(n0, total_observations + 1, dtype=np.int64)
    mean_arr = np.zeros((n_rounds, n_candidates), dtype=np.float64)
    sd_arr = np.zeros((n_rounds, n_candidates), dtype=np.float64)
    quantiles_arr = np.zeros((n_rounds, n_levels, n_candidates), dtype=np.float64)
    pit_arr = np.zeros((n_rounds, n_candidates), dtype=np.float64)
    rmse_arr = np.zeros(n_rounds, dtype=np.float64)
    integrated_variance_arr = np.zeros(n_rounds, dtype=np.float64)
    simple_regret_arr = np.zeros(n_rounds, dtype=np.float64)
    ess_arr = np.zeros(n_rounds, dtype=np.float64)
    resampling_count_arr = np.zeros(n_rounds, dtype=np.int64)
    pcn_acceptance_arr = np.full(n_rounds, np.nan, dtype=np.float64)
    # M7b additive keys (U15_PROTOCOL_BANDITS_PLAN.md's task shared context,
    # "Persist per round ... ADDITIVE keys only"): the beta actually used by
    # the last rejuvenation carried forward to this checkpoint, mirroring
    # pcn_acceptance_arr's own "nan until the first resampling" convention
    # exactly. "pcn_beta" is always present (mean over blocks in blocked
    # mode); "pcn_beta_blocks" is additionally present only in blocked mode.
    pcn_beta_arr = np.full(n_rounds, np.nan, dtype=np.float64)
    pcn_beta_blocks_arr = (
        np.full((n_rounds, backend.n_pcn_blocks), np.nan, dtype=np.float64)
        if pcn_mode in ("adaptive-blocked", "segment-blocked")
        else None
    )
    # M7c additive keys: "pcn_acceptance_first_segment" (segment modes
    # only, same "nan until first rejuvenation" convention as
    # pcn_acceptance_arr) and "rejuvenated" (ALWAYS present, every mode --
    # see u15_protocol_backend.assimilate_u15's docstring / this driver's
    # --rejuvenate-every-round flag).
    pcn_acceptance_first_segment_arr = (
        np.full(n_rounds, np.nan, dtype=np.float64) if is_segment_mode else None
    )
    rejuvenated_arr = np.zeros(n_rounds, dtype=np.int8)
    max_cdf_error_arr = np.zeros(n_rounds, dtype=np.float64)
    recommendation_flat_arr = np.zeros(n_rounds, dtype=np.int64)
    nonfinite_count_arr = np.zeros(n_rounds, dtype=np.int64)

    true_maximum = float(np.max(truth))
    true_maximizer_flat = int(np.argmax(truth))

    round_i = 0
    obs_indices = y_padded = active = None  # populated every iteration below
    while len(observed) <= total_observations:
        weights, ess = base_module.normalize_logweights(logweights)
        obs_indices, y_padded, active = u15_backend_module.padded_observations_u15(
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
        available = np.ones(n_candidates, dtype=bool)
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
            float(np.mean(last_acceptance)) if last_acceptance is not None else np.nan
        )
        pcn_beta_arr[round_i] = (
            float(np.mean(last_pcn_beta)) if last_pcn_beta is not None else np.nan
        )
        if pcn_beta_blocks_arr is not None:
            pcn_beta_blocks_arr[round_i] = (
                np.asarray(last_pcn_beta, dtype=np.float64)
                if last_pcn_beta is not None
                else np.nan
            )
        if pcn_acceptance_first_segment_arr is not None:
            pcn_acceptance_first_segment_arr[round_i] = (
                float(np.mean(last_first_segment_acceptance))
                if last_first_segment_acceptance is not None
                else np.nan
            )
        rejuvenated_arr[round_i] = np.int8(last_rejuvenated)
        max_cdf_error_arr[round_i] = float(
            np.max(np.abs(cdf_at_quantiles - levels[:, None]))
        )
        recommendation_flat_arr[round_i] = recommendation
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
        effective_beta = pcn_state.current(len(observed))
        (
            latent,
            old_loglik,
            logweights,
            _,
            acceptance,
            resampling_count,
            last_rejuvenated,
        ) = u15_backend_module.assimilate_u15(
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
            force_rejuvenate=rejuvenate_every_round,
        )
        _consume_assimilate_result(acceptance, effective_beta)

    assert round_i == n_rounds, f"expected {n_rounds} rounds, recorded {round_i}"
    # The FINAL round's padded observation triple already IS the
    # N_MAX_U15=40-slot zero-padded array the plan's "observed_flat" schema
    # field wants -- reused directly rather than rebuilt.
    observed_flat_padded = np.asarray(obs_indices, dtype=np.int64)
    initial_flat_arr = np.asarray(initial_flat, dtype=np.int64)
    protocol_index = np.repeat(np.arange(n_protocols, dtype=np.int64), GRID_SIZE_PER_PROTOCOL)
    x_tiled = np.tile(np.asarray(x, dtype=np.float64), n_protocols)

    config = {
        "family": family,
        "family_index": family_index,
        "replicate": replicate,
        "replicate_start": replicate_start,
        "initial_condition": initial_condition,
        "seeds": {
            "teacher_seed": teacher_seed,
            "noise_seed": noise_seed,
            "inference_seed": inference_seed,
        },
        "library_spec": {
            "amplitude": library_spec.amplitude,
            "layer1_lengthscale": library_spec.layer1_lengthscale,
            "layer2_lengthscale": library_spec.layer2_lengthscale,
            "terminal_lengthscale": library_spec.terminal_lengthscale,
        },
        "teacher_jitters_used": jitters_used,
        "particles": particles,
        "n_initial": n0,
        "total_observations": total_observations,
        "n_candidates": n_candidates,
        "n_protocols": n_protocols,
        "noise_std": noise_std,
        "kernel_jitter_requested": kernel_jitter,
        "learner_layer1_jitter_used": float(backend.layer1_jitter_used),
        "ess_fraction": ess_fraction,
        "pcn_steps": backend.pcn_steps,
        "pcn_mode": pcn_mode,
        "pcn_beta": pcn_beta,
        "pcn_beta_schedule": (
            "beta*min(1,sqrt(4/n_observations))"
            if pcn_mode == "fixed"
            else (
                "M7b adaptive: beta<-clip(beta*exp(0.5*(acc-0.23)),0.01,0.5) "
                f"after every rejuvenation, seeded at "
                f"{u15_backend_module.ADAPTIVE_BETA_INITIAL} "
                f"(per-block in adaptive-blocked mode)"
            )
            if pcn_mode in ("adaptive", "adaptive-blocked")
            else (
                "M7c segment: within-round segments of "
                f"{getattr(backend, 'pcn_segment_length', None)} pCN steps, "
                "beta<-clip(beta*exp(0.5*(seg_acc-0.23)),0.002,0.5) between "
                f"segments, seeded at {u15_backend_module.ADAPTIVE_BETA_INITIAL} "
                "(per-block in segment-blocked mode)"
            )
        ),
        "rejuvenate_every_round": rejuvenate_every_round,
        "run_name": run_name,
        "backend": type(backend).__name__,
    }

    record: dict[str, Any] = {
        "x": x_tiled,
        "protocol_index": protocol_index,
        "truth": truth.astype(np.float64),
        "noisy_truth": noisy_truth.astype(np.float64),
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
        # M7b additive keys -- see pcn_beta_arr/pcn_beta_blocks_arr's
        # allocation comment above.
        "pcn_beta": pcn_beta_arr,
        "max_cdf_error": max_cdf_error_arr,
        "observed_flat": observed_flat_padded,
        "initial_flat": initial_flat_arr,
        "recommendation_flat": recommendation_flat_arr,
        "true_maximizer_flat": np.int64(true_maximizer_flat),
        "config_json": json.dumps(config),
        # Additive key (u15_aggregate.py's fixed key list ignores unknown
        # keys, same convention as u13_aggregate.py's _STACK_KEYS): per-round
        # non-finite localizer, same rationale as u13/u14's own copy.
        "nonfinite_count": nonfinite_count_arr,
        # M7c additive key: whether THIS round's assimilation actually ran a
        # rejuvenation (ESS-triggered or, with --rejuvenate-every-round,
        # forced) -- present in every pcn_mode, not just the segment modes.
        "rejuvenated": rejuvenated_arr,
    }
    if pcn_beta_blocks_arr is not None:
        record["pcn_beta_blocks"] = pcn_beta_blocks_arr
    if pcn_acceptance_first_segment_arr is not None:
        record["pcn_acceptance_first_segment"] = pcn_acceptance_first_segment_arr
    return record


def run_worker(args: argparse.Namespace) -> None:
    import jax  # noqa: E402 -- deferred: CUDA_VISIBLE_DEVICES already fixed
    import u11_exact_gpn_ucb_initial_design as base  # noqa: E402
    import u15_protocol_backend as u15backend  # noqa: E402

    assert u15backend.N_MAX_U15 == N_MAX_U15, "u15_protocol_backend N_MAX_U15 drifted"
    # M8-default drift checks (unchanged).
    assert u15backend.N_CANDIDATES == N_CANDIDATES, "u15_protocol_backend N_CANDIDATES drifted"
    assert u15backend.N_PROTOCOLS == N_PROTOCOLS, "u15_protocol_backend N_PROTOCOLS drifted"
    assert (
        u15backend.GRID_SIZE_PER_PROTOCOL == GRID_SIZE_PER_PROTOCOL
    ), "u15_protocol_backend GRID_SIZE_PER_PROTOCOL drifted"
    assert (
        u15backend.PCN_SEGMENT_LENGTH == PCN_SEGMENT_LENGTH
    ), "u15_protocol_backend PCN_SEGMENT_LENGTH drifted"
    # M13a additive: RAMP_W_LIB_B is redefined locally (see its docstring
    # above) rather than imported, so verify the two copies actually agree
    # before either is used for LIB-B's (PB-BAT's) ramp protocols S_B/S_C.
    assert np.array_equal(
        u15backend.RAMP_W_LIB_B, RAMP_W_LIB_B
    ), "u15_protocol_backend RAMP_W_LIB_B drifted"
    # M9 drift checks (additive).
    assert u15backend.N_PROTOCOLS_M9 == N_PROTOCOLS_M9, "u15_protocol_backend N_PROTOCOLS_M9 drifted"
    assert u15backend.N_L2_TYPES_M9 == N_L2_TYPES_M9, "u15_protocol_backend N_L2_TYPES_M9 drifted"
    assert (
        u15backend.N_CANDIDATES_M9 == N_CANDIDATES_M9
    ), "u15_protocol_backend N_CANDIDATES_M9 drifted"
    # M10 drift checks (additive).
    assert (
        u15backend.N_PROTOCOLS_M10 == N_PROTOCOLS_M10
    ), "u15_protocol_backend N_PROTOCOLS_M10 drifted"
    assert (
        u15backend.N_L2_TYPES_M10 == N_L2_TYPES_M10
    ), "u15_protocol_backend N_L2_TYPES_M10 drifted"
    assert (
        u15backend.N_CANDIDATES_M10 == N_CANDIDATES_M10
    ), "u15_protocol_backend N_CANDIDATES_M10 drifted"

    shard = args.worker_shard
    run_dir = RUN_ROOT / args.run_name
    source = json.loads(args.grid_source_json.resolve().read_text(encoding="utf-8"))
    x = np.asarray(source["teacher"]["x"], dtype=np.float64)
    warped_x = np.asarray(source["teacher"]["warped_x"], dtype=np.float64)
    if len(x) != GRID_SIZE_PER_PROTOCOL:
        raise ValueError(f"expected the {GRID_SIZE_PER_PROTOCOL}-point U10 grid, got {len(x)}")

    library_spec = u15backend.ProtocolLibrarySpec()
    # M9 additive: the tiled initial-index grid position is now PER FAMILY
    # (its width depends on that family's own n_protocols) -- computed once
    # per family below, not once globally as before.
    # M10 additive: the SET of protocols that receive that grid position is
    # now also per-family (``family_initial_protocols`` -- ALL protocols for
    # every family through M9, only the even-indexed 8 of 16 for PB-W16/
    # PB-WIND16's PARTIAL initial design).
    # M12 additive: the NUMBER of grid positions per protocol is now also
    # per-family (``family_initial_points_per_protocol`` -- 1 for every
    # family through M11, 2 for PB-D24) and the protocol SET may depend on
    # ``--initial-condition`` (``family_initial_protocols``'s ``condition``
    # argument). At points_per_protocol==1 this reduces to EXACTLY the old
    # ``[p*G + i0 for p in protocols]`` list (protocol-major, single point),
    # so every pre-M12 family's initial_flat is byte-identical.
    initial_flat_by_family: dict[str, list[int]] = {}
    for family in args.families:
        entry = FAMILY_REGISTRY[family]
        n_pts = family_initial_points_per_protocol(entry)
        grid_indices = base.initial_indices(x, n_pts)
        protocols = family_initial_protocols(entry, args.initial_condition)
        initial_flat_by_family[family] = [
            p * GRID_SIZE_PER_PROTOCOL + idx for p in protocols for idx in grid_indices
        ]

    tasks = enumerate_tasks(args.families, args.replicates, args.replicate_start)
    my_tasks = shard_tasks(tasks, args.workers, shard)
    print(
        f"[worker {shard}] JAX {jax.__version__} backend={jax.default_backend()} "
        f"gpu_devices={len(jax.devices('gpu'))} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} "
        f"particles={args.particles} tasks={len(my_tasks)} "
        f"initial_flat_by_family={initial_flat_by_family}",
        flush=True,
    )

    backend_cache: dict[str, Any] = {}
    started = time.time()
    for family, replicate in my_tasks:
        entry = FAMILY_REGISTRY[family]
        if entry["backend"] not in ("shared", "independent"):
            raise RuntimeError(
                f"family={family} has backend={entry['backend']!r}; only "
                "'shared' (PB-A, PB-A8) and 'independent' (PB-IND, PB-IND8) "
                "families are runnable by this worker (parse_args should "
                "have already rejected this)"
            )
        initial_flat = initial_flat_by_family[family]
        if family not in backend_cache:
            t0 = time.time()
            if entry["backend"] == "shared":
                backend = u15backend.SharedProtocolGpnBackend(
                    warped_x,
                    library_spec,
                    args.noise_std**2,
                    args.kernel_jitter,
                    args.particles,
                    args.pcn_steps,
                    pcn_mode=args.pcn_mode,
                    n_l2_types=entry.get("n_l2_types", 2),
                    protocol_order=entry.get("protocol_order", "l2_major"),
                    n_l1_types=entry.get("n_l1_types", 2),
                    n_l3_types=entry.get("n_l3_types", 0),
                )
            else:  # "independent" -- the matched no-sharing ablation learner
                backend = u15backend.IndependentProtocolGpnBackend(
                    warped_x,
                    library_spec,
                    args.noise_std**2,
                    args.kernel_jitter,
                    args.particles,
                    args.pcn_steps,
                    pcn_mode=args.pcn_mode,
                    n_protocols=entry["n_protocols"],
                    protocol_depths=entry.get("protocol_depths"),
                )
            backend_cache[family] = backend
            print(
                f"[worker {shard}] compiled backend family={family} "
                f"backend_class={type(backend).__name__} "
                f"n_protocols={backend.n_protocols} "
                f"n_candidates={backend.n_candidates} "
                f"layer1_jitter_used={backend.layer1_jitter_used:g} "
                f"seconds={time.time() - t0:.2f}",
                flush=True,
            )
        backend = backend_cache[family]

        rep_started = time.time()
        record = run_replicate(
            base,
            u15backend,
            backend,
            x,
            warped_x,
            library_spec,
            family,
            entry["family_index"],
            replicate,
            args.replicate_start,
            initial_flat,
            args.noise_std,
            args.kernel_jitter,
            args.total_observations,
            args.ess_fraction,
            args.pcn_beta,
            args.pcn_mode,
            args.rejuvenate_every_round,
            args.particles,
            args.run_name,
            args.initial_condition,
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
