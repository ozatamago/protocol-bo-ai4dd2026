#!/usr/bin/env python3
"""U15 paired comparison driver: Protocol-bandits shared-type sharing vs baselines.

Implements the scenario-2 comparison precommitted in
``U15_PROTOCOL_BANDITS_PLAN.md`` ("Learners / comparison arms") and the task
shared context, in the ``u14_compare.py`` orchestrator/worker pattern, over
the joint arm space S = 4 protocols x 64 grid points = 256 (flat index =
``protocol*64 + x_index``; protocols P1=R.B.A, P2=R.C.A, P3=R.B.D, P4=R.C.D).

Four arms, all sharing each replicate's (teacher, noise, initial 4
observations) -- fully paired, exactly as U14:

* ``shared_gpn`` -- ``u15_protocol_backend.SharedProtocolGpnBackend``: one
  whitened state PER TYPE (xi_A, xi_D, xi_B, xi_C), terminal R
  Rao-Blackwellised jointly over the pooled 256-point observations. The
  "Protocol bandits" learner under test.
* ``indep_gpn`` -- ``u15_protocol_backend.IndependentProtocolGpnBackend``:
  four independent depth-3 whitened stacks, no sharing. Isolates the
  transfer effect (ablation).
* ``indep_single`` -- one exact conjugate RBF GP per protocol, fixed hypers
  from the moment-matching hyper-fit (``u15_fit_single_gp_hypers.py``,
  fit on protocol P1's marginal only; by symmetry the same JSON's hypers
  serve all four protocols of that family). The paper's stated baseline.
* ``random`` -- uniform acquisition over unobserved (protocol, x) pairs;
  recommends argmax observed (noisy) y over the WHOLE joint space (no
  per-protocol split -- there is no model).

Teachers (family registry below, seeds byte-identical to the task shared
context: ``teacher_seed = 41000000 + 100000*family_index + 10*replicate``,
``noise_seed = teacher_seed + 1``, ``inference_seed = teacher_seed + 2``):

* ``PB-A`` (family_index 101): the shared-library teacher -- ONE draw of
  (f_A, f_D, f_B, f_C, f_R) per replicate, composed into all four protocols.
  Main-claim family: shared_gpn should beat both baselines.
* ``PB-IND`` (family_index 102): identical depth-3 architecture but every
  protocol gets its OWN independent type draws (no sharing in the truth).
  Sharing must not fabricate a gain here: indep_gpn should win or tie
  vs shared_gpn.
* ``PB-B`` (family_index 103): four independent single-layer RBF draws, one
  per protocol (amp 0.70, ls 0.50). indep_single should win or tie vs
  everything.

Exact teacher-draw RNG order (one ``np.random.default_rng(teacher_seed)``
stream throughout; ``stable_cholesky`` jitter 1e-8 by default at every
step -- see ``draw_pb_a_teacher``/``draw_pb_ind_teacher``/``draw_pb_b_teacher``
below, which mirror ``u15_protocol_backend.pushforward_shared_h``'s
construction order EXACTLY so that the SharedProtocolGpnBackend's induced
prior matches the PB-A teacher's law, including cross-protocol covariances):

* PB-A: f_A = chol(K1(warped_x)) @ normal(64); f_D likewise (64); f_B drawn
  JOINTLY at the concatenated induced points [A-outputs, D-outputs] via
  chol of the 128x128 K2 (A block first); f_C likewise (128, same K2); f_R
  drawn jointly at the four protocols' penultimate outputs in protocol
  order P1, P2, P3, P4 (256x256 chol of K_R). Noise:
  ``default_rng(noise_seed).normal(scale=noise_std, size=(4,64))``,
  flattened protocol-major.
* PB-IND: same per-layer recipe, but every protocol draws its OWN
  independent layer1/layer2/terminal functions (no concatenation across
  protocols anywhere) -- protocol order P1..P4, within-protocol order
  layer1, layer2, terminal (12 draws total: 8 hidden + 4 terminal).
* PB-B: one 64x64 K(warped_x; amp 0.70, ls 0.50) chol reused for all four
  protocols, each protocol an independent draw -- protocol order P1..P4.

Two modes, one script, same orchestrator/worker split as
``u13_matched_calibration.py``/``u14_compare.py``:

* Orchestrator (default, no ``--worker-shard``): stdlib/numpy/scipy only --
  never imports JAX (this module imports ``u14_compare`` for its
  generically-reusable pure helpers -- ``FIVE_STARTS``, ``fit_type2_mle``,
  ``single_gp_posterior``, ``parse_fixed_hypers_tokens``,
  ``resolve_visible_gpu_ids``, ``enumerate_tasks``, ``shard_tasks`` -- none
  of which touch JAX at module scope, exactly as u14_compare's own
  docstring establishes). Computes the (family, replicate) task list,
  shards it round-robin over ``--workers`` subprocesses, pins each worker's
  ``CUDA_VISIBLE_DEVICES``, waits, exits nonzero on any failure.
* Worker (``--worker-shard K``): imports ``u11_exact_gpn_ucb_initial_design``
  (deferred -- imports jax) and, only if ``shared_gpn``/``indep_gpn`` is
  requested, ``u15_protocol_backend`` too (also deferred -- imports jax),
  building ONE ``SharedProtocolGpnBackend``/``IndependentProtocolGpnBackend``
  per requested GPN arm ONCE per worker (unlike u14, every U15 family uses
  the SAME learner hypers regardless of teacher family -- PB-IND/PB-B are
  deliberately mismatched-teacher tests of the SAME fixed learner, not a
  different learner spec per family -- so there is no per-family backend
  cache key here, only a per-arm one). GPN arms share ONE particle count
  (``--particles``), unlike u14's particle ladder: this is a single
  fairness-of-budget comparison between two model STRUCTURES at equal
  particle budget, not a particle-count sweep, so shared_gpn's 384-dim
  whitened state and indep_gpn's 512-dim state get the identical particle
  budget rather than separate rungs. Within one replicate, every requested
  arm runs sequentially on the SAME teacher draw, SAME noise array, and
  SAME 4 initial observations -- this is what makes the paired-bootstrap
  analysis in ``u15_compare_aggregate.py`` valid.

Precommitted schema, one ``.npz`` per (family, arm, replicate) at
``results/u15_comparison/<run_name>/<family>/<arm>/rep_NNNN.npz``: ``truth``
f8[256], ``protocol_index`` i8[256] (``= flat_index // 64``, fixed, stored
per record per the precommitted schema), ``rounds`` i8[R] [n from 4..
total_observations], ``simple_regret`` f8[R], ``recommendation_flat`` i8[R],
``observed_flat`` i8[total_observations], ``seconds_by_round`` f8[R],
``pcn_acceptance`` f8[R] (nan for non-GPN arms), ``config_json`` str.

Two ADDITIVE fields beyond the precommitted schema (matching u14's own
precedent: its ``single_mle`` arm alone gets extra ``mle_amplitude``/
``mle_lengthscale`` fields, "no other arm gets them"): every arm that
maintains an actual posterior mean over the 256 joint points
(``shared_gpn``, ``indep_gpn``, ``indep_single`` -- NOT ``random``, which has
no model) additionally stores ``mean_probe_n16`` f8[256], a snapshot of that
arm's posterior mean at the round with exactly ``RMSE_PROBE_ROUND`` (16)
observations (all-NaN if that round was never reached, e.g. a
``--total-observations`` < 16 smoke test). This is the ONLY way to compute
the plan's "per-protocol posterior RMSE transfer probe at n=16" downstream
in the aggregator, since the base comparison schema has no posterior-mean
field at all (unlike the calibration schema's ``mean``/``sd``/``quantiles``).

A THIRD additive field, wired at M7c-config time (task shared context):
every record also carries ``pcn_beta`` f8[R] (nan for non-GPN arms), the pCN
step size actually USED by the last rejuvenation carried forward to that
checkpoint (mean-reduced over blocks/segments where applicable), mirroring
``pcn_acceptance``'s own "nan until the first rejuvenation" convention --
the paired diagnostic ``u15_protocol_bandits.py``'s calibration schema
already persists for the same reason (M6's acceptance-persistence lesson,
extended to beta so a reader can see WHAT beta produced a given
acceptance). ``--pcn-mode`` (choices mirror
``u15_protocol_backend.PCN_MODES``; default ``"segment-blocked"``, the
M7c-certified production config binding for M8 -- see the 2026-08-20
amendment in ``U15_PROTOCOL_BANDITS_PLAN.md``) and ``--pcn-steps`` (default
48) are threaded into BOTH GPN arms' backend construction identically (one
shared CLI value, not a per-arm setting) and recorded in every GPN record's
``config_json`` (``pcn_mode``, ``pcn_steps``). Each (arm, replicate)
trajectory gets its OWN fresh ``u15_protocol_backend.PcnBetaState``
(warm-started across rounds WITHIN that trajectory, never across
replicates, even though the compiled backend itself is reused across many
replicates by the worker) -- see ``run_gpn_arm``.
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

# Safe: u14_compare.py imports nothing JAX-touching at module scope (its own
# JAX-adjacent imports -- u11_exact_gpn_ucb_initial_design, gpn_deep_backend
# -- are deferred inside its run_worker, exactly like this file), so reusing
# its generic, grid-size-agnostic helpers here is safe pre-CUDA-pinning.
from u14_compare import (  # noqa: E402
    FIVE_STARTS,
    HYPERFIT_SEED_BASE,
    HYPERFIT_SEED_SPACING,
    enumerate_tasks,
    fit_type2_mle,
    parse_fixed_hypers_tokens,
    resolve_visible_gpu_ids,
    shard_tasks,
    single_gp_posterior,
)

# M13 additive (PB-BAT / U15_PROTOCOL_BANDITS_PLAN.md's M13 section): both
# modules below are safe to import here -- neither imports jax at module
# scope (``u15_protocol_bandits.py``'s own docstring establishes this for
# itself; ``u15_posterior_screen.py`` only imports argparse/json/.../numpy/
# ``u15_protocol_bandits`` at module scope, deferring jax to its own
# ``run_worker``) -- so reusing their PB-BAT teacher law and independent-
# learner layer-1-Cholesky construction here, rather than re-deriving them,
# does not compromise this module's own "orchestrator never imports jax"
# contract.
import u15_posterior_screen as screen  # noqa: E402
import u15_protocol_bandits as bandits  # noqa: E402

THIS_FILE = Path(__file__).resolve()
EXPERIMENT_ROOT = THIS_FILE.parents[1]
DEFAULT_GRID_SOURCE = (
    EXPERIMENT_ROOT
    / "results"
    / "u10_gpn_ucb_initial_design"
    / "u10_gpn_ucb_initial_design.json"
)
RUN_ROOT = EXPERIMENT_ROOT / "results" / "u15_comparison"

# ---------------------------------------------------------------------------
# Precommitted U15 constants (binding, U15_PROTOCOL_BANDITS_PLAN.md / task
# shared context). Mirrored locally (not imported from u15_protocol_backend,
# which imports jax at module scope) -- the worker asserts these match
# u15_protocol_backend's own constants after its deferred import, exactly as
# u14_compare.py asserts ``base.N_MAX == N_MAX``.
# ---------------------------------------------------------------------------
# M8 default library (4 protocols); kept as the module-level default for
# backward compatibility. M9's 8-protocol library (PB-A8/PB-IND8) carries
# its OWN n_protocols/n_l2_types per FAMILY_REGISTRY entry -- see
# family_n_protocols/family_n_candidates/family_n0 below, which every
# per-family code path now goes through instead of these bare constants.
N_PROTOCOLS = 4
GRID_SIZE_PER_PROTOCOL = 64
N_CANDIDATES = N_PROTOCOLS * GRID_SIZE_PER_PROTOCOL  # 256
N_MAX_U15 = 40  # must match u15_protocol_backend.N_MAX_U15
N0 = 4  # one initial observation per protocol (task shared context)
# M9 additive (U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-21 section): 8-protocol
# library, L2 types B,C,G,H (n_l2_types=4).
N_PROTOCOLS_M9 = 8
N_L2_TYPES_M9 = 4
N_CANDIDATES_M9 = N_PROTOCOLS_M9 * GRID_SIZE_PER_PROTOCOL  # 512
DEFAULT_TOTAL_OBSERVATIONS = 40
DEFAULT_PARTICLES = 16_384  # M7c-certified production particle count (both GPN arms)
RMSE_PROBE_ROUND = 16  # primary transfer-probe checkpoint (see module docstring)
# M10 additive endpoint checkpoints (U15_PROTOCOL_BANDITS_PLAN.md's M10
# "Endpoints" section): the posterior mean is snapshotted at every one of
# these rounds that falls within a trajectory's own [n0, total_observations]
# range (n0 varies by family: 4/8/16 through M9, 8 for PB-W16/PB-WIND16;
# total_observations is 40 through M9, 24 for M10) -- generic across every
# family, not just the M10 ones, since it is purely additive (a new npz key)
# and costs nothing extra to compute for the older families too. M11
# additive: 12 (U15_PROTOCOL_BANDITS_PLAN.md's M11 "Checkpoints {12, 16}"),
# reported alongside the n=16 primary for PB-L2W/PB-L2N/PB-L2W-IND/
# PB-L2N-IND (only present for a family whose [n0, total_observations]
# range covers it, exactly like every other entry here).
CHECKPOINT_ROUNDS: tuple[int, ...] = (12, 16, 20, 24, 32, 40)

# M13 additive (U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-28 "M13
# (preregistered)" section): warm-up batch size for families carrying the
# NEW ``"initial_condition_obs"`` mechanism (PB-BAT) -- the M13a screen's
# own ``BATCH_SIZE`` (u15_posterior_screen.py), mirrored here (not imported,
# same self-contained-constant convention as every other mirrored constant
# in this file) and asserted equal by run_worker. ADAPTIVE checkpoints
# {0,4,8,12} are offsets from n0 (ADAPTIVE observation counts), unlike
# CHECKPOINT_ROUNDS' ABSOLUTE observation counts -- see run_gpn_arm's
# ``adaptive_checkpoint_offsets`` parameter docstring for why the two
# schemes cannot be unified (M13's four conditions have different n0).
M13_WARMUP_BATCH_SIZE = 4
M13_ADAPTIVE_CHECKPOINT_OFFSETS: tuple[int, ...] = (0, 4, 8, 12)

# M7b/M7c pCN rejuvenation kernel choices (mirrors
# u15_protocol_backend.PCN_MODES/PCN_SEGMENT_LENGTH; not imported here since
# that module imports jax at module scope -- the worker asserts these agree
# with u15_protocol_backend's own copies after its deferred import, exactly
# as the other mirrored constants below already do). Binding M7c-certified
# production config (U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-20 amendment,
# task shared context): pcn_mode="segment-blocked", pcn_steps=48, ESS trigger
# 0.65, no forced every-round rejuvenation -- "segment-blocked" is therefore
# this driver's default, shared by BOTH GPN arms.
PCN_MODES = ("fixed", "adaptive", "adaptive-blocked", "segment", "segment-blocked")
PCN_SEGMENT_LENGTH = 8
DEFAULT_PCN_MODE = "segment-blocked"

SEED_BASE = 41_000_000
FAMILY_INDEX_SEED_SPACING = 100_000

# Precommitted operation-type-library hypers (task shared context): every
# type shares amplitude 0.70; layer-1 types (A, D) use lengthscale 1.0 on the
# fixed warped grid; layer-2 types (B, C) and the terminal type R use 0.50.
AMPLITUDE = 0.70
LAYER1_LENGTHSCALE = 1.0
LAYER2_LENGTHSCALE = 0.50
TERMINAL_LENGTHSCALE = 0.50

GPN_ARM_NAMES: tuple[str, ...] = ("shared_gpn", "indep_gpn")
CPU_ARM_NAMES: tuple[str, ...] = ("indep_single", "random")
ALL_ARMS: tuple[str, ...] = (*GPN_ARM_NAMES, *CPU_ARM_NAMES)
# Arms with an actual posterior mean over the 256 joint points -- these are
# the only arms that get the additive "mean_probe_n16" field (see module
# docstring). "random" has no model and is deliberately excluded.
ARMS_WITH_POSTERIOR_MEAN: tuple[str, ...] = ("shared_gpn", "indep_gpn", "indep_single")

DEFAULT_AVAILABLE_GPUS = 8
# Same project-wide safety-ceiling convention as u13/u14 (not yet
# micro-benchmarked specifically for the 384-/512-dim U15 whitened states --
# M7's job -- so this is a coarse precaution, not a measured bound).
MAX_SAFE_LOCAL_PARTICLES = 150_000

FAMILY_REGISTRY: dict[str, dict[str, Any]] = {
    "PB-A": {
        "family_index": 101,
        "teacher_kind": "shared",
        "n_protocols": 4,
        "n_l2_types": 2,
        "expectation": (
            "shared library teacher (one draw of f_A,f_D,f_B,f_C,f_R composed "
            "into all four protocols) -- preregistered expectation: shared_gpn "
            "beats indep_single (main claim) AND indep_gpn (isolates transfer)"
        ),
    },
    "PB-IND": {
        "family_index": 102,
        "teacher_kind": "independent_types",
        "n_protocols": 4,
        "expectation": (
            "same depth-3 architecture but every protocol gets independent "
            "type draws (no sharing in the truth) -- preregistered "
            "expectation: indep_gpn wins or ties vs shared_gpn (sharing must "
            "not fabricate gains); both GPN learners beat indep_single"
        ),
    },
    "PB-B": {
        "family_index": 103,
        "teacher_kind": "single_layer",
        "n_protocols": 4,
        "expectation": (
            "four independent single-layer RBF draws, one per protocol -- "
            "preregistered expectation: indep_single wins or ties vs everything"
        ),
    },
    # M9 additive (U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-21 section):
    # 8-protocol library. teacher_kind "shared8"/"independent_types8" are
    # DISTINCT from "shared"/"independent_types" (not reused with a
    # different n_protocols) because the M9 protocol order is L2-major
    # (P1=B.A,P2=B.D,...), a DIFFERENT convention from M8's L1-major order
    # (P1=B.A,P2=C.A,...) -- see draw_pb_a8_teacher's docstring.
    "PB-A8": {
        "family_index": 104,
        "teacher_kind": "shared8",
        "n_protocols": 8,
        "n_l2_types": 4,
        "expectation": (
            "M9 shared library teacher (one draw of f_A,f_D,f_B,f_C,f_G,f_H,"
            "f_R composed into all eight protocols) -- preregistered "
            "expectation (n=16 primary): shared_gpn's early-gap vs "
            "indep_single exceeds M8's -0.038 (W1); possible first-time win "
            "vs indep_gpn (W3) -- see the M9 section's preregistered outcome "
            "scenarios"
        ),
    },
    "PB-IND8": {
        "family_index": 105,
        "teacher_kind": "independent_types8",
        "n_protocols": 8,
        "expectation": (
            "M9 no-sharing control: every one of the 8 protocols gets "
            "independent type draws -- preregistered expectation: indep_gpn "
            "wins or ties vs shared_gpn; sharing-cost finding if shared loses "
            "to indep_gpn (reportable per the M9 section)"
        ),
    },
    # M10 additive (U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-22 "wide layer-1
    # sharing" section): 16-protocol library, L1 types A,B, L2 types
    # C1..C8 (n_l2_types=8), L1-MAJOR protocol order (a DIFFERENT
    # convention from M9's L2-major order -- see draw_pb_w16_teacher's
    # docstring). PARTIAL initial design: only the even-indexed 8
    # protocols (0,2,...,14) get an initial observation --
    # "initial_protocols" overrides family_n0's default (= all protocols).
    "PB-W16": {
        "family_index": 106,
        "teacher_kind": "shared16",
        "n_protocols": 16,
        "n_l2_types": 8,
        "protocol_order": "l1_major",
        "initial_protocols": list(range(0, 16, 2)),
        "expectation": (
            "M10 shared library teacher (one draw of f_A,f_B,f_C1..f_C8,f_R "
            "composed into all sixteen protocols, 8 of which receive no "
            "initial observation) -- preregistered expectation (S1): "
            "shared_gpn beats indep_gpn in Primary-B, largest margin on the "
            "8 protocols with zero initial observations"
        ),
    },
    "PB-WIND16": {
        "family_index": 107,
        "teacher_kind": "independent_types16",
        "n_protocols": 16,
        "n_l2_types": 8,
        "protocol_order": "l1_major",
        "initial_protocols": list(range(0, 16, 2)),
        "expectation": (
            "M10 no-sharing control: every one of the 16 protocols gets "
            "independent type draws -- preregistered expectation: indep_gpn "
            "wins or ties vs shared_gpn (control for the sharing claim)"
        ),
    },
    # M11 additive (U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-22 "widening
    # LAYER-2 sharing" section): 8-protocol libraries at fixed joint space
    # (8x64=512) contrasting layer-2 sharing width. "n_l1_types"/
    # "n_l2_types"/"protocol_order" are set EXPLICITLY on every M11 entry
    # (including the IND controls, which share the SAME architecture as
    # their paired real family so shared_gpn gets a size- and order-matched
    # backend when run against them as a mismatched-teacher robustness
    # check) -- unlike the pre-M11 families, these are NOT derivable from
    # n_protocols alone (PB-L2W and PB-L2N both have n_protocols=8 but
    # different (n_l1_types, n_l2_types) splits, and PB-L2N's n_l2_types=4
    # collides with PB-A8's own n_l2_types=4 at a DIFFERENT protocol_order --
    # see family_n_l1_types/family_n_l2_types/family_protocol_order below).
    "PB-L2W": {
        "family_index": 108,
        "teacher_kind": "shared_l2w",
        "n_protocols": 8,
        "n_l1_types": 4,
        "n_l2_types": 2,
        "protocol_order": "l1_major",
        "initial_protocols": [0, 2, 4, 6],
        "expectation": (
            "M11 wide layer-2-sharing teacher (n_l1_types=4, n_l2_types=2: "
            "each layer-2 type shared by 4 protocols) -- preregistered "
            "expectation: the DiD contrast vs PB-L2N is negative (widening "
            "layer-2 sharing strengthens the mechanism, V1/V2)"
        ),
    },
    "PB-L2N": {
        "family_index": 109,
        "teacher_kind": "shared_l2n",
        "n_protocols": 8,
        "n_l1_types": 2,
        "n_l2_types": 4,
        "protocol_order": "l1_major",
        "initial_protocols": [0, 2, 4, 6],
        "expectation": (
            "M11 narrow layer-2-sharing teacher (n_l1_types=2, n_l2_types=4: "
            "reproduces M9's structure, each layer-2 type shared by 2 "
            "protocols) -- the M11 baseline arm of the within-experiment "
            "contrast"
        ),
    },
    "PB-L2W-IND": {
        "family_index": 110,
        "teacher_kind": "independent_types8",
        "n_protocols": 8,
        "n_l1_types": 4,
        "n_l2_types": 2,
        "protocol_order": "l1_major",
        "initial_protocols": [0, 2, 4, 6],
        "expectation": (
            "M11 no-sharing control matched to PB-L2W's architecture -- "
            "preregistered expectation: indep_gpn wins or ties vs shared_gpn"
        ),
    },
    "PB-L2N-IND": {
        "family_index": 111,
        "teacher_kind": "independent_types8",
        "n_protocols": 8,
        "n_l1_types": 2,
        "n_l2_types": 4,
        "protocol_order": "l1_major",
        "initial_protocols": [0, 2, 4, 6],
        "expectation": (
            "M11 no-sharing control matched to PB-L2N's architecture -- "
            "preregistered expectation: indep_gpn wins or ties vs shared_gpn"
        ),
    },
    # M12 additive (U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-22 "M12:
    # cross-depth warm-up" section): mixed-depth library -- SIMPLE protocols
    # 0-3 (depth 2, R.A_i) and TARGET protocols 4-7 (depth 4, R.C.B.A_i).
    # "n_l2_types"=1/"n_l3_types"=1 select SharedProtocolGpnBackend's
    # mixed_depth construction path (ONE shared B type, ONE shared C type,
    # not "n_l2_types" independent layer-2 types as in every other family).
    # "protocol_depths" is indep_gpn's OWN per-protocol depth list (depth 2
    # for the 4 simple protocols, depth 4 for the 4 target protocols) --
    # read by family_protocol_depths below, passed straight through to
    # IndependentProtocolGpnBackend's own "protocol_depths" keyword. The
    # initial design is the MANIPULATION (a driver flag, --initial-condition
    # warm|direct), not a fixed registry set -- see
    # "initial_condition_protocols"/"initial_points_per_protocol".
    "PB-D24": {
        "family_index": 112,
        "teacher_kind": "shared_d24",
        "n_protocols": 8,
        "n_l1_types": 4,
        "n_l2_types": 1,
        "n_l3_types": 1,
        "protocol_depths": (2, 2, 2, 2, 4, 4, 4, 4),
        "initial_points_per_protocol": 2,
        "initial_condition_protocols": {"warm": [0, 1, 2, 3], "direct": [4, 5, 6, 7]},
        "fit_protocol_index": 4,
        "expectation": (
            "M12 cross-depth warm-up: does an initial design on the cheap "
            "SIMPLE protocols (condition W) transfer to the expensive TARGET "
            "protocols through the shared A types, versus an equal-size "
            "initial design placed directly on the targets (condition D)? "
            "Decisive statistic: [W-D]_shared_gpn - [W-D]_indep_gpn on the "
            "target-set profiling regret; negative means the warm-up buys "
            "the shared learner something indep_gpn cannot get."
        ),
    },
    # M13 additive (U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-28 "M13
    # (preregistered)" section, PB-BAT / "coverage battery" -- family_index
    # 114, the SAME family the M13a screen already validated for both
    # learners at ``results/u15_posterior_screen/m13a_screen_production/
    # battery24``). 10 protocols: targets 0-3 = R.C.B.A_i (depth 4), simple
    # S_1..S_4 = protocols 4-7 (depth 2), S_B = 8, S_C = 9 (depth 2, private
    # ramp copies evaluated at the KNOWN ``u15_protocol_bandits.RAMP_W_LIB_B``
    # -- n_l3_types=3 selects ``SharedProtocolGpnBackend``'s LIB-B
    # construction path; "protocol_depths" is ``indep_gpn``'s own per-
    # protocol depth list, matching ``u15_posterior_screen.
    # independent_learner_config("PB-BAT", ...)``'s ``(4,4,4,4,2,2,2,2,2,2)``
    # exactly). "indep_layer1_ramp_override": True additionally tells
    # ``build_indep_protocol_layer1_cholesky`` below to give protocols 8/9
    # (S_B/S_C) their OWN first-layer Cholesky (the ramp-grid RBF factor),
    # reusing ``u15_posterior_screen.independent_learner_config`` verbatim
    # rather than re-deriving it -- see that function's own docstring.
    #
    # "initial_condition_obs" (NEW, M13-additive mechanism -- a family may
    # carry this INSTEAD OF/alongside "initial_condition_protocols": an
    # explicit condition-name -> flat-candidate-index-list mapping, read by
    # family_initial_condition_obs below) replaces the grid-derived initial
    # design entirely for a family that sets it: "none" (no initial obs),
    # "battery" (the M13a screen's battery24 cell -- protocols 4..9 each at
    # grid positions {10,26,42,58}, IN THAT ORDER -- 24 obs), "direct8"
    # (targets 0-3 at {21,43}, 8 obs), "direct16" (targets 0-3 at
    # {10,26,42,58}, 16 obs). "acquisition_protocols": [0,1,2,3] (NEW,
    # M13-additive) restricts BOTH the UCB argmax and the random arm's
    # uniform sampling to the target protocols during the ADAPTIVE phase,
    # and gates the additive target-restricted regret/posterior-snapshot/
    # observation-log recording in run_gpn_arm/run_random_arm/
    # run_replicate_all_arms below.
    "PB-BAT": {
        "family_index": 114,
        "teacher_kind": "battery",
        "n_protocols": 10,
        "n_l1_types": 4,
        "n_l2_types": 1,
        "n_l3_types": 3,
        "protocol_depths": (4, 4, 4, 4, 2, 2, 2, 2, 2, 2),
        "indep_layer1_ramp_override": True,
        "initial_condition_obs": {
            "none": [],
            "battery": [
                p * GRID_SIZE_PER_PROTOCOL + x
                for p in (4, 5, 6, 7, 8, 9)
                for x in (10, 26, 42, 58)
            ],
            "direct8": [
                p * GRID_SIZE_PER_PROTOCOL + x for p in (0, 1, 2, 3) for x in (21, 43)
            ],
            "direct16": [
                p * GRID_SIZE_PER_PROTOCOL + x
                for p in (0, 1, 2, 3)
                for x in (10, 26, 42, 58)
            ],
        },
        "acquisition_protocols": [0, 1, 2, 3],
        "fit_protocol_index": 0,
        "expectation": (
            "M13 preregistered exchange-rate experiment: does the battery24 "
            "warm-up (24 cheap obs on the simple+ramp protocols) convert to "
            "decisions on the target protocols, restricted to a 12-round "
            "adaptive UCB phase over targets 0-3 only? Primary endpoint: "
            "paired mean difference of target-set profiling regret, "
            "shared_gpn CB minus C0, at adaptive n=12; DiD against "
            "indep_gpn isolates the sharing-specific effect."
        ),
    },
}


def family_n_protocols(entry: dict[str, Any]) -> int:
    return int(entry["n_protocols"])


def family_n_candidates(entry: dict[str, Any]) -> int:
    return family_n_protocols(entry) * GRID_SIZE_PER_PROTOCOL


def family_initial_protocols(entry: dict[str, Any], condition: str | None = None) -> list[int]:
    """Protocol indices that receive an initial observation.
    Defaults to ALL protocols (M8/M9 precommitment) unless the registry
    entry overrides it via ``"initial_protocols"`` (M10's PARTIAL initial
    design: only the even-indexed 8 of 16 protocols, PB-W16/PB-WIND16).

    M12 additive: a family may instead carry ``"initial_condition_protocols"``
    -- a ``{"warm": [...], "direct": [...]}`` mapping (PB-D24) -- in which
    case ``condition`` (the driver's ``--initial-condition`` flag) selects
    the protocol SET; both sets get the SAME grid positions
    (``family_initial_points_per_protocol`` per protocol), which is what
    makes warm vs. direct a PAIRED comparison at a given replicate index."""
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
    ``"initial_points_per_protocol"`` -- PB-D24 uses 2)."""
    return int(entry.get("initial_points_per_protocol", 1))


def family_initial_condition_obs(entry: dict[str, Any], condition: str | None = None) -> list[int]:
    """M13 additive mechanism: an explicit condition-name -> flat-candidate-
    index-list mapping (``entry["initial_condition_obs"]``, PB-BAT), used
    INSTEAD OF ``family_initial_protocols``/``family_initial_points_per_protocol``'s
    grid-derived initial design -- the caller (``family_n0``,
    ``run_replicate_all_arms``) checks ``"initial_condition_obs" in entry``
    first and takes this path when present, exactly as
    ``family_initial_protocols`` already does for the OLDER
    ``"initial_condition_protocols"`` mechanism (M12's PB-D24) -- the two
    mechanisms are mutually exclusive per family, never combined."""
    if condition is None:
        raise ValueError(
            "this family requires --initial-condition (its "
            "'initial_condition_obs' registry entry has no single default "
            "observation set)"
        )
    return [int(i) for i in entry["initial_condition_obs"][condition]]


def family_acquisition_protocols(entry: dict[str, Any]) -> list[int] | None:
    """M13 additive: the protocol subset UCB acquisition (and the random
    arm's uniform sampling) is RESTRICTED to during the adaptive phase --
    ``None`` (every pre-M13 family) means unrestricted (every unobserved
    candidate in the whole joint space, the M8-M12 precommitment)."""
    protocols = entry.get("acquisition_protocols")
    return [int(p) for p in protocols] if protocols is not None else None


def family_n0(entry: dict[str, Any], condition: str | None = None) -> int:
    """Initial design size. M13 additive: a family carrying
    ``"initial_condition_obs"`` (PB-BAT) gets its n0 from the length of that
    explicit observation list instead. Otherwise:
    ``family_initial_points_per_protocol(entry)`` points on each protocol in
    ``family_initial_protocols(entry, condition)`` -- exactly
    ``family_n_protocols`` (full initial design) through M9, 8 (partial) for
    M10's PB-W16/PB-WIND16, and 8 (4 protocols x 2 points) for M12's PB-D24
    in either condition."""
    if "initial_condition_obs" in entry:
        return len(family_initial_condition_obs(entry, condition))
    return len(family_initial_protocols(entry, condition)) * family_initial_points_per_protocol(
        entry
    )


def family_condition_names(entry: dict[str, Any]) -> list[str] | None:
    """M13 additive: the set of valid ``--initial-condition`` values for this
    family, from WHICHEVER of the two mechanisms it carries
    (``"initial_condition_obs"`` -- PB-BAT -- or the older
    ``"initial_condition_protocols"`` -- PB-D24); ``None`` for every family
    with neither (no ``--initial-condition`` flag applies)."""
    if "initial_condition_obs" in entry:
        return sorted(entry["initial_condition_obs"])
    if "initial_condition_protocols" in entry:
        return sorted(entry["initial_condition_protocols"])
    return None


def family_n_l3_types(entry: dict[str, Any]) -> int:
    """The ``SharedProtocolGpnBackend`` size (``n_l3_types``) that MATCHES
    this family's own architecture -- reads the registry's explicit
    ``"n_l3_types"`` when present (M12's PB-D24, which sets it to 1 to
    select the mixed_depth construction path), else 0 (every pre-M12
    family)."""
    return int(entry.get("n_l3_types", 0))


def family_protocol_depths(entry: dict[str, Any]) -> tuple[int, ...] | None:
    """The ``IndependentProtocolGpnBackend`` per-protocol depth list that
    MATCHES this family's own architecture -- reads the registry's explicit
    ``"protocol_depths"`` when present (M12's PB-D24: depth 2 for the 4
    simple protocols, depth 4 for the 4 target protocols), else ``None``
    (every pre-M12 family: uniform depth 3, ``IndependentProtocolGpnBackend``'s
    own default)."""
    depths = entry.get("protocol_depths")
    return tuple(int(d) for d in depths) if depths is not None else None


def family_indep_layer1_ramp_override(entry: dict[str, Any]) -> bool:
    """M13 additive: ``True`` iff this family's ``indep_gpn`` counterpart
    needs a PER-PROTOCOL override of the first whitened-layer Cholesky
    factor (PB-BAT's two ramp protocols S_B/S_C, evaluated at the known
    ``RAMP_W_LIB_B`` rather than the grid) -- read by
    ``build_indep_protocol_layer1_cholesky`` below, which defers to
    ``u15_posterior_screen.independent_learner_config`` for the actual
    construction rather than re-deriving it."""
    return bool(entry.get("indep_layer1_ramp_override", False))


def build_indep_protocol_layer1_cholesky(
    family: str,
    entry: dict[str, Any],
    base_module: Any,
    warped_x: np.ndarray,
    library_spec: Any,
    kernel_jitter: float,
) -> tuple[Any, ...] | None:
    """M13 additive: the ``IndependentProtocolGpnBackend`` constructor's
    ``protocol_layer1_cholesky`` override for families whose registry entry
    sets ``"indep_layer1_ramp_override"`` (PB-BAT) -- ``None`` for every
    other family (byte-identical to every pre-M13 caller, which never passes
    this keyword). Reuses
    ``u15_posterior_screen.independent_learner_config(family, ...)`` VERBATIM
    (the exact construction the M13a screen already validated), discarding
    its ``n_protocols``/``protocol_depths`` return values (already available
    here via ``family_n_protocols``/``family_protocol_depths``, which the
    caller uses to build the SAME per-protocol depths this function's
    Cholesky tuple must line up with -- ``independent_learner_config`` is the
    single source of truth for both, called ONCE per distinct backend key by
    ``run_worker``, not duplicated). ``library_spec`` here is the REAL
    ``u15_protocol_backend.ProtocolLibrarySpec`` instance (this function is
    only ever called from ``run_worker``, after jax is already imported --
    unlike ``_LocalLibrarySpec``, used only for teacher draws which must stay
    callable before that import)."""
    if not family_indep_layer1_ramp_override(entry):
        return None
    _n_protocols, _protocol_depths, chols = screen.independent_learner_config(
        family, base_module, warped_x, library_spec, kernel_jitter
    )
    return chols


def family_fit_protocol_index(entry: dict[str, Any]) -> int:
    """The protocol whose marginal ``indep_single``'s fixed hypers are fit
    on (``u15_fit_single_gp_hypers.py``) -- reads the registry's explicit
    ``"fit_protocol_index"`` when present (M12's PB-D24 uses 4, a TARGET
    protocol, since the M12 endpoints are analysis-restricted to the target
    set), else 0 (P1, every pre-M12 family, where every protocol's marginal
    is exchangeable by construction)."""
    return int(entry.get("fit_protocol_index", 0))


def family_n_l1_types(entry: dict[str, Any]) -> int:
    """The ``SharedProtocolGpnBackend`` size (``n_l1_types``) that MATCHES
    this family's own architecture -- reads the registry's explicit
    ``"n_l1_types"`` when present (every M11 family sets it, on both the
    real and IND-control entries), else 2 (every pre-M11 family, where L1
    types are always exactly {A, D})."""
    return int(entry.get("n_l1_types", 2))


def family_n_l2_types(entry: dict[str, Any]) -> int:
    """The ``SharedProtocolGpnBackend`` size (``n_l2_types``) that MATCHES
    this family's own architecture. Reads the registry's explicit
    ``"n_l2_types"`` when present; else derives ``n_protocols //
    family_n_l1_types(entry)`` (pre-M11 fallback for families that never
    set it explicitly -- PB-IND/PB-B/PB-IND8/PB-WIND16 -- where L1 types
    are always exactly {A, D}, 2 types). The ``shared_gpn`` arm is run
    against every family, including the no-sharing controls, as a
    mismatched-teacher robustness test, and needs an architecture-matched
    backend for those too, not just the families whose teacher happens to
    share structure. M11 note: since PB-L2W/PB-L2N/PB-L2W-IND/PB-L2N-IND
    all set "n_l2_types" explicitly (their n_protocols=8 does not
    determine n_l2_types uniquely, unlike every earlier family), the
    fallback path below is never exercised for them.
    """
    if "n_l2_types" in entry:
        return int(entry["n_l2_types"])
    n_protocols = family_n_protocols(entry)
    n_l1_types = family_n_l1_types(entry)
    if n_protocols % n_l1_types != 0:
        raise ValueError(
            f"n_protocols={n_protocols} is not divisible by "
            f"n_l1_types={n_l1_types}; cannot derive n_l2_types"
        )
    return n_protocols // n_l1_types


def family_protocol_order(entry: dict[str, Any]) -> str:
    """The ``SharedProtocolGpnBackend``/teacher protocol-order convention
    for this family: reads the registry's explicit ``"protocol_order"``
    when present (every M10/M11 family sets it), else the pre-M10 default
    ``"l2_major"`` (PB-A/PB-IND/PB-B/PB-A8/PB-IND8, where the
    n_l2_types==2 fast path ignores this argument entirely anyway)."""
    return str(entry.get("protocol_order", "l2_major"))


_KNOWN_TEACHER_KINDS = (
    "shared", "independent_types", "single_layer", "shared8", "independent_types8",
    "shared16", "independent_types16", "shared_l2w", "shared_l2n", "shared_d24", "battery",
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
        if entry["teacher_kind"] not in _KNOWN_TEACHER_KINDS:
            raise ValueError(f"{family}: unknown teacher_kind {entry['teacher_kind']!r}")


_validate_family_registry(FAMILY_REGISTRY)


# ---------------------------------------------------------------------------
# Teacher draws (shared by this driver and u15_fit_single_gp_hypers.py).
# ``base_module`` is u11_exact_gpn_ucb_initial_design, deferred-imported by
# the caller (worker or hyper-fit script) so this module itself never
# imports jax.
# ---------------------------------------------------------------------------


def draw_pb_a_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    kernel_jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    """PB-A (family_index 101): the shared-library teacher.

    Mirrors ``u15_protocol_backend.pushforward_shared_h``'s construction
    EXACTLY (same induced-point concatenation order, same protocol order for
    the terminal draw) so the matched shared learner's induced prior over
    the 256 joint points equals this teacher's law, including cross-protocol
    covariances -- the load-bearing property verified by the backend's own
    prior-predictive self-test.
    """
    rng = np.random.default_rng(teacher_seed)
    G = int(warped_x.shape[0])
    k1 = base_module.rbf_covariance(warped_x, AMPLITUDE, LAYER1_LENGTHSCALE)
    l1, _ = base_module.stable_cholesky(k1, kernel_jitter)
    f_a = l1 @ rng.normal(size=G)
    f_d = l1 @ rng.normal(size=G)
    induced_ad = np.concatenate([f_a, f_d])  # A block first, 2G
    k2 = base_module.rbf_covariance(induced_ad, AMPLITUDE, LAYER2_LENGTHSCALE)
    l2, _ = base_module.stable_cholesky(k2, kernel_jitter)
    f_b = l2 @ rng.normal(size=2 * G)  # B(A(x)), B(D(x))
    f_c = l2 @ rng.normal(size=2 * G)  # C(A(x)), C(D(x)) -- same induced points/K2
    # Protocol order P1=R.B.A, P2=R.C.A, P3=R.B.D, P4=R.C.D.
    joint_penultimate = np.concatenate([f_b[:G], f_c[:G], f_b[G:], f_c[G:]])
    k_r = base_module.rbf_covariance(joint_penultimate, AMPLITUDE, TERMINAL_LENGTHSCALE)
    l_r, _ = base_module.stable_cholesky(k_r, kernel_jitter)
    truth = l_r @ rng.normal(size=N_PROTOCOLS * G)
    noise = np.random.default_rng(noise_seed).normal(
        scale=noise_std, size=(N_PROTOCOLS, G)
    ).reshape(-1)
    return truth, noise


def draw_pb_ind_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    kernel_jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    """PB-IND (family_index 102): identical per-layer recipe, zero sharing.

    Every protocol draws its OWN independent layer1/layer2/terminal
    function -- protocol order P1..P4, within-protocol order layer1, layer2,
    terminal (12 draws total: 8 hidden + 4 terminal). The (fixed) layer-1
    covariance/cholesky is the same matrix every protocol conditions on
    (same warped grid, same hypers) -- only the ``rng.normal`` draw differs
    per protocol, computed once and reused for efficiency exactly as
    ``IndependentProtocolGpnBackend`` reuses one ``layer1_cholesky`` for all
    four protocols.
    """
    rng = np.random.default_rng(teacher_seed)
    G = int(warped_x.shape[0])
    k1 = base_module.rbf_covariance(warped_x, AMPLITUDE, LAYER1_LENGTHSCALE)
    l1, _ = base_module.stable_cholesky(k1, kernel_jitter)
    truth = np.zeros(N_PROTOCOLS * G, dtype=np.float64)
    for p in range(N_PROTOCOLS):
        f_layer1 = l1 @ rng.normal(size=G)
        k2 = base_module.rbf_covariance(f_layer1, AMPLITUDE, LAYER2_LENGTHSCALE)
        l2, _ = base_module.stable_cholesky(k2, kernel_jitter)
        f_layer2 = l2 @ rng.normal(size=G)
        k_r = base_module.rbf_covariance(f_layer2, AMPLITUDE, TERMINAL_LENGTHSCALE)
        l_r, _ = base_module.stable_cholesky(k_r, kernel_jitter)
        truth[p * G : (p + 1) * G] = l_r @ rng.normal(size=G)
    noise = np.random.default_rng(noise_seed).normal(
        scale=noise_std, size=(N_PROTOCOLS, G)
    ).reshape(-1)
    return truth, noise


def draw_pb_b_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    kernel_jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    """PB-B (family_index 103): four independent single-layer RBF draws."""
    rng = np.random.default_rng(teacher_seed)
    G = int(warped_x.shape[0])
    k = base_module.rbf_covariance(warped_x, AMPLITUDE, TERMINAL_LENGTHSCALE)
    l, _ = base_module.stable_cholesky(k, kernel_jitter)
    truth = np.zeros(N_PROTOCOLS * G, dtype=np.float64)
    for p in range(N_PROTOCOLS):
        truth[p * G : (p + 1) * G] = l @ rng.normal(size=G)
    noise = np.random.default_rng(noise_seed).normal(
        scale=noise_std, size=(N_PROTOCOLS, G)
    ).reshape(-1)
    return truth, noise


# ---------------------------------------------------------------------------
# M9 additive teacher draws (U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-21
# section): 8-protocol library, L2 types B, C, G, H, protocol order
# L2-major (P1=B.A, P2=B.D, P3=C.A, P4=C.D, P5=G.A, P6=G.D, P7=H.A, P8=H.D),
# matching u15_protocol_backend.pushforward_shared_h_general EXACTLY --
# mirrors draw_pba8_teacher/draw_pbind8_teacher in u15_protocol_bandits.py
# (duplicated rather than imported, same self-contained-module convention
# as draw_pb_a_teacher/draw_pb_ind_teacher/draw_pb_b_teacher above).
# ---------------------------------------------------------------------------

_M9_L2_TYPE_NAMES = ("B", "C", "G", "H")


def draw_pb_a8_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    kernel_jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    """PB-A8 (family_index 104): the M9 shared-library teacher.

    ONE ``rng`` stream, EXACT order: f_A(64), f_D(64), f_B(128 @
    [h_A,h_D]), f_C(128), f_G(128), f_H(128), f_R(512 @ the L2-major
    protocol-ordered penultimate outputs)."""
    rng = np.random.default_rng(teacher_seed)
    G = int(warped_x.shape[0])
    k1 = base_module.rbf_covariance(warped_x, AMPLITUDE, LAYER1_LENGTHSCALE)
    l1, _ = base_module.stable_cholesky(k1, kernel_jitter)
    f_a = l1 @ rng.normal(size=G)
    f_d = l1 @ rng.normal(size=G)
    induced_ad = np.concatenate([f_a, f_d])  # A block first, 2G
    k2 = base_module.rbf_covariance(induced_ad, AMPLITUDE, LAYER2_LENGTHSCALE)
    parts = []
    for _name in _M9_L2_TYPE_NAMES:
        l2, _ = base_module.stable_cholesky(k2, kernel_jitter)
        f_l2 = l2 @ rng.normal(size=2 * G)
        parts.append(f_l2[:G])
        parts.append(f_l2[G:])
    # Protocol order P1..P8 = L2-major [B.A,B.D,C.A,C.D,G.A,G.D,H.A,H.D].
    joint_penultimate = np.concatenate(parts)
    k_r = base_module.rbf_covariance(joint_penultimate, AMPLITUDE, TERMINAL_LENGTHSCALE)
    l_r, _ = base_module.stable_cholesky(k_r, kernel_jitter)
    truth = l_r @ rng.normal(size=N_PROTOCOLS_M9 * G)
    noise = np.random.default_rng(noise_seed).normal(
        scale=noise_std, size=(N_PROTOCOLS_M9, G)
    ).reshape(-1)
    return truth, noise


def draw_pb_ind8_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    kernel_jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    """PB-IND8 (family_index 105): identical per-layer recipe, zero sharing,
    8 protocols. Every protocol draws its OWN independent
    layer1/layer2/terminal function -- protocol order P1..P8, within-protocol
    order layer1, layer2, terminal."""
    rng = np.random.default_rng(teacher_seed)
    G = int(warped_x.shape[0])
    k1 = base_module.rbf_covariance(warped_x, AMPLITUDE, LAYER1_LENGTHSCALE)
    l1, _ = base_module.stable_cholesky(k1, kernel_jitter)
    truth = np.zeros(N_PROTOCOLS_M9 * G, dtype=np.float64)
    for p in range(N_PROTOCOLS_M9):
        f_layer1 = l1 @ rng.normal(size=G)
        k2 = base_module.rbf_covariance(f_layer1, AMPLITUDE, LAYER2_LENGTHSCALE)
        l2, _ = base_module.stable_cholesky(k2, kernel_jitter)
        f_layer2 = l2 @ rng.normal(size=G)
        k_r = base_module.rbf_covariance(f_layer2, AMPLITUDE, TERMINAL_LENGTHSCALE)
        l_r, _ = base_module.stable_cholesky(k_r, kernel_jitter)
        truth[p * G : (p + 1) * G] = l_r @ rng.normal(size=G)
    noise = np.random.default_rng(noise_seed).normal(
        scale=noise_std, size=(N_PROTOCOLS_M9, G)
    ).reshape(-1)
    return truth, noise


# ---------------------------------------------------------------------------
# M10 additive teacher draws (U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-22 "M10:
# wide layer-1 sharing" section): 16-protocol library, L1 types A, B; L2
# types C1..C8; protocol order L1-MAJOR (p = i*8 + (j-1), i=0->A, i=1->B --
# P0=C1.A,...,P7=C8.A, P8=C1.B,...,P15=C8.B), matching
# u15_protocol_backend.pushforward_shared_h_general's protocol_order=
# "l1_major" EXACTLY -- a DIFFERENT convention from M9's L2-major order
# above. Mirrors draw_pbw16_teacher/draw_pbwind16_teacher in
# u15_protocol_bandits.py (duplicated, same self-contained-module
# convention as every other teacher draw here). Per the MANDATORY
# shared-Cholesky-reuse cost control, the layer-2 covariance is factorised
# ONCE and reused for all 8 types (see draw_pb_w16_teacher's docstring) --
# this changes nothing about the RNG stream or numeric values versus
# factorising 8 numerically-identical copies, only the factorisation cost.
# ---------------------------------------------------------------------------

N_PROTOCOLS_M10 = 16
N_L2_TYPES_M10 = 8
N_CANDIDATES_M10 = N_PROTOCOLS_M10 * GRID_SIZE_PER_PROTOCOL  # 1024
_M10_L2_TYPE_NAMES = tuple(f"C{j}" for j in range(1, N_L2_TYPES_M10 + 1))


# ---------------------------------------------------------------------------
# M11 additive teacher draws (U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-22
# "widening LAYER-2 sharing" section): 8-protocol libraries at fixed joint
# space (8x64=512), arbitrary (n_l1_types, n_l2_types), l1-major protocol
# order p = i*n_l2_types + j -- generalises draw_pb_w16_teacher's recipe
# (the n_l1_types=2, n_l2_types=8 special case) to arbitrary n_l1_types.
# PB-L2W-IND/PB-L2N-IND reuse "independent_types8" verbatim (architecture is
# irrelevant to an independent-draw teacher).
# ---------------------------------------------------------------------------


def draw_shared_l1l2_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    kernel_jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
    n_l1_types: int,
    n_l2_types: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Shared-library teacher for arbitrary ``(n_l1_types, n_l2_types)`` at
    the l1-major protocol order (p = i*n_l2_types + j). Mirrors
    ``draw_pb_w16_teacher``'s algebra, generalised from n_l1_types=2 to
    arbitrary n_l1_types -- see
    ``u15_protocol_bandits.draw_shared_l1l2_teacher``'s docstring for the
    exact RNG-order contract."""
    rng = np.random.default_rng(teacher_seed)
    G = int(warped_x.shape[0])
    n_protocols = n_l1_types * n_l2_types
    k1 = base_module.rbf_covariance(warped_x, AMPLITUDE, LAYER1_LENGTHSCALE)
    l1, _ = base_module.stable_cholesky(k1, kernel_jitter)
    layer1_outputs = [l1 @ rng.normal(size=G) for _ in range(n_l1_types)]
    induced = np.concatenate(layer1_outputs)  # layer-1-index-major, n_l1_types*G
    k2 = base_module.rbf_covariance(induced, AMPLITUDE, LAYER2_LENGTHSCALE)
    l2, _ = base_module.stable_cholesky(k2, kernel_jitter)  # shared-chol reuse
    blocks_by_i: list[list[np.ndarray]] = [[] for _ in range(n_l1_types)]
    for _ in range(n_l2_types):
        f_l2 = l2 @ rng.normal(size=n_l1_types * G)
        for i in range(n_l1_types):
            blocks_by_i[i].append(f_l2[i * G : (i + 1) * G])
    joint_penultimate = np.concatenate([block for i_blocks in blocks_by_i for block in i_blocks])
    k_r = base_module.rbf_covariance(joint_penultimate, AMPLITUDE, TERMINAL_LENGTHSCALE)
    l_r, _ = base_module.stable_cholesky(k_r, kernel_jitter)
    truth = l_r @ rng.normal(size=n_protocols * G)
    noise = np.random.default_rng(noise_seed).normal(
        scale=noise_std, size=(n_protocols, G)
    ).reshape(-1)
    return truth, noise


def draw_pb_l2w_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    kernel_jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    """PB-L2W (family_index 108): n_l1_types=4, n_l2_types=2."""
    return draw_shared_l1l2_teacher(
        base_module, warped_x, kernel_jitter, teacher_seed, noise_seed, noise_std,
        n_l1_types=4, n_l2_types=2,
    )


def draw_pb_l2n_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    kernel_jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    """PB-L2N (family_index 109): n_l1_types=2, n_l2_types=4 (M9's structure)."""
    return draw_shared_l1l2_teacher(
        base_module, warped_x, kernel_jitter, teacher_seed, noise_seed, noise_std,
        n_l1_types=2, n_l2_types=4,
    )


def draw_pb_w16_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    kernel_jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    """PB-W16 (family_index 106): the M10 shared-library teacher.

    ONE ``rng`` stream, EXACT order: f_A(64), f_B(64), then f_C1..f_C8
    (128 each, jointly at [h_A,h_B], A block first, ONE shared Cholesky
    factor reused for all 8), then f_R(1024 @ the L1-major protocol-ordered
    penultimate outputs: (A,C1)..(A,C8),(B,C1)..(B,C8)).
    """
    rng = np.random.default_rng(teacher_seed)
    G = int(warped_x.shape[0])
    k1 = base_module.rbf_covariance(warped_x, AMPLITUDE, LAYER1_LENGTHSCALE)
    l1, _ = base_module.stable_cholesky(k1, kernel_jitter)
    f_a = l1 @ rng.normal(size=G)
    f_b = l1 @ rng.normal(size=G)
    induced_ab = np.concatenate([f_a, f_b])  # A block first, 2G
    k2 = base_module.rbf_covariance(induced_ab, AMPLITUDE, LAYER2_LENGTHSCALE)
    l2, _ = base_module.stable_cholesky(k2, kernel_jitter)  # shared-chol reuse
    a_parts: list[np.ndarray] = []
    b_parts: list[np.ndarray] = []
    for _name in _M10_L2_TYPE_NAMES:
        f_l2 = l2 @ rng.normal(size=2 * G)
        a_parts.append(f_l2[:G])
        b_parts.append(f_l2[G:])
    # Protocol order P0..P15 = L1-major [C1.A,...,C8.A, C1.B,...,C8.B].
    joint_penultimate = np.concatenate(a_parts + b_parts)
    k_r = base_module.rbf_covariance(joint_penultimate, AMPLITUDE, TERMINAL_LENGTHSCALE)
    l_r, _ = base_module.stable_cholesky(k_r, kernel_jitter)
    truth = l_r @ rng.normal(size=N_PROTOCOLS_M10 * G)
    noise = np.random.default_rng(noise_seed).normal(
        scale=noise_std, size=(N_PROTOCOLS_M10, G)
    ).reshape(-1)
    return truth, noise


def draw_pb_wind16_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    kernel_jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    """PB-WIND16 (family_index 107): identical per-layer recipe, zero
    sharing, 16 protocols. Every protocol draws its OWN independent
    layer1/layer2/terminal function -- protocol order P0..P15,
    within-protocol order layer1, layer2, terminal."""
    rng = np.random.default_rng(teacher_seed)
    G = int(warped_x.shape[0])
    k1 = base_module.rbf_covariance(warped_x, AMPLITUDE, LAYER1_LENGTHSCALE)
    l1, _ = base_module.stable_cholesky(k1, kernel_jitter)
    truth = np.zeros(N_PROTOCOLS_M10 * G, dtype=np.float64)
    for p in range(N_PROTOCOLS_M10):
        f_layer1 = l1 @ rng.normal(size=G)
        k2 = base_module.rbf_covariance(f_layer1, AMPLITUDE, LAYER2_LENGTHSCALE)
        l2, _ = base_module.stable_cholesky(k2, kernel_jitter)
        f_layer2 = l2 @ rng.normal(size=G)
        k_r = base_module.rbf_covariance(f_layer2, AMPLITUDE, TERMINAL_LENGTHSCALE)
        l_r, _ = base_module.stable_cholesky(k_r, kernel_jitter)
        truth[p * G : (p + 1) * G] = l_r @ rng.normal(size=G)
    noise = np.random.default_rng(noise_seed).normal(
        scale=noise_std, size=(N_PROTOCOLS_M10, G)
    ).reshape(-1)
    return truth, noise


N_L1_TYPES_M12 = 4
N_PROTOCOLS_M12 = 2 * N_L1_TYPES_M12  # 8


def draw_pb_d24_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    kernel_jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    """PB-D24 (family_index 112): the M12 mixed-depth cross-depth-warm-up
    teacher. ONE ``rng`` stream, EXACT order: A1..A4 (each 64-dim, fixed
    grid, one shared Cholesky), then B (256-dim, jointly at the
    concatenated A-outputs, A-index-major), then C (256-dim, jointly at the
    concatenated B-outputs, same order), then f_R jointly at the 512
    protocol-ordered penultimate outputs -- SIMPLE protocols 0-3
    (penultimate = h_A_i, depth 2) then TARGET protocols 4-7 (penultimate =
    h_C_i, depth 4). Mirrors ``u15_protocol_bandits.draw_pbd24_teacher``
    exactly.
    """
    rng = np.random.default_rng(teacher_seed)
    G = int(warped_x.shape[0])
    n_l1 = N_L1_TYPES_M12
    k1 = base_module.rbf_covariance(warped_x, AMPLITUDE, LAYER1_LENGTHSCALE)
    l1, _ = base_module.stable_cholesky(k1, kernel_jitter)
    layer1_outputs = [l1 @ rng.normal(size=G) for _ in range(n_l1)]
    h_a = np.concatenate(layer1_outputs)  # A-index-major, n_l1*G = 256
    k2 = base_module.rbf_covariance(h_a, AMPLITUDE, LAYER2_LENGTHSCALE)
    l2, _ = base_module.stable_cholesky(k2, kernel_jitter)
    h_b = l2 @ rng.normal(size=n_l1 * G)  # B jointly at h_a
    k3 = base_module.rbf_covariance(h_b, AMPLITUDE, LAYER2_LENGTHSCALE)
    l3, _ = base_module.stable_cholesky(k3, kernel_jitter)
    h_c = l3 @ rng.normal(size=n_l1 * G)  # C jointly at h_b
    joint_penultimate = np.concatenate([h_a, h_c])
    k_r = base_module.rbf_covariance(joint_penultimate, AMPLITUDE, TERMINAL_LENGTHSCALE)
    l_r, _ = base_module.stable_cholesky(k_r, kernel_jitter)
    truth = l_r @ rng.normal(size=N_PROTOCOLS_M12 * G)
    noise = np.random.default_rng(noise_seed).normal(
        scale=noise_std, size=(N_PROTOCOLS_M12, G)
    ).reshape(-1)
    return truth, noise


class _LocalLibrarySpec:
    """M13 additive: a plain, jax-free stand-in for
    ``u15_protocol_backend.ProtocolLibrarySpec`` (which this module's
    orchestrator-safety contract forbids importing at module scope), holding
    exactly the four attribute names ``u15_protocol_bandits.draw_pbbat_teacher``
    reads off its ``library_spec`` argument -- populated from this module's
    OWN teacher-hyper constants (``AMPLITUDE``/``LAYER1_LENGTHSCALE``/
    ``LAYER2_LENGTHSCALE``/``TERMINAL_LENGTHSCALE``), asserted equal to the
    real ``ProtocolLibrarySpec`` defaults by ``run_worker`` exactly like
    every other mirrored constant in this file.
    """

    def __init__(self) -> None:
        self.amplitude = AMPLITUDE
        self.layer1_lengthscale = LAYER1_LENGTHSCALE
        self.layer2_lengthscale = LAYER2_LENGTHSCALE
        self.terminal_lengthscale = TERMINAL_LENGTHSCALE


_LOCAL_LIBRARY_SPEC = _LocalLibrarySpec()


def draw_pb_bat_teacher(
    base_module: Any,
    warped_x: np.ndarray,
    kernel_jitter: float,
    teacher_seed: int,
    noise_seed: int,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    """PB-BAT (family_index 114): reuses
    ``u15_protocol_bandits.draw_pbbat_teacher`` verbatim (the SAME teacher
    the M13a screen validated) rather than re-deriving its RNG-order
    algebra -- see that function's own docstring for the exact construction
    (targets, simple, then the two deterministic ramp readouts S_B/S_C).
    Discards the ``joint_penultimate``/``jitters_used`` diagnostics
    ``draw_pbbat_teacher`` also returns, matching this module's own
    ``(truth, noise)`` teacher-draw interface."""
    truth, noise, _joint_penultimate, _jitters_used = bandits.draw_pbbat_teacher(
        base_module, warped_x, _LOCAL_LIBRARY_SPEC, kernel_jitter, teacher_seed, noise_seed, noise_std
    )
    return truth, noise


_TEACHER_DRAW_BY_KIND = {
    "shared": draw_pb_a_teacher,
    "independent_types": draw_pb_ind_teacher,
    "single_layer": draw_pb_b_teacher,
    "shared8": draw_pb_a8_teacher,
    "independent_types8": draw_pb_ind8_teacher,
    "shared16": draw_pb_w16_teacher,
    "independent_types16": draw_pb_wind16_teacher,
    "shared_l2w": draw_pb_l2w_teacher,
    "shared_l2n": draw_pb_l2n_teacher,
    "shared_d24": draw_pb_d24_teacher,
    "battery": draw_pb_bat_teacher,
}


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
    """Dispatch to the family's precommitted teacher draw; returns ``(truth,
    noise)``, each shape ``(family_n_candidates(entry),)`` in protocol-major
    order (flat index = ``protocol*64 + x_index``): 256-wide for the M8
    families, 512-wide for the M9 families."""
    kind = entry["teacher_kind"]
    draw_fn = _TEACHER_DRAW_BY_KIND.get(kind)
    if draw_fn is None:
        raise ValueError(f"unknown teacher_kind {kind!r} for family {family!r}")
    return draw_fn(base_module, warped_x, kernel_jitter, teacher_seed, noise_seed, noise_std)


# ---------------------------------------------------------------------------
# M10 additive endpoints (U15_PROTOCOL_BANDITS_PLAN.md's M10 "Endpoints"
# section): per-protocol simple regret, computed EVERY round, and posterior
# mean snapshots at CHECKPOINT_ROUNDS. Generic in n_protocols/grid_size so
# they apply unchanged to every family (256/512/1024-wide joint spaces
# alike).
# ---------------------------------------------------------------------------


def per_protocol_regret_from_mean(
    mean: np.ndarray, truth: np.ndarray, n_protocols: int, grid_size: int = GRID_SIZE_PER_PROTOCOL
) -> np.ndarray:
    """Model-arm convention: recommend, PER PROTOCOL, the local index that
    maximises that protocol's own slice of the posterior mean; regret is the
    teacher's own per-protocol max minus the teacher value there. Used by
    shared_gpn, indep_gpn, and indep_single (every arm with an actual
    posterior mean over the joint space)."""
    regret = np.zeros(n_protocols, dtype=np.float64)
    for p in range(n_protocols):
        truth_p = truth[p * grid_size : (p + 1) * grid_size]
        mean_p = mean[p * grid_size : (p + 1) * grid_size]
        local_rec = int(np.argmax(mean_p))
        regret[p] = float(np.max(truth_p) - truth_p[local_rec])
    return regret


def per_protocol_regret_from_observed(
    observed_flat: np.ndarray,
    noisy_truth: np.ndarray,
    truth: np.ndarray,
    n_protocols: int,
    grid_size: int = GRID_SIZE_PER_PROTOCOL,
) -> np.ndarray:
    """``random`` arm convention (no posterior mean): recommend, per
    protocol, the argmax of that protocol's own OBSERVED (noisy) y; a
    protocol with no observation yet uses the documented fallback grid
    index 0 (fixed, identical across arms in that situation -- task shared
    context's "New endpoint requirements")."""
    regret = np.zeros(n_protocols, dtype=np.float64)
    observed_flat = np.asarray(observed_flat, dtype=int)
    protocol_of_obs = observed_flat // grid_size
    local_of_obs = observed_flat % grid_size
    for p in range(n_protocols):
        truth_p = truth[p * grid_size : (p + 1) * grid_size]
        mask = protocol_of_obs == p
        if np.any(mask):
            local_idx_p = local_of_obs[mask]
            y_p = noisy_truth[observed_flat[mask]]
            local_rec = int(local_idx_p[int(np.argmax(y_p))])
        else:
            local_rec = 0  # documented fallback: no observation yet
        regret[p] = float(np.max(truth_p) - truth_p[local_rec])
    return regret


# ---------------------------------------------------------------------------
# Per-arm trajectory runners.
# ---------------------------------------------------------------------------


def run_gpn_arm(
    protocol_backend: Any,
    backend: Any,
    truth: np.ndarray,
    noisy_truth: np.ndarray,
    initial_flat: list[int],
    total_observations: int,
    ess_fraction: float,
    pcn_beta: float,
    pcn_mode: str,
    inference_seed: int,
    *,
    warmup_batch_size: int = 1,
    acquisition_protocols: list[int] | None = None,
    adaptive_checkpoint_offsets: tuple[int, ...] = (),
) -> dict[str, np.ndarray]:
    """Joint-UCB trajectory for either ``SharedProtocolGpnBackend`` or
    ``IndependentProtocolGpnBackend`` -- both expose the identical duck-typed
    interface over the 256-point joint space, so one runner serves both
    arms. Reuses ``protocol_backend.assimilate_u15``/``padded_observations_u15``
    (U15's own N_MAX_U15=40 padding, u11 untouched) exactly like
    ``u14_compare.run_gpn_arm`` reuses u11's ``assimilate``. pCN acceptance
    AND the beta actually used are tracked and PERSISTED every round (carried
    forward from the last rejuvenation, NaN until the first one -- the
    U13/U14 convention; M6's caveat was that u14_compare never persisted
    acceptance at all).

    M7c wiring: ONE fresh ``protocol_backend.PcnBetaState`` per call (i.e.
    per (arm, replicate) trajectory -- this function is called exactly once
    per arm per replicate by ``run_replicate_all_arms``, so the state is
    never reused across replicates even though ``backend`` itself is cached
    and reused by the worker across many replicates); its ``current()``/
    ``update()`` replace the old hardcoded ``beta*min(1,sqrt(4/n))`` formula
    (still reproduced exactly by ``PcnBetaState`` when ``pcn_mode="fixed"``).
    In ``pcn_mode in {"segment","segment-blocked"}`` the returned
    ``acceptance`` is a ``SegmentRejuvenationInfo``, not a plain float/array
    -- its ``last_segment_acceptance``/``beta_used_final_segment`` (each
    reduced by ``np.mean`` for the blocked sub-case, matching the npz
    schema's scalar-per-round fields) are what gets persisted; the full
    per-segment trace is diagnostic-only and not carried into this
    comparison schema (kept in the calibration driver's richer schema
    instead).

    M13 ADDITIVE keyword-only parameters (all default to their pre-M13
    no-op value, so every pre-M13 caller -- which never passes them -- gets
    byte-identical behaviour):

    * ``warmup_batch_size`` (default 1, the pre-M13 one-observation-at-a-time
      convention): when > 1, ``initial_flat`` is instead assimilated in
      groups of this size via ``protocol_backend.assimilate_batches_u15``
      (PB-BAT's battery/direct8/direct16 warm-up -- the M13a screen's exact
      batch-conditioning path, reused not reimplemented; see that
      function's own docstring for why batching does not change the
      resulting posterior).
    * ``acquisition_protocols`` (default ``None`` = unrestricted, every
      pre-M13 family): when given, BOTH the UCB argmax below and the
      additive ``target_simple_regret``/``target_recommendation_flat``
      fields are restricted to candidates on these protocols only (PB-BAT's
      target-set-restricted adaptive phase, M13's binding design).
    * ``adaptive_checkpoint_offsets`` (default ``()`` = none recorded):
      offsets from ``n0`` (i.e. ADAPTIVE observation counts, unlike
      ``CHECKPOINT_ROUNDS``' ABSOLUTE observation counts, which do not
      align across M13's four differently-sized warm-up conditions) at
      which the additive ``adaptive_mean_snapshot``/
      ``adaptive_variance_snapshot``/``adaptive_per_target_rmse`` fields
      capture a full posterior snapshot (mean AND variance, unlike the
      existing ``mean_snapshot``, which never captures variance)."""
    n0 = len(initial_flat)
    latent = backend.initialise(inference_seed)
    logweights = np.full(backend.n_particles, -math.log(backend.n_particles))
    old_loglik = np.zeros(backend.n_particles, dtype=np.float64)
    observed: list[int] = []
    resampling_count = 0
    last_acceptance: float | None = None
    last_pcn_beta: float | None = None
    is_segment_mode = pcn_mode in ("segment", "segment-blocked")
    pcn_state = protocol_backend.PcnBetaState(
        mode=pcn_mode, fixed_beta=pcn_beta, n_blocks=backend.n_pcn_blocks
    )

    def _consume_assimilate_result(acceptance: Any, effective_beta: Any) -> None:
        nonlocal last_acceptance, last_pcn_beta
        if acceptance is None:
            return
        if is_segment_mode:
            last_acceptance = float(np.mean(np.asarray(acceptance.last_segment_acceptance)))
            last_pcn_beta = float(np.mean(np.asarray(acceptance.beta_used_final_segment)))
        else:
            last_acceptance = float(np.mean(np.asarray(acceptance)))
            last_pcn_beta = float(np.mean(np.asarray(effective_beta)))
        pcn_state.update(acceptance)

    # Timed from before the first assimilation, folded into round 0's
    # seconds_by_round -- mirrors u14_compare.run_gpn_arm/run_single_gp_arm's
    # convention that round 0 fully costs its equivalent initial n0-point fit.
    warmup_start = time.time()
    if warmup_batch_size <= 1:
        for index in initial_flat:
            observed.append(index)
            effective_beta = pcn_state.current(len(observed))
            latent, old_loglik, logweights, _, acceptance, resampling_count, _ = (
                protocol_backend.assimilate_u15(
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
            )
            _consume_assimilate_result(acceptance, effective_beta)
    else:
        # M13 batch-conditioning warm-up (PB-BAT) -- see this function's own
        # docstring and assimilate_batches_u15's docstring.
        obs_batches = [
            initial_flat[i : i + warmup_batch_size]
            for i in range(0, len(initial_flat), warmup_batch_size)
        ]
        (
            latent, old_loglik, logweights, resampling_count, batch_last_acceptance,
            batch_last_pcn_beta,
        ) = protocol_backend.assimilate_batches_u15(
            backend, latent, old_loglik, logweights, observed, obs_batches, noisy_truth,
            ess_fraction, pcn_state, inference_seed, n0, resampling_count, is_segment_mode,
        )
        if batch_last_acceptance is not None:
            last_acceptance = batch_last_acceptance
            last_pcn_beta = batch_last_pcn_beta
    warmup_seconds = time.time() - warmup_start

    n_rounds = total_observations - n0 + 1
    rounds = np.arange(n0, total_observations + 1, dtype=np.int64)
    # NOTE: `simple_regret`/`recommendation_flat` are the pre-M13 endpoints,
    # argmax'd over ALL candidates (all protocols in the family). For M13
    # PB-BAT, the binding endpoint is the TARGET-restricted pair
    # (`target_simple_regret`/`target_recommendation_flat`, protocols 0..3
    # only) -- do not read this pair as the M13 primary result.
    simple_regret = np.zeros(n_rounds, dtype=np.float64)
    recommendation_flat = np.zeros(n_rounds, dtype=np.int64)
    seconds_by_round = np.zeros(n_rounds, dtype=np.float64)
    pcn_acceptance = np.full(n_rounds, np.nan, dtype=np.float64)
    pcn_beta_used = np.full(n_rounds, np.nan, dtype=np.float64)
    mean_probe = np.full(backend.n_candidates, np.nan, dtype=np.float64)
    true_maximum = float(np.max(truth))
    # M10 additive endpoints.
    n_protocols = backend.n_protocols
    per_protocol_regret = np.zeros((n_rounds, n_protocols), dtype=np.float64)
    checkpoint_rounds_present = [c for c in CHECKPOINT_ROUNDS if n0 <= c <= total_observations]
    checkpoint_rounds_arr = np.asarray(checkpoint_rounds_present, dtype=np.int64)
    mean_snapshot = np.full(
        (len(checkpoint_rounds_present), backend.n_candidates), np.nan, dtype=np.float64
    )
    # M13 additive endpoints (all no-op when the corresponding parameter is
    # left at its default -- see this function's docstring).
    ess_by_round = np.full(n_rounds, np.nan, dtype=np.float64)
    target_simple_regret = np.full(n_rounds, np.nan, dtype=np.float64)
    target_recommendation_flat = np.full(n_rounds, -1, dtype=np.int64)
    target_candidates: np.ndarray | None = None
    target_true_maximum = np.nan
    if acquisition_protocols is not None:
        protocol_of_candidate = np.arange(backend.n_candidates) // GRID_SIZE_PER_PROTOCOL
        target_candidates = np.flatnonzero(np.isin(protocol_of_candidate, acquisition_protocols))
        target_true_maximum = float(np.max(truth[target_candidates]))
    adaptive_offsets_present = [
        o for o in adaptive_checkpoint_offsets if 0 <= o <= (total_observations - n0)
    ]
    adaptive_checkpoint_rounds_arr = np.asarray(adaptive_offsets_present, dtype=np.int64)
    adaptive_mean_snapshot = np.full(
        (len(adaptive_offsets_present), backend.n_candidates), np.nan, dtype=np.float64
    )
    adaptive_variance_snapshot = np.full(
        (len(adaptive_offsets_present), backend.n_candidates), np.nan, dtype=np.float64
    )
    adaptive_per_target_rmse = np.full(
        (len(adaptive_offsets_present), len(acquisition_protocols) if acquisition_protocols else 0),
        np.nan,
        dtype=np.float64,
    )

    round_i = 0
    while len(observed) <= total_observations:
        round_start = time.time()
        weights, ess_now = protocol_backend.normalize_logweights(logweights)
        obs_indices, y_padded, active = protocol_backend.padded_observations_u15(
            observed, noisy_truth
        )
        mean, variance, _ = backend.posterior_moments(
            latent, weights, obs_indices, y_padded, active
        )
        sd = np.sqrt(np.maximum(variance, 0.0))
        cn = protocol_backend.c_schedule(len(observed))
        ucb = mean + cn * sd
        recommendation = int(np.argmax(mean))
        available = np.ones(backend.n_candidates, dtype=bool)
        available[np.asarray(observed, dtype=int)] = False
        if acquisition_protocols is not None:
            protocol_of_candidate = np.arange(backend.n_candidates) // GRID_SIZE_PER_PROTOCOL
            available &= np.isin(protocol_of_candidate, acquisition_protocols)
        next_index: int | None = None
        if len(observed) < total_observations:
            candidates = np.flatnonzero(available)
            next_index = int(candidates[int(np.argmax(ucb[candidates]))])

        recommendation_flat[round_i] = recommendation
        simple_regret[round_i] = true_maximum - truth[recommendation]
        pcn_acceptance[round_i] = last_acceptance if last_acceptance is not None else np.nan
        pcn_beta_used[round_i] = last_pcn_beta if last_pcn_beta is not None else np.nan
        ess_by_round[round_i] = float(ess_now)
        per_protocol_regret[round_i] = per_protocol_regret_from_mean(mean, truth, n_protocols)
        if target_candidates is not None:
            target_recommendation = int(target_candidates[np.argmax(mean[target_candidates])])
            target_recommendation_flat[round_i] = target_recommendation
            target_simple_regret[round_i] = target_true_maximum - truth[target_recommendation]
        if len(observed) == RMSE_PROBE_ROUND:
            mean_probe = np.asarray(mean, dtype=np.float64).copy()
        if len(observed) in checkpoint_rounds_present:
            mean_snapshot[checkpoint_rounds_present.index(len(observed))] = np.asarray(
                mean, dtype=np.float64
            )
        adaptive_n = len(observed) - n0
        if adaptive_n in adaptive_offsets_present:
            snap_i = adaptive_offsets_present.index(adaptive_n)
            adaptive_mean_snapshot[snap_i] = np.asarray(mean, dtype=np.float64)
            adaptive_variance_snapshot[snap_i] = np.asarray(variance, dtype=np.float64)
            if acquisition_protocols is not None:
                adaptive_per_target_rmse[snap_i] = np.array(
                    [
                        float(
                            np.sqrt(
                                np.mean(
                                    (
                                        mean[p * GRID_SIZE_PER_PROTOCOL : (p + 1) * GRID_SIZE_PER_PROTOCOL]
                                        - truth[p * GRID_SIZE_PER_PROTOCOL : (p + 1) * GRID_SIZE_PER_PROTOCOL]
                                    )
                                    ** 2
                                )
                            )
                        )
                        for p in acquisition_protocols
                    ]
                )

        if next_index is not None:
            observed.append(next_index)
            effective_beta = pcn_state.current(len(observed))
            latent, old_loglik, logweights, _, acceptance, resampling_count, _ = (
                protocol_backend.assimilate_u15(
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
            )
            _consume_assimilate_result(acceptance, effective_beta)
        seconds_by_round[round_i] = time.time() - round_start
        if round_i == 0:
            seconds_by_round[round_i] += warmup_seconds
        round_i += 1
        if next_index is None:
            break

    assert round_i == n_rounds, f"expected {n_rounds} rounds, recorded {round_i}"
    result = {
        "rounds": rounds,
        "simple_regret": simple_regret,
        "recommendation_flat": recommendation_flat,
        "seconds_by_round": seconds_by_round,
        "observed_flat": np.asarray(observed, dtype=np.int64),
        "pcn_acceptance": pcn_acceptance,
        "pcn_beta": pcn_beta_used,
        "mean_probe": mean_probe,
        "per_protocol_regret": per_protocol_regret,
        "mean_snapshot": mean_snapshot,
        "checkpoint_rounds": checkpoint_rounds_arr,
        # M13 additive (always returned; NaN/-1-filled/empty when the
        # corresponding parameter was left at its default -- see docstring).
        "ess_by_round": ess_by_round,
        "target_simple_regret": target_simple_regret,
        "target_recommendation_flat": target_recommendation_flat,
        "adaptive_checkpoint_rounds": adaptive_checkpoint_rounds_arr,
        "adaptive_mean_snapshot": adaptive_mean_snapshot,
        "adaptive_variance_snapshot": adaptive_variance_snapshot,
        "adaptive_per_target_rmse": adaptive_per_target_rmse,
    }
    return result


def run_single_gp_arm(
    base_module: Any,
    warped_x: np.ndarray,
    truth: np.ndarray,
    noisy_truth: np.ndarray,
    initial_flat: list[int],
    total_observations: int,
    noise_std: float,
    kernel_jitter: float,
    amplitude: float,
    lengthscale: float,
    n_protocols: int = N_PROTOCOLS,
) -> dict[str, np.ndarray]:
    """``indep_single``: one exact conjugate RBF GP per protocol, fixed
    hypers (same JSON serves all protocols of the family by symmetry -- see
    ``u15_fit_single_gp_hypers.py``). Joint UCB argmax across the
    ``n_protocols`` independent posteriors, exactly as
    ``u14_compare.run_single_gp_arm``'s ``refit=False`` branch but stacked
    over ``n_protocols`` independent 64-point GPs instead of one 64-point
    GP (``n_protocols=4`` for the M8 library, ``8`` for M9's)."""
    n0 = len(initial_flat)
    noise_var = noise_std**2
    G = GRID_SIZE_PER_PROTOCOL
    n_candidates = n_protocols * G
    observed: list[int] = list(initial_flat)
    # Same covariance matrix for every protocol (fixed hypers, same warped
    # grid) -- built once, reused for every protocol's posterior.
    covariance = base_module.rbf_covariance(warped_x, amplitude, lengthscale)

    n_rounds = total_observations - n0 + 1
    rounds = np.arange(n0, total_observations + 1, dtype=np.int64)
    # NOTE: `simple_regret`/`recommendation_flat` are the pre-M13 endpoints,
    # argmax'd over ALL candidates (all protocols in the family). For M13
    # PB-BAT, the binding endpoint is the TARGET-restricted pair
    # (`target_simple_regret`/`target_recommendation_flat`, protocols 0..3
    # only) -- do not read this pair as the M13 primary result.
    simple_regret = np.zeros(n_rounds, dtype=np.float64)
    recommendation_flat = np.zeros(n_rounds, dtype=np.int64)
    seconds_by_round = np.zeros(n_rounds, dtype=np.float64)
    mean_probe = np.full(n_candidates, np.nan, dtype=np.float64)
    true_maximum = float(np.max(truth))
    # M10 additive endpoints.
    per_protocol_regret = np.zeros((n_rounds, n_protocols), dtype=np.float64)
    checkpoint_rounds_present = [c for c in CHECKPOINT_ROUNDS if n0 <= c <= total_observations]
    checkpoint_rounds_arr = np.asarray(checkpoint_rounds_present, dtype=np.int64)
    mean_snapshot = np.full(
        (len(checkpoint_rounds_present), n_candidates), np.nan, dtype=np.float64
    )

    for round_i in range(n_rounds):
        round_start = time.time()
        obs_flat = np.asarray(observed, dtype=int)
        protocol_of_obs = obs_flat // G
        local_of_obs = obs_flat % G
        mean_joint = np.zeros(n_candidates, dtype=np.float64)
        variance_joint = np.zeros(n_candidates, dtype=np.float64)
        for p in range(n_protocols):
            mask = protocol_of_obs == p
            local_indices_p = local_of_obs[mask]
            y_p = noisy_truth[obs_flat[mask]]
            # Through M9, n0 == n_protocols gives every protocol exactly
            # one initial point (never removed), so obs_indices is never
            # empty. M10's PARTIAL initial design (PB-W16/PB-WIND16) can
            # leave a protocol with ZERO observations for several rounds --
            # single_gp_posterior degrades gracefully to the prior (mean 0,
            # variance = prior variance) when obs_indices is empty (0x0
            # Cholesky, 0-length alpha; verified empirically), so no special
            # case is needed here.
            mean_p, variance_p = single_gp_posterior(
                base_module, covariance, local_indices_p, y_p, noise_var, kernel_jitter
            )
            mean_joint[p * G : (p + 1) * G] = mean_p
            variance_joint[p * G : (p + 1) * G] = variance_p
        sd_joint = np.sqrt(np.maximum(variance_joint, 0.0))
        cn = base_module.c_schedule(len(observed))
        ucb = mean_joint + cn * sd_joint
        recommendation = int(np.argmax(mean_joint))
        available = np.ones(n_candidates, dtype=bool)
        available[obs_flat] = False
        next_index: int | None = None
        if len(observed) < total_observations:
            candidates = np.flatnonzero(available)
            next_index = int(candidates[int(np.argmax(ucb[candidates]))])

        recommendation_flat[round_i] = recommendation
        simple_regret[round_i] = true_maximum - truth[recommendation]
        per_protocol_regret[round_i] = per_protocol_regret_from_mean(
            mean_joint, truth, n_protocols, G
        )
        if len(observed) == RMSE_PROBE_ROUND:
            mean_probe = mean_joint.copy()
        if len(observed) in checkpoint_rounds_present:
            mean_snapshot[checkpoint_rounds_present.index(len(observed))] = mean_joint.copy()
        if next_index is not None:
            observed.append(next_index)
        seconds_by_round[round_i] = time.time() - round_start

    n_candidates_total = n_candidates
    return {
        "rounds": rounds,
        "simple_regret": simple_regret,
        "recommendation_flat": recommendation_flat,
        "seconds_by_round": seconds_by_round,
        "observed_flat": np.asarray(observed, dtype=np.int64),
        "mean_probe": mean_probe,
        "per_protocol_regret": per_protocol_regret,
        "mean_snapshot": mean_snapshot,
        "checkpoint_rounds": checkpoint_rounds_arr,
        # M13 additive (not wired for indep_single -- not among the M13 arm
        # set -- so always the no-op fill; present purely so
        # run_replicate_all_arms's common record-building block can index
        # every arm's result dict uniformly).
        "ess_by_round": np.full(n_rounds, np.nan, dtype=np.float64),
        "target_simple_regret": np.full(n_rounds, np.nan, dtype=np.float64),
        "target_recommendation_flat": np.full(n_rounds, -1, dtype=np.int64),
        "adaptive_checkpoint_rounds": np.zeros(0, dtype=np.int64),
        "adaptive_mean_snapshot": np.zeros((0, n_candidates_total), dtype=np.float64),
        "adaptive_variance_snapshot": np.zeros((0, n_candidates_total), dtype=np.float64),
        "adaptive_per_target_rmse": np.zeros((0, 0), dtype=np.float64),
    }


def run_random_arm(
    truth: np.ndarray,
    noisy_truth: np.ndarray,
    initial_flat: list[int],
    total_observations: int,
    inference_seed: int,
    n_candidates: int = N_CANDIDATES,
    *,
    acquisition_protocols: list[int] | None = None,
) -> dict[str, np.ndarray]:
    """Uniform-without-replacement acquisition over the joint space
    (256-wide for the M8 library, 512-wide for M9's); recommends argmax
    observed (noisy) y over ALL observed (protocol, x) pairs pooled (no
    model, no per-protocol split), per the precommitted design.

    M13 additive ``acquisition_protocols`` (default ``None`` = unrestricted,
    every pre-M13 family, byte-identical behaviour): when given, uniform
    ACQUISITION samples only unobserved (protocol, x) pairs whose protocol
    is in this list (PB-BAT's target-restricted adaptive phase) -- the
    recommendation policy itself is unchanged (still pooled argmax observed
    y over ALL observed pairs, matching every other family; per-protocol
    recommendations for target-set regret come from
    ``per_protocol_regret_from_observed``, unaffected by this restriction)."""
    n0 = len(initial_flat)
    observed: list[int] = list(initial_flat)
    rng = np.random.default_rng(inference_seed + 7)
    n_protocols = n_candidates // GRID_SIZE_PER_PROTOCOL

    n_rounds = total_observations - n0 + 1
    rounds = np.arange(n0, total_observations + 1, dtype=np.int64)
    # NOTE: `simple_regret`/`recommendation_flat` are the pre-M13 endpoints,
    # argmax'd over ALL candidates (all protocols in the family). For M13
    # PB-BAT, the binding endpoint is the TARGET-restricted pair
    # (`target_simple_regret`/`target_recommendation_flat`, protocols 0..3
    # only) -- do not read this pair as the M13 primary result.
    simple_regret = np.zeros(n_rounds, dtype=np.float64)
    recommendation_flat = np.zeros(n_rounds, dtype=np.int64)
    seconds_by_round = np.zeros(n_rounds, dtype=np.float64)
    true_maximum = float(np.max(truth))
    # M10 additive endpoints: "random" has no posterior mean, so
    # mean_snapshot is left all-NaN (documented convention -- see the
    # module's ARMS_WITH_POSTERIOR_MEAN); per_protocol_regret uses the
    # observed-y fallback convention (per_protocol_regret_from_observed).
    per_protocol_regret = np.zeros((n_rounds, n_protocols), dtype=np.float64)
    checkpoint_rounds_present = [c for c in CHECKPOINT_ROUNDS if n0 <= c <= total_observations]
    checkpoint_rounds_arr = np.asarray(checkpoint_rounds_present, dtype=np.int64)
    mean_snapshot = np.full(
        (len(checkpoint_rounds_present), n_candidates), np.nan, dtype=np.float64
    )
    # M13 additive: target-restricted recommendation/regret, mirroring
    # run_gpn_arm's own target_simple_regret/target_recommendation_flat
    # convention (NaN/-1-filled, i.e. no-op, when acquisition_protocols is
    # None). The recommendation among target-protocol observations only is
    # the SAME pooled-argmax-of-observed-noisy-y convention this arm already
    # uses over the whole joint space, just restricted to the target subset;
    # the documented "no observation yet" fallback (grid index 0 of the
    # first target protocol) mirrors per_protocol_regret_from_observed's own
    # convention.
    target_simple_regret = np.full(n_rounds, np.nan, dtype=np.float64)
    target_recommendation_flat = np.full(n_rounds, -1, dtype=np.int64)
    target_mask_global: np.ndarray | None = None
    target_true_maximum = np.nan
    if acquisition_protocols is not None:
        target_mask_global = np.isin(np.arange(n_candidates) // GRID_SIZE_PER_PROTOCOL, acquisition_protocols)
        target_true_maximum = float(np.max(truth[target_mask_global]))

    for round_i in range(n_rounds):
        round_start = time.time()
        obs_flat = np.asarray(observed, dtype=int)
        # M13 additive fallback: PB-BAT's "none" condition has n0=0, a round
        # with ZERO observations -- never possible before M13 (every earlier
        # family has n0>=1) -- so the pooled argmax-of-observed-y
        # recommendation is undefined there; fall back to grid index 0,
        # mirroring per_protocol_regret_from_observed's own "no observation
        # yet" convention.
        recommendation = (
            int(obs_flat[np.argmax(noisy_truth[obs_flat])]) if obs_flat.size > 0 else 0
        )
        recommendation_flat[round_i] = recommendation
        simple_regret[round_i] = true_maximum - truth[recommendation]
        per_protocol_regret[round_i] = per_protocol_regret_from_observed(
            obs_flat, noisy_truth, truth, n_protocols
        )
        if target_mask_global is not None:
            obs_is_target = np.isin(obs_flat // GRID_SIZE_PER_PROTOCOL, acquisition_protocols)
            if np.any(obs_is_target):
                obs_target = obs_flat[obs_is_target]
                target_recommendation = int(obs_target[int(np.argmax(noisy_truth[obs_target]))])
            else:
                target_recommendation = int(np.flatnonzero(target_mask_global)[0])
            target_recommendation_flat[round_i] = target_recommendation
            target_simple_regret[round_i] = target_true_maximum - truth[target_recommendation]
        if len(observed) < total_observations:
            available = np.setdiff1d(np.arange(n_candidates), obs_flat, assume_unique=True)
            if acquisition_protocols is not None:
                available = available[
                    np.isin(available // GRID_SIZE_PER_PROTOCOL, acquisition_protocols)
                ]
            next_index = int(rng.choice(available))
            observed.append(next_index)
        seconds_by_round[round_i] = time.time() - round_start

    return {
        "rounds": rounds,
        "simple_regret": simple_regret,
        "recommendation_flat": recommendation_flat,
        "seconds_by_round": seconds_by_round,
        "observed_flat": np.asarray(observed, dtype=np.int64),
        "per_protocol_regret": per_protocol_regret,
        "mean_snapshot": mean_snapshot,
        "checkpoint_rounds": checkpoint_rounds_arr,
        # M13 additive (NaN/-1-filled/empty, i.e. no-op, when
        # acquisition_protocols is None -- every pre-M13 family).
        "ess_by_round": np.full(n_rounds, np.nan, dtype=np.float64),
        "target_simple_regret": target_simple_regret,
        "target_recommendation_flat": target_recommendation_flat,
        "adaptive_checkpoint_rounds": np.zeros(0, dtype=np.int64),
        "adaptive_mean_snapshot": np.zeros((0, n_candidates), dtype=np.float64),
        "adaptive_variance_snapshot": np.zeros((0, n_candidates), dtype=np.float64),
        "adaptive_per_target_rmse": np.zeros(
            (0, len(acquisition_protocols) if acquisition_protocols else 0), dtype=np.float64
        ),
    }


# ---------------------------------------------------------------------------
# One replicate, every requested arm, shared teacher (preserves pairing).
# ---------------------------------------------------------------------------


def run_replicate_all_arms(
    base_module: Any,
    protocol_backend: Any | None,
    shared_backends: dict[tuple[int, int, str, int], Any] | None,
    indep_backends: dict[tuple[int, tuple[int, ...] | None], Any] | None,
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
    pcn_mode: str,
    particles: int,
    run_name: str,
    fixed_hypers: dict[str, dict[str, float]] | None,
    fixed_hypers_paths: dict[str, str] | None,
    initial_condition: str | None = None,
) -> dict[str, dict[str, Any]]:
    """``shared_backends``/``indep_backends`` are dicts keyed by that
    backend's own library-size parameters (``(n_l1_types, n_l2_types,
    protocol_order, n_l3_types)`` for ``SharedProtocolGpnBackend``,
    ``(n_protocols, protocol_depths)`` for ``IndependentProtocolGpnBackend``)
    rather than single fixed instances -- M9 additive, since a run may need
    BOTH the M8 4-protocol library (n_l2_types=2 / n_protocols=4) and M9's
    8-protocol one (n_l2_types=4 / n_protocols=8) if --families ever mixes
    them (uncommon but not disallowed); ``run_worker`` builds one backend
    per distinct size actually needed by the selected families. Selected
    below via ``FAMILY_REGISTRY[family]``'s own architecture fields (M12
    additive: ``family_n_l3_types``/``family_protocol_depths``)."""
    entry = FAMILY_REGISTRY[family]
    family_index = entry["family_index"]
    n_protocols = family_n_protocols(entry)
    n0 = family_n0(entry, initial_condition)
    teacher_seed = SEED_BASE + FAMILY_INDEX_SEED_SPACING * family_index + 10 * replicate
    noise_seed = teacher_seed + 1
    inference_seed = teacher_seed + 2

    truth, noise = draw_family_teacher(
        base_module, family, entry, warped_x, kernel_jitter, teacher_seed, noise_seed, noise_std
    )
    noisy_truth = truth + noise
    # M12 additive: the NUMBER of grid positions per protocol is now also
    # per-family (``family_initial_points_per_protocol`` -- 1 for every
    # family through M11, 2 for PB-D24) and the protocol SET may depend on
    # ``initial_condition`` (``family_initial_protocols``'s ``condition``
    # argument). At points_per_protocol==1 this reduces to EXACTLY the old
    # ``[p*G + x0 for p in protocols]`` list, so every pre-M12 family's
    # initial_flat is byte-identical.
    #
    # M13 additive: a family carrying ``"initial_condition_obs"`` (PB-BAT)
    # bypasses this grid-derived construction entirely -- its initial_flat
    # is the EXPLICIT flat-index list for the selected condition
    # (``family_initial_condition_obs``); ``grid_indices``/``x0`` have no
    # meaning there and are recorded as empty/``None`` in ``config_json``.
    if "initial_condition_obs" in entry:
        grid_indices: list[int] = []
        x0 = None
        initial_flat = family_initial_condition_obs(entry, initial_condition)
    else:
        n_pts = family_initial_points_per_protocol(entry)
        grid_indices = base_module.initial_indices(x, n_pts)
        x0 = grid_indices[0]
        initial_flat = [
            p * GRID_SIZE_PER_PROTOCOL + idx
            for p in family_initial_protocols(entry, initial_condition)
            for idx in grid_indices
        ]
    protocol_index = np.repeat(np.arange(n_protocols, dtype=np.int64), GRID_SIZE_PER_PROTOCOL)
    # M13 additive: PB-BAT's warm-up is assimilated in batches of 4 (the
    # M13a screen's exact batch-conditioning path -- see run_gpn_arm's
    # docstring); every pre-M13 family keeps warmup_batch_size=1 (byte-
    # identical one-observation-at-a-time behaviour). Adaptive UCB
    # acquisition (and the random arm's uniform sampling) is restricted to
    # ``family_acquisition_protocols(entry)`` when set (PB-BAT: targets
    # 0-3), and posterior snapshots at ADAPTIVE round offsets {0,4,8,12}
    # are recorded only then (every pre-M13 family: empty tuple, no-op).
    acquisition_protocols = family_acquisition_protocols(entry)
    warmup_batch_size = M13_WARMUP_BATCH_SIZE if "initial_condition_obs" in entry else 1
    adaptive_checkpoint_offsets = (
        M13_ADAPTIVE_CHECKPOINT_OFFSETS if acquisition_protocols is not None else ()
    )
    shared_backend_key = (
        family_n_l1_types(entry), family_n_l2_types(entry), family_protocol_order(entry),
        family_n_l3_types(entry),
    )
    indep_backend_key = (n_protocols, family_protocol_depths(entry))
    shared_backend = shared_backends.get(shared_backend_key) if shared_backends else None
    indep_backend = indep_backends.get(indep_backend_key) if indep_backends else None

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
            "n0": n0,
            "total_observations": total_observations,
            "noise_std": noise_std,
            "kernel_jitter_requested": kernel_jitter,
            "run_name": run_name,
            "x0_grid_index": x0,
            "grid_indices": list(grid_indices),
            "initial_condition": initial_condition,
            "initial_flat": list(initial_flat),
            # M13 additive.
            "acquisition_protocols": acquisition_protocols,
            "warmup_batch_size": warmup_batch_size,
            "adaptive_checkpoint_offsets": list(adaptive_checkpoint_offsets),
        }
        config.update(extra)
        return json.dumps(config)

    # Shared by both GPN arms' config_json (M7c wiring: pcn_mode is a single
    # driver-wide CLI value, not per-arm) -- descriptive only, mirrors
    # u15_protocol_bandits.py's own pcn_beta_schedule string.
    if pcn_mode == "fixed":
        pcn_beta_schedule = "beta*min(1,sqrt(4/n_observations))"
    elif pcn_mode in ("adaptive", "adaptive-blocked"):
        pcn_beta_schedule = (
            "M7b adaptive: beta<-clip(beta*exp(0.5*(acc-0.23)),0.01,0.5) after "
            "every rejuvenation (per-block in adaptive-blocked mode)"
        )
    else:
        pcn_beta_schedule = (
            "M7c segment: within-round segments of pcn_segment_length pCN "
            "steps, beta<-clip(beta*exp(0.5*(seg_acc-0.23)),0.002,0.5) between "
            "segments (per-block in segment-blocked mode)"
        )

    records: dict[str, dict[str, Any]] = {}
    for arm in arms:
        if arm == "shared_gpn":
            if shared_backend is None:
                raise RuntimeError(
                    f"family={family}: no shared_gpn backend compiled for "
                    f"n_l2_types={family_n_l2_types(entry)} (run_worker should "
                    "have built one for every family in --families)"
                )
            result = run_gpn_arm(
                protocol_backend, shared_backend, truth, noisy_truth, initial_flat,
                total_observations, ess_fraction, pcn_beta, pcn_mode, inference_seed,
                warmup_batch_size=warmup_batch_size,
                acquisition_protocols=acquisition_protocols,
                adaptive_checkpoint_offsets=adaptive_checkpoint_offsets,
            )
            extra = {
                "particles": particles,
                "pcn_steps": shared_backend.pcn_steps,
                "pcn_mode": pcn_mode,
                "ess_fraction": ess_fraction,
                "pcn_beta": pcn_beta,
                "pcn_beta_schedule": pcn_beta_schedule,
                "amplitude": AMPLITUDE,
                "layer1_lengthscale": LAYER1_LENGTHSCALE,
                "layer2_lengthscale": LAYER2_LENGTHSCALE,
                "terminal_lengthscale": TERMINAL_LENGTHSCALE,
            }
        elif arm == "indep_gpn":
            if indep_backend is None:
                raise RuntimeError(
                    f"family={family}: no indep_gpn backend compiled for "
                    f"n_protocols={n_protocols} (run_worker should have "
                    "built one for every family in --families)"
                )
            result = run_gpn_arm(
                protocol_backend, indep_backend, truth, noisy_truth, initial_flat,
                total_observations, ess_fraction, pcn_beta, pcn_mode, inference_seed,
                warmup_batch_size=warmup_batch_size,
                acquisition_protocols=acquisition_protocols,
                adaptive_checkpoint_offsets=adaptive_checkpoint_offsets,
            )
            extra = {
                "particles": particles,
                "pcn_steps": indep_backend.pcn_steps,
                "pcn_mode": pcn_mode,
                "ess_fraction": ess_fraction,
                "pcn_beta": pcn_beta,
                "pcn_beta_schedule": pcn_beta_schedule,
                "amplitude": AMPLITUDE,
                "layer1_lengthscale": LAYER1_LENGTHSCALE,
                "layer2_lengthscale": LAYER2_LENGTHSCALE,
                "terminal_lengthscale": TERMINAL_LENGTHSCALE,
            }
        elif arm == "indep_single":
            hypers = fixed_hypers[family]
            result = run_single_gp_arm(
                base_module, warped_x, truth, noisy_truth, initial_flat, total_observations,
                noise_std, kernel_jitter, hypers["amplitude"], hypers["lengthscale"],
                n_protocols=n_protocols,
            )
            result["pcn_acceptance"] = np.full(result["rounds"].shape[0], np.nan, dtype=np.float64)
            result["pcn_beta"] = np.full(result["rounds"].shape[0], np.nan, dtype=np.float64)
            extra = {
                "amplitude": hypers["amplitude"],
                "lengthscale": hypers["lengthscale"],
                "hyper_source": fixed_hypers_paths[family] if fixed_hypers_paths else None,
                "fit_protocol": (
                    f"P{family_fit_protocol_index(entry) + 1} (flat indices "
                    f"{family_fit_protocol_index(entry) * GRID_SIZE_PER_PROTOCOL}.."
                    f"{(family_fit_protocol_index(entry) + 1) * GRID_SIZE_PER_PROTOCOL - 1}); "
                    f"same hypers applied to every one of P1..P{n_protocols}"
                ),
            }
        elif arm == "random":
            result = run_random_arm(
                truth, noisy_truth, initial_flat, total_observations, inference_seed,
                n_candidates=n_protocols * GRID_SIZE_PER_PROTOCOL,
                acquisition_protocols=acquisition_protocols,
            )
            result["pcn_acceptance"] = np.full(result["rounds"].shape[0], np.nan, dtype=np.float64)
            result["pcn_beta"] = np.full(result["rounds"].shape[0], np.nan, dtype=np.float64)
            extra = {"random_seed": inference_seed + 7}
        else:
            raise ValueError(f"unknown arm {arm!r}")

        assert np.all(np.isfinite(result["simple_regret"])), f"{family}/{arm}/{replicate}: non-finite regret"
        assert result["observed_flat"].shape[0] == total_observations
        record: dict[str, Any] = {
            "truth": truth.astype(np.float64),
            "protocol_index": protocol_index,
            "rounds": result["rounds"],
            "simple_regret": result["simple_regret"],
            "recommendation_flat": result["recommendation_flat"],
            "observed_flat": result["observed_flat"],
            "seconds_by_round": result["seconds_by_round"],
            "pcn_acceptance": result["pcn_acceptance"],
            "pcn_beta": result["pcn_beta"],
            "config_json": base_config(arm, extra),
            # M10 additive endpoints (task shared context "New endpoint
            # requirements"): present for ALL FOUR arms.
            "per_protocol_regret": result["per_protocol_regret"],
            "mean_snapshot": result["mean_snapshot"],
            "checkpoint_rounds": result["checkpoint_rounds"],
            # M13 additive endpoints (present for every arm; NaN/-1-filled/
            # empty -- no-op -- for every pre-M13 family, since
            # acquisition_protocols is None there). For M13 PB-BAT,
            # "target_simple_regret"/"target_recommendation_flat" (protocols
            # 0..3 only) are the BINDING primary endpoints -- the plain
            # "simple_regret"/"recommendation_flat" above are argmax'd over
            # all 10 protocols and are NOT the M13 result to read.
            "ess_by_round": result["ess_by_round"],
            "target_simple_regret": result["target_simple_regret"],
            "target_recommendation_flat": result["target_recommendation_flat"],
            "adaptive_checkpoint_rounds": result["adaptive_checkpoint_rounds"],
            "adaptive_mean_snapshot": result["adaptive_mean_snapshot"],
            "adaptive_variance_snapshot": result["adaptive_variance_snapshot"],
            "adaptive_per_target_rmse": result["adaptive_per_target_rmse"],
        }
        if arm in ARMS_WITH_POSTERIOR_MEAN:
            record[f"mean_probe_n{RMSE_PROBE_ROUND}"] = result["mean_probe"]
        if acquisition_protocols is not None:
            # M13 additive observation log (protocol, x, round): round=0 for
            # every warm-up observation (position < n0), round=1..(total-n0)
            # for adaptive observations (position - n0 + 1) -- derivable from
            # observed_flat + n0 alone, but recorded explicitly per the M13
            # binding spec's "observation log (protocol, x, round)"
            # requirement.
            obs_flat_arr = record["observed_flat"]
            protocol_col = obs_flat_arr // GRID_SIZE_PER_PROTOCOL
            x_col = obs_flat_arr % GRID_SIZE_PER_PROTOCOL
            position = np.arange(obs_flat_arr.shape[0])
            round_col = np.where(position < n0, 0, position - n0 + 1)
            record["observation_log"] = np.stack(
                [protocol_col, x_col, round_col], axis=1
            ).astype(np.int64)
        records[arm] = record
    return records


# ---------------------------------------------------------------------------
# CLI / orchestrator / worker
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="+", default=list(FAMILY_REGISTRY))
    parser.add_argument("--arms", nargs="+", default=list(ALL_ARMS))
    parser.add_argument("--replicates", type=int, required=True)
    parser.add_argument(
        "--replicate-start",
        type=int,
        default=0,
        help="First absolute replicate index r (same semantics as u13/u14).",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--gpus-per-worker", type=int, default=1)
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--total-observations", type=int, default=DEFAULT_TOTAL_OBSERVATIONS)
    parser.add_argument(
        "--particles",
        type=int,
        default=DEFAULT_PARTICLES,
        help=(
            "ONE particle count shared by BOTH shared_gpn and indep_gpn "
            "(fairness of budget between the two structures, not a "
            "particle-count ladder as in u14)."
        ),
    )
    parser.add_argument(
        "--fixed-hypers-json",
        nargs="+",
        default=[],
        metavar="FAMILY=PATH",
        help=(
            "One FAMILY=PATH token per family, pointing at that family's "
            "results/u15_comparison/single_fixed_hypers_<family>.json (from "
            "u15_fit_single_gp_hypers.py). Required when 'indep_single' is "
            "among --arms; must cover every family in --families."
        ),
    )
    parser.add_argument("--grid-source-json", type=Path, default=DEFAULT_GRID_SOURCE)
    parser.add_argument("--ess-fraction", type=float, default=0.65)
    parser.add_argument("--pcn-steps", type=int, default=48)
    parser.add_argument("--pcn-beta", type=float, default=0.30)
    parser.add_argument(
        "--pcn-mode",
        type=str,
        choices=list(PCN_MODES),
        default=DEFAULT_PCN_MODE,
        help=(
            "pCN rejuvenation kernel shared by BOTH GPN arms (shared_gpn, "
            "indep_gpn) -- see u15_protocol_backend.py's module docstring / "
            "PcnBetaState. Default 'segment-blocked' is the M7c-certified "
            "production config precommitted for M8 "
            "(U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-20 amendment / task "
            "shared context): within-round segmented per-block beta "
            "adaptation, warm-started across rounds within a replicate's "
            "trajectory (fresh per (arm, replicate), never across "
            "replicates), no forced every-round rejuvenation."
        ),
    )
    parser.add_argument("--noise-std", type=float, default=0.10)
    parser.add_argument("--kernel-jitter", type=float, default=1e-8)
    parser.add_argument(
        "--allow-large-local-particles",
        action="store_true",
        help=f"Bypass the local-particle safety ceiling ({MAX_SAFE_LOCAL_PARTICLES:,}/device).",
    )
    parser.add_argument(
        "--initial-condition",
        type=str,
        choices=["warm", "direct", "none", "battery", "direct8", "direct16"],
        default=None,
        help=(
            "M12 flag (U15_PROTOCOL_BANDITS_PLAN.md's 'M12: cross-depth "
            "warm-up' section): required by any selected family whose "
            "registry entry carries 'initial_condition_protocols' (PB-D24) "
            "-- 'warm' puts the initial design on the SIMPLE protocols "
            "(0-3), 'direct' on the TARGET protocols (4-7), always 2 grid "
            "points per protocol. M13 ADDITIVE: required by any family "
            "carrying 'initial_condition_obs' (PB-BAT) instead -- 'none' (no "
            "initial obs), 'battery' (the M13a screen's battery24 cell, 24 "
            "obs), 'direct8'/'direct16' (8/16 obs directly on the targets). "
            "Ignored (must be omitted) by every family with neither entry."
        ),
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
    # M12/M13 additive: any family requiring --initial-condition (its
    # registry entry carries EITHER "initial_condition_protocols" (PB-D24)
    # OR the M13-additive "initial_condition_obs" (PB-BAT) -- see
    # family_condition_names) must receive one, and the value given must be
    # one of THAT family's own valid names; every other family must NOT
    # receive the flag (there is nothing for it to select).
    needs_condition = [f for f in args.families if family_condition_names(FAMILY_REGISTRY[f]) is not None]
    if needs_condition and args.initial_condition is None:
        parser.error(
            f"--families {needs_condition} require --initial-condition "
            f"(choices per family: "
            f"{ {f: family_condition_names(FAMILY_REGISTRY[f]) for f in needs_condition} })"
        )
    no_condition = [f for f in args.families if family_condition_names(FAMILY_REGISTRY[f]) is None]
    if no_condition and args.initial_condition is not None:
        parser.error(
            f"--initial-condition was given but --families {no_condition} have no "
            "'initial_condition_protocols'/'initial_condition_obs' registry entry to select from"
        )
    if args.initial_condition is not None:
        mismatched = [
            f
            for f in needs_condition
            if args.initial_condition not in family_condition_names(FAMILY_REGISTRY[f])
        ]
        if mismatched:
            parser.error(
                f"--initial-condition={args.initial_condition!r} is not a valid choice for "
                f"--families {mismatched} (choices: "
                f"{ {f: family_condition_names(FAMILY_REGISTRY[f]) for f in mismatched} })"
            )
    # M9 additive: n0 (== initial design size) is now PER-FAMILY (4 for the
    # M8 library, 8 for M9's) -- validate against the LARGEST n0 among the
    # selected families (a single --total-observations value applies to
    # every family in one invocation).
    min_total_observations = max(
        family_n0(FAMILY_REGISTRY[f], args.initial_condition) for f in args.families
    )
    if not (min_total_observations <= args.total_observations <= N_MAX_U15):
        parser.error(
            f"--total-observations must be in [{min_total_observations},{N_MAX_U15}] "
            f"for --families={args.families}"
        )
    # M13 additive: the binding spec (U15_PROTOCOL_BANDITS_PLAN.md "M13") is
    # exactly 12 adaptive rounds one observation at a time -- for any family
    # with acquisition_protocols set (restricted-target UCB), the checkpoint
    # offsets (0,4,8,12) are n0-relative and self-correct regardless of
    # --total-observations, but a launch-script mistake that runs a
    # different number of adaptive rounds would silently under/overshoot the
    # preregistered n=12 checkpoint. Enforce it explicitly here rather than
    # relying on launch-script discipline.
    restricted_families = [f for f in args.families if family_acquisition_protocols(FAMILY_REGISTRY[f]) is not None]
    if restricted_families:
        expected_total = family_n0(FAMILY_REGISTRY[restricted_families[0]], args.initial_condition) + max(
            M13_ADAPTIVE_CHECKPOINT_OFFSETS
        )
        if args.total_observations != expected_total:
            parser.error(
                f"--total-observations={args.total_observations} does not match the M13 binding "
                f"spec of n0+{max(M13_ADAPTIVE_CHECKPOINT_OFFSETS)} adaptive rounds "
                f"(expected {expected_total}) for --families={restricted_families} "
                f"--initial-condition={args.initial_condition!r}"
            )
    if args.particles <= 0:
        parser.error("--particles must be positive")
    if not (0.0 < args.ess_fraction < 1.0):
        parser.error("--ess-fraction must be in (0,1)")
    if not (0.0 < args.pcn_beta < 1.0):
        parser.error("--pcn-beta must be in (0,1)")
    if args.pcn_mode in ("segment", "segment-blocked") and args.pcn_steps % PCN_SEGMENT_LENGTH != 0:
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

    gpn_arms_requested = [arm for arm in args.arms if arm in GPN_ARM_NAMES]
    if gpn_arms_requested:
        if args.particles % args.gpus_per_worker != 0:
            parser.error(
                f"--gpus-per-worker={args.gpus_per_worker} does not evenly divide "
                f"--particles={args.particles}"
            )
        local_particles = args.particles // args.gpus_per_worker
        if local_particles > MAX_SAFE_LOCAL_PARTICLES and not args.allow_large_local_particles:
            parser.error(
                f"--particles={args.particles:,} // --gpus-per-worker={args.gpus_per_worker} "
                f"= {local_particles:,} local particles per device, above the safety "
                f"ceiling of {MAX_SAFE_LOCAL_PARTICLES:,}. Increase --gpus-per-worker, "
                "or pass --allow-large-local-particles to override at your own risk."
            )
        if args.worker_shard is None:
            visible = resolve_visible_gpu_ids()
            needed = args.workers * args.gpus_per_worker
            if needed > len(visible):
                parser.error(
                    f"workers*gpus_per_worker={needed} exceeds visible GPUs={len(visible)} ({visible})"
                )

    if "indep_single" in args.arms:
        try:
            mapping = parse_fixed_hypers_tokens(args.fixed_hypers_json)
        except ValueError as exc:
            parser.error(str(exc))
            raise
        missing = [f for f in args.families if f not in mapping]
        if missing:
            parser.error(
                f"--fixed-hypers-json missing entries for families {missing}; "
                "'indep_single' requires one FAMILY=PATH token per family in --families"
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
        "--particles", str(args.particles),
        "--grid-source-json", str(args.grid_source_json),
        "--ess-fraction", str(args.ess_fraction),
        "--pcn-steps", str(args.pcn_steps),
        "--pcn-beta", str(args.pcn_beta),
        "--pcn-mode", args.pcn_mode,
        "--noise-std", str(args.noise_std),
        "--kernel-jitter", str(args.kernel_jitter),
        "--worker-shard", str(shard),
    ]
    if args.fixed_hypers_json:
        argv += ["--fixed-hypers-json", *args.fixed_hypers_json]
    if args.allow_large_local_particles:
        argv.append("--allow-large-local-particles")
    if args.initial_condition is not None:
        argv += ["--initial-condition", args.initial_condition]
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
            "particles": args.particles,
            "fixed_hypers_json": list(args.fixed_hypers_json),
            "grid_source_json": str(args.grid_source_json.resolve()),
            "ess_fraction": args.ess_fraction,
            "pcn_steps": args.pcn_steps,
            "pcn_beta": args.pcn_beta,
            "pcn_mode": args.pcn_mode,
            "noise_std": args.noise_std,
            "kernel_jitter": args.kernel_jitter,
            "allow_large_local_particles": args.allow_large_local_particles,
            "initial_condition": args.initial_condition,
        },
        # M9 additive: n0/n_candidates are now PER-FAMILY (see
        # family_n0/family_n_candidates) since a run may mix the M8
        # 4-protocol library with M9's 8-protocol one.
        "per_family": {
            family: {
                "n0": family_n0(FAMILY_REGISTRY[family], args.initial_condition),
                "n_candidates": family_n_candidates(FAMILY_REGISTRY[family]),
                "n_protocols": family_n_protocols(FAMILY_REGISTRY[family]),
            }
            for family in args.families
        },
        "rmse_probe_round": RMSE_PROBE_ROUND,
        "family_registry": FAMILY_REGISTRY,
        "library_hypers": {
            "amplitude": AMPLITUDE,
            "layer1_lengthscale": LAYER1_LENGTHSCALE,
            "layer2_lengthscale": LAYER2_LENGTHSCALE,
            "terminal_lengthscale": TERMINAL_LENGTHSCALE,
        },
        "seed_protocol": (
            "teacher_seed = 41000000 + 100000*family_index + 10*replicate; "
            "noise_seed = teacher_seed + 1; inference_seed = teacher_seed + 2."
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

    gpn_arms_requested = sorted({arm for arm in args.arms if arm in GPN_ARM_NAMES})
    needs_gpu = bool(gpn_arms_requested)
    protocol_backend = None
    if needs_gpu:
        import u15_protocol_backend as protocol_backend  # noqa: E402

        assert protocol_backend.N_MAX_U15 == N_MAX_U15, "u15_protocol_backend N_MAX_U15 drifted"
        # M8-default drift checks (unchanged).
        assert protocol_backend.N_CANDIDATES == N_CANDIDATES, "u15_protocol_backend N_CANDIDATES drifted"
        assert protocol_backend.N_PROTOCOLS == N_PROTOCOLS
        assert protocol_backend.GRID_SIZE_PER_PROTOCOL == GRID_SIZE_PER_PROTOCOL
        assert protocol_backend.PCN_MODES == PCN_MODES, "u15_protocol_backend PCN_MODES drifted"
        assert (
            protocol_backend.PCN_SEGMENT_LENGTH == PCN_SEGMENT_LENGTH
        ), "u15_protocol_backend PCN_SEGMENT_LENGTH drifted"
        # M9 drift checks (additive).
        assert protocol_backend.N_PROTOCOLS_M9 == N_PROTOCOLS_M9, "u15_protocol_backend N_PROTOCOLS_M9 drifted"
        assert protocol_backend.N_L2_TYPES_M9 == N_L2_TYPES_M9, "u15_protocol_backend N_L2_TYPES_M9 drifted"
        assert (
            protocol_backend.N_CANDIDATES_M9 == N_CANDIDATES_M9
        ), "u15_protocol_backend N_CANDIDATES_M9 drifted"
        # M13 drift checks (additive): RAMP_W_LIB_B must agree byte-for-byte
        # across every module that reproduces it (u15_protocol_bandits.py,
        # u15_protocol_backend.py -- see each module's own such assertion),
        # and the batch-conditioning warm-up size must agree with the M13a
        # screen's own BATCH_SIZE.
        assert np.array_equal(bandits.RAMP_W_LIB_B, protocol_backend.RAMP_W_LIB_B), (
            "RAMP_W_LIB_B drifted between u15_protocol_bandits and u15_protocol_backend"
        )
        assert M13_WARMUP_BATCH_SIZE == screen.BATCH_SIZE, (
            "u15_compare M13_WARMUP_BATCH_SIZE drifted from u15_posterior_screen.BATCH_SIZE"
        )
        assert bandits.SEED_BASE == SEED_BASE, (
            "u15_compare SEED_BASE drifted from u15_protocol_bandits.SEED_BASE"
        )
        assert bandits.FAMILY_INDEX_SEED_SPACING == FAMILY_INDEX_SEED_SPACING, (
            "u15_compare FAMILY_INDEX_SEED_SPACING drifted from "
            "u15_protocol_bandits.FAMILY_INDEX_SEED_SPACING"
        )
        default_spec = protocol_backend.ProtocolLibrarySpec()
        assert (
            default_spec.amplitude,
            default_spec.layer1_lengthscale,
            default_spec.layer2_lengthscale,
            default_spec.terminal_lengthscale,
        ) == (AMPLITUDE, LAYER1_LENGTHSCALE, LAYER2_LENGTHSCALE, TERMINAL_LENGTHSCALE), (
            "u15_protocol_backend.ProtocolLibrarySpec defaults drifted from "
            "u15_compare's local teacher-draw hyper constants"
        )

    shard = args.worker_shard
    run_dir = RUN_ROOT / args.run_name
    source = json.loads(args.grid_source_json.resolve().read_text(encoding="utf-8"))
    x = np.asarray(source["teacher"]["x"], dtype=np.float64)
    warped_x = np.asarray(source["teacher"]["warped_x"], dtype=np.float64)
    if len(x) != GRID_SIZE_PER_PROTOCOL:
        raise ValueError(f"expected the {GRID_SIZE_PER_PROTOCOL}-point U10 grid, got {len(x)}")

    fixed_hypers: dict[str, dict[str, float]] | None = None
    fixed_hypers_paths: dict[str, str] | None = None
    if "indep_single" in args.arms:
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

    # M9 additive: dicts keyed by the backend's own library-size parameter
    # (n_l2_types for shared_gpn, n_protocols for indep_gpn) -- one backend
    # is compiled per DISTINCT size actually needed among args.families,
    # not one fixed instance per arm (see run_replicate_all_arms's
    # docstring for why: a run may need both the M8 4-protocol library and
    # M9's 8-protocol one).
    shared_backends: dict[tuple[int, int, str, int], Any] = {}
    indep_backends: dict[tuple[int, tuple[int, ...] | None], Any] = {}
    if needs_gpu:
        import jax  # noqa: E402 -- deferred, CUDA_VISIBLE_DEVICES already fixed

        print(
            f"[worker {shard}] JAX {jax.__version__} backend={jax.default_backend()} "
            f"gpu_devices={len(jax.devices('gpu'))} "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} "
            f"gpn_arms={gpn_arms_requested} particles={args.particles} tasks={len(my_tasks)}",
            flush=True,
        )
        library_spec = protocol_backend.ProtocolLibrarySpec()
        # M9/M11 fix: (n_l1_types, n_l2_types, protocol_order) derived from
        # EVERY selected family's own architecture (family_n_l1_types/
        # family_n_l2_types/family_protocol_order), not just the families
        # that happen to carry explicit registry entries -- shared_gpn is
        # also run against the no-sharing control families (PB-IND/PB-B/
        # PB-IND8/PB-WIND16/PB-L2W-IND/PB-L2N-IND) as a mismatched-teacher
        # robustness test and needs an architecture-matched backend for
        # those too. M11 note: keying by n_l2_types ALONE (the pre-M11
        # scheme) is no longer sufficient -- PB-L2N has n_l2_types=4 (same
        # value as PB-A8) but a DIFFERENT n_l1_types (2 vs implicitly 2 --
        # actually equal here) and protocol_order ("l1_major" vs "l2_major"
        # for PB-A8); the full 3-tuple disambiguates every case.
        # M12 additive: the shared-backend key gains a 4th component
        # ``n_l3_types`` (0 for every pre-M12 family, 1 for PB-D24's
        # mixed_depth construction), and the indep-backend key gains
        # ``protocol_depths`` (``None`` for every pre-M12 family -- uniform
        # depth 3 -- else PB-D24's ``(2,2,2,2,4,4,4,4)``).
        needed_shared_keys = sorted({
            (family_n_l1_types(FAMILY_REGISTRY[f]), family_n_l2_types(FAMILY_REGISTRY[f]),
             family_protocol_order(FAMILY_REGISTRY[f]), family_n_l3_types(FAMILY_REGISTRY[f]))
            for f in args.families
        }, key=lambda k: (k[0], k[1], k[2], k[3]))
        # M13 additive: track ONE representative family per distinct
        # (n_protocols, protocol_depths) key (rather than a bare set) so the
        # indep_gpn construction loop below can look up whether that key's
        # family needs a per-protocol layer1-Cholesky override (PB-BAT) via
        # build_indep_protocol_layer1_cholesky -- every family sharing a key
        # must, by construction, want the identical override (only PB-BAT
        # currently sets one, and no other family collides with its
        # (10, (4,4,4,4,2,2,2,2,2,2)) key).
        indep_family_by_key: dict[tuple[int, tuple[int, ...] | None], str] = {}
        for f in args.families:
            key = (family_n_protocols(FAMILY_REGISTRY[f]), family_protocol_depths(FAMILY_REGISTRY[f]))
            indep_family_by_key.setdefault(key, f)
        needed_indep_keys = sorted(
            indep_family_by_key, key=lambda k: (k[0], k[1] is not None, k[1] or ())
        )
        if "shared_gpn" in gpn_arms_requested:
            for n_l1_types, n_l2_types, protocol_order, n_l3_types in needed_shared_keys:
                t0 = time.time()
                shared_backends[(n_l1_types, n_l2_types, protocol_order, n_l3_types)] = (
                    protocol_backend.SharedProtocolGpnBackend(
                        warped_x,
                        library_spec,
                        args.noise_std**2,
                        args.kernel_jitter,
                        args.particles,
                        args.pcn_steps,
                        pcn_mode=args.pcn_mode,
                        n_l2_types=n_l2_types,
                        protocol_order=protocol_order,
                        n_l1_types=n_l1_types,
                        n_l3_types=n_l3_types,
                        # M13 additive: n_l3_types==3 selects LIB-B (PB-BAT),
                        # which needs the known ramp grid -- mirrors
                        # u15_posterior_screen.py's run_worker wiring
                        # exactly (``ramp_w=(bandits.RAMP_W_LIB_B if n_l3 ==
                        # 3 else None)``).
                        ramp_w=(bandits.RAMP_W_LIB_B if n_l3_types == 3 else None),
                    )
                )
                print(
                    f"[worker {shard}] compiled shared_gpn backend "
                    f"n_l1_types={n_l1_types} n_l2_types={n_l2_types} "
                    f"protocol_order={protocol_order} n_l3_types={n_l3_types} "
                    f"particles={args.particles:,} pcn_mode={args.pcn_mode} "
                    f"seconds={time.time() - t0:.2f}",
                    flush=True,
                )
        if "indep_gpn" in gpn_arms_requested:
            for n_protocols, protocol_depths in needed_indep_keys:
                t0 = time.time()
                rep_family = indep_family_by_key[(n_protocols, protocol_depths)]
                # M13 additive: PB-BAT's protocol_layer1_cholesky override
                # (its two ramp protocols S_B/S_C get their OWN first-layer
                # factor, evaluated at RAMP_W_LIB_B, not the grid) -- None
                # for every other family, byte-identical to every pre-M13
                # caller.
                protocol_l1_chol = build_indep_protocol_layer1_cholesky(
                    rep_family, FAMILY_REGISTRY[rep_family], base, warped_x, library_spec,
                    args.kernel_jitter,
                )
                indep_backends[(n_protocols, protocol_depths)] = (
                    protocol_backend.IndependentProtocolGpnBackend(
                        warped_x,
                        library_spec,
                        args.noise_std**2,
                        args.kernel_jitter,
                        args.particles,
                        args.pcn_steps,
                        pcn_mode=args.pcn_mode,
                        n_protocols=n_protocols,
                        protocol_depths=protocol_depths,
                        protocol_layer1_cholesky=protocol_l1_chol,
                    )
                )
                print(
                    f"[worker {shard}] compiled indep_gpn backend n_protocols={n_protocols} "
                    f"protocol_depths={protocol_depths} "
                    f"particles={args.particles:,} pcn_mode={args.pcn_mode} "
                    f"seconds={time.time() - t0:.2f}",
                    flush=True,
                )
    else:
        print(f"[worker {shard}] CPU-only worker (no gpn_* arm requested) tasks={len(my_tasks)}", flush=True)

    started = time.time()
    for family, replicate in my_tasks:
        rep_started = time.time()
        records = run_replicate_all_arms(
            base,
            protocol_backend,
            shared_backends,
            indep_backends,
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
            args.pcn_mode,
            args.particles,
            args.run_name,
            fixed_hypers,
            fixed_hypers_paths,
            args.initial_condition,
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
