#!/usr/bin/env python3
"""U15 protocol-bandits backends: shared vs. independent operation-type sharing.

Implements the two learner backends precommitted in
``U15_PROTOCOL_BANDITS_PLAN.md`` ("Learners / comparison arms" and the task
shared context) for the depth-3, four-protocol joint arm space

    P1 = R.B.A,  P2 = R.C.A,  P3 = R.B.D,  P4 = R.C.D

on the shared 64-point (warped) candidate grid, joint arm space
``S = 4 x 64 = 256`` with flat index ``protocol*64 + x_index``.

Model (all layers RBF; precommitted hypers: amplitude 0.70 for every type,
layer-1 (A/D) lengthscale 1.0 on the fixed warped input, layer-2 (B/C) and
terminal (R) lengthscale 0.50, kernel_jitter 1e-8 throughout unless
overridden)::

    f_A, f_D ~ GP(0, K_1)                      on the 64-point warped grid
    f_B, f_C ~ GP(0, K_2)                      jointly at the 128 induced
                                                points [f_A-outputs, f_D-outputs]
                                                (A-block first)
    truth | (f_B, f_C) ~ GP(0, K_R)            jointly at the 256 penultimate
                                                outputs, protocol order
                                                P1, P2, P3, P4

Two learners are provided:

* ``SharedProtocolGpnBackend`` ("Protocol bandits"): ONE whitened state per
  TYPE (xi_A, xi_D each 64-dim; xi_B, xi_C each 128-dim; total whitened
  state width 384) shared by every protocol using that type.  The terminal
  type R is Rao-Blackwellised *jointly* over the pooled observations of all
  four protocols (one GP over the union of the 256 penultimate values,
  padded to ``N_MAX_U15 = 40``).  Because xi_A/xi_D/xi_B/xi_C are each
  reused by every protocol built from that type, the induced joint prior
  over the 256 points reproduces the teacher's law INCLUDING the
  cross-protocol covariances (e.g. Cov(g_P1(x), g_P2(x')) is nonzero
  through the shared A and R) -- the load-bearing property under test in
  self-test 1.
* ``IndependentProtocolGpnBackend``: four independent depth-3 whitened
  stacks (own xi_1/xi_2 per protocol, terminal RB per protocol on that
  protocol's own observations only) -- the ablation with no sharing.

Design choice for the independent path (documented per the task's item 3):
we do NOT instantiate four ``gpn_deep_backend.DeepGpnGpuBackend`` objects
directly, even though a depth-3 ``DeepGpnGpuBackend(amplitudes=0.70,
lengthscales=[1.0, 0.50, 0.50])`` is *distributionally* exactly one
protocol's independent stack.  The reason is capacity, not structure:
``DeepGpnGpuBackend`` hardcodes its padded-observation capacity to
``u11_exact_gpn_ucb_initial_design.N_MAX = 20`` (an import, not a
parameter), but U15's 40-observation joint budget can concentrate
adaptively on a single protocol (up to ~37 of the 40 total observations,
since the initial design gives only 1 observation to each of the other
three protocols) -- silently overflowing a capacity-20 backend in exactly
the adversarial-UCB tail case this program cares about.  U11/U12/U13/U14
production logic must not be modified (task shared context), so bumping
``DeepGpnGpuBackend``'s ``N_MAX`` is not an option either.  Instead,
``IndependentProtocolGpnBackend`` below reuses ``gpn_deep_backend``'s two
PURE, stateless helpers -- ``pushforward_h`` (the whitened-state -> hidden
-layer pushforward) and ``compute_chunk_size`` (the chunk-size search) --
called once per protocol inside one shared ``pmap``'d program, and pairs
them with this module's own Rao-Blackwellised terminal-layer tail sized to
``N_MAX_U15 = 40``. This is simpler than writing a from-scratch depth-3
implementation, safe against the capacity failure mode above, and still a
single JAX program (not four separate backend instances/pmaps).

Both backends expose the SAME public interface (duck-typed, matching the
U13/U14 backends): ``initialise``, ``loglik``, ``rejuvenate``,
``posterior_moments``, ``posterior_summary_extended``, ``host_particles``,
``shard_particles``, plus attributes ``n_particles``, ``local_particles``,
``n_devices``, ``grid_size``, ``n_candidates`` (= 256, the joint arm space),
``pcn_steps``.  Observations are always addressed by FLAT joint index in
``[0, 256)`` (``protocol*64 + x_index``); each backend's ``loglik``/
``rejuvenate``/``posterior_moments``/``posterior_summary_extended`` accept
padded arrays of width ``N_MAX_U15 = 40`` (own padding constants -- u11's
``N_MAX = 20`` and its ``assimilate``/``padded_observations`` are untouched
and unused here; see ``padded_observations_u15``/``assimilate_u15`` below,
pattern-copied from u11 with the capacity and flat-index change).

M7b remedy (binding; see the task shared context / this module's
``PCN_MODES``/``adapt_pcn_beta``/``PcnBetaState``): both backend
constructors take a ``pcn_mode`` keyword (``"fixed"`` | ``"adaptive"``
[default] | ``"adaptive-blocked"``) that selects the rejuvenation kernel.
``"fixed"`` and ``"adaptive"`` compile the SAME joint pCN kernel as before
M7b -- they differ only in what beta value the driver passes in (a fixed
``beta*sqrt(4/n)`` schedule vs a running host-side adapted value; see
``PcnBetaState``), so ``"fixed"`` reproduces the original M7 runs exactly.
``"adaptive-blocked"`` compiles a different kernel: one pCN step becomes a
sequential scan over 4 blocks (SharedProtocolGpnBackend: type blocks A, D,
B, C; IndependentProtocolGpnBackend: protocol blocks P1..P4), each with its
own adapted beta_k, each block's accept/reject computed from a freshly
recomputed likelihood. ``rejuvenate`` accepts/returns a scalar beta/
acceptance in joint modes and a length-``N_PCN_BLOCKS`` (4) array in
blocked mode.

M7c remedy (binding; see the 2026-08-20 amendment in
``U15_PROTOCOL_BANDITS_PLAN.md`` and this module's ``PCN_SEGMENT_LENGTH``/
``SegmentRejuvenationInfo``): M7b's diagnosis was that BETWEEN-round
adaptation (one beta update per round, after all ``pcn_steps`` pCN steps)
lags the concentrating posterior -- beta stays too large for most of any
one round's rejuvenation. Two more ``pcn_mode`` values compile a
WITHIN-round segmented kernel instead: ``"segment"`` (joint, single
running beta) and ``"segment-blocked"`` (per-type/per-protocol beta_k,
composing with the same 4-block structure as ``"adaptive-blocked"``).
Both split ``pcn_steps`` into consecutive segments of ``pcn_segment_length``
pCN steps (default ``PCN_SEGMENT_LENGTH = 8``; ``pcn_steps`` must be a
multiple of it -- enforced in both constructors), run each segment at a
FROZEN beta, then update beta before the next segment using ONLY that
just-finished segment's POPULATION-MEAN acceptance (summed via
``jax.lax.psum(..., axis_name="device")`` across every device before the
update, so the resulting beta is bit-identical on every device -- this is
what makes the justification below hold). Update rule (identical formula
to ``adapt_pcn_beta``, floor lowered): ``beta <- clip(beta *
exp(0.5*(seg_acc-0.23)), 0.002, 0.5)``.

Why this composition is still a valid SMC move step even though beta
changes mid-rejuvenation: each segment's kernel is an ordinary pCN sweep
with ONE fixed beta for its whole duration, hence exactly pi-invariant
(reversible w.r.t. the whitened prior, MH-corrected on the likelihood) for
that beta by the same argument as every other mode in this module. The
POPULATION-mean acceptance that decides the NEXT segment's beta is a sum
over all N particles -- an asymptotically deterministic, essentially
non-random quantity in the particle-count limit that every other mode's
own acceptance bookkeeping already relies on -- computed AFTER the
segment's particles have already been moved by that segment's own frozen,
pi-invariant kernel. So the beta chosen for segment k+1 is a
(near-)deterministic function of the ensemble state, not a per-particle
random choice entangled with any one particle's own move, and every
segment individually remains an exact pi-invariant Metropolis kernel for
the beta it actually used. Composing a finite sequence of pi-invariant
kernels (one per segment, each frozen for its own duration) is again
pi-invariant, so the FULL ``pcn_steps``-step rejuvenation targets the same
posterior as every other ``pcn_mode`` here -- segment-by-segment
adaptation only changes how fast beta tracks the concentrating posterior
WITHIN one round, never what the rejuvenation converges to.

``rejuvenate`` returns a ``SegmentRejuvenationInfo`` (not a plain
float/array) in these two modes, carrying the full per-segment beta/
acceptance trace (self-test/diagnostic use) plus the three scalars the
driver persists: ``beta_used_final_segment``/``last_segment_acceptance``
(the paired beta/acceptance actually used and measured in the LAST
segment -- the npz ``"pcn_beta"``/``"pcn_acceptance"`` values) and
``first_segment_acceptance`` (the npz ADDITIVE key
``"pcn_acceptance_first_segment"``, diagnosing how far off the round's
warm-started initial beta was). ``beta_next`` (the ADAPTED value after
the last segment's update) is what ``PcnBetaState`` carries forward to
warm-start the FIRST segment of the NEXT round -- deliberately not the
same value as ``beta_used_final_segment``, since by the time the next
round starts, the freshest adaptation (informed by the last segment's own
acceptance) is the better starting point, while the persisted diagnostic
pair must describe what was actually run, not what will be run next.

Both classes' constructors additionally accept a ``pcn_segment_length``
keyword (default ``PCN_SEGMENT_LENGTH``), purely a self-test hook: setting
it equal to ``pcn_steps`` collapses a round to ONE segment, i.e. one fixed
beta for the whole round with a single adaptation at the end -- the same
per-round contract as ``"adaptive-blocked"`` -- letting a self-test compare
"segment-blocked" directly against "adaptive-blocked" under identical
seeds. Production configs never pass it (default segments of 8).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

os.environ.setdefault("JAX_ENABLE_X64", "true")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402
import numpy as np  # noqa: E402

from u11_exact_gpn_ucb_initial_design import (  # noqa: E402
    EXTENDED_QUANTILE_LEVELS,
    c_schedule,  # noqa: F401  -- re-exported for driver convenience
    derive_stream_seed,
    normalize_logweights,
    rbf_covariance,
    stable_cholesky,
    systematic_resample,
)
from gpn_deep_backend import compute_chunk_size, pushforward_h  # noqa: E402

LOG2PI = math.log(2.0 * math.pi)

# ---------------------------------------------------------------------------
# Precommitted U15 constants (binding; see U15_PROTOCOL_BANDITS_PLAN.md).
# ---------------------------------------------------------------------------
N_MAX_U15 = 40
N_PROTOCOLS = 4
GRID_SIZE_PER_PROTOCOL = 64
N_CANDIDATES = N_PROTOCOLS * GRID_SIZE_PER_PROTOCOL  # 256

# Protocol library: P1=R.B.A, P2=R.C.A, P3=R.B.D, P4=R.C.D (protocol order
# throughout this module and its flat indexing: P1, P2, P3, P4).
PROTOCOL_LAYER1_TYPE = ("A", "A", "D", "D")
PROTOCOL_LAYER2_TYPE = ("B", "C", "B", "C")

# ---------------------------------------------------------------------------
# M9 8-protocol library (binding; U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-21
# "M9 (2026-08-21): 8-protocol scaling" section). L1 types A, D unchanged;
# L2 types B, C, G, H (four instead of two); terminal R shared by all 8.
# Protocol order is L2-MAJOR (for each L2 type in turn, [that type at A,
# that type at D]): P1=R.B.A, P2=R.B.D, P3=R.C.A, P4=R.C.D, P5=R.G.A,
# P6=R.G.D, P7=R.H.A, P8=R.H.D -- a DIFFERENT convention from the M8
# four-protocol library's L1-major order above (see
# ``pushforward_shared_h_general``'s docstring for why the two are not
# interchangeable at n_l2_types=2; M8's own construction path below is left
# completely untouched, so this section is purely additive).
N_L2_TYPES_M9 = 4
N_PROTOCOLS_M9 = 2 * N_L2_TYPES_M9  # 8
N_CANDIDATES_M9 = N_PROTOCOLS_M9 * GRID_SIZE_PER_PROTOCOL  # 512
PROTOCOL_LAYER1_TYPE_M9 = ("A", "D", "A", "D", "A", "D", "A", "D")
PROTOCOL_LAYER2_TYPE_M9 = ("B", "B", "C", "C", "G", "G", "H", "H")


# ---------------------------------------------------------------------------
# M10 16-protocol library (binding; U15_PROTOCOL_BANDITS_PLAN.md's
# 2026-08-22 "M10: wide layer-1 sharing" section). L1 types A, B (2, as
# always); L2 types C1..C8 (8, doubling M9's 4); terminal R shared by all
# 16. Protocol order is L1-MAJOR (a DIFFERENT convention from M9's
# L2-major order above): p = i*8 + (j-1) for i=0 -> A, i=1 -> B, j in
# 1..8 -- i.e. P0=C1.A, P1=C2.A, ..., P7=C8.A, P8=C1.B, ..., P15=C8.B. See
# ``pushforward_shared_h_general``'s ``protocol_order="l1_major"`` branch.
# ---------------------------------------------------------------------------
N_L2_TYPES_M10 = 8
N_PROTOCOLS_M10 = 2 * N_L2_TYPES_M10  # 16
N_CANDIDATES_M10 = N_PROTOCOLS_M10 * GRID_SIZE_PER_PROTOCOL  # 1024
GRID_SIZE_M10 = 2 * GRID_SIZE_PER_PROTOCOL * (1 + N_L2_TYPES_M10)  # 1152
PROTOCOL_LAYER1_TYPE_M10 = tuple(["A"] * 8 + ["B"] * 8)
PROTOCOL_LAYER2_TYPE_M10 = tuple([f"C{j}" for j in range(1, 9)] * 2)


# ---------------------------------------------------------------------------
# M11 (2026-08-22) 8-protocol libraries with arbitrary (n_l1_types,
# n_l2_types) -- U15_PROTOCOL_BANDITS_PLAN.md's "M11: widening LAYER-2
# sharing" section. Both families keep the joint space at 8 x 64 = 512 but
# trade layer-1 sharing width for layer-2 sharing width:
#
#   PB-L2W (index 108): n_l1_types=4 (A0..A3), n_l2_types=2 (C0,C1) -- each
#     layer-2 type is shared by 4 protocols (the wide, value-carrying
#     channel); layer-2 dimension 4*64=256.
#   PB-L2N (index 109): n_l1_types=2 (A0,A1), n_l2_types=4 (C0..C3) -- M9's
#     structure; layer-2 dimension 2*64=128.
#
# Protocol order for BOTH is the precommitted l1-major convention generalised
# to arbitrary n_l1_types: p = i*n_l2_types + j (i = layer-1 index, j =
# layer-2 index), matching M10's "l1_major" convention exactly at
# n_l1_types=2 -- see ``pushforward_shared_h_general_nl1``'s docstring.
# ---------------------------------------------------------------------------
N_L1_TYPES_L2W = 4
N_L2_TYPES_L2W = 2
N_PROTOCOLS_L2W = N_L1_TYPES_L2W * N_L2_TYPES_L2W  # 8
N_CANDIDATES_L2W = N_PROTOCOLS_L2W * GRID_SIZE_PER_PROTOCOL  # 512
GRID_SIZE_L2W = N_L1_TYPES_L2W * GRID_SIZE_PER_PROTOCOL * (1 + N_L2_TYPES_L2W)  # 768
PROTOCOL_LAYER1_TYPE_L2W = tuple(
    f"A{i}" for i in range(N_L1_TYPES_L2W) for _ in range(N_L2_TYPES_L2W)
)
PROTOCOL_LAYER2_TYPE_L2W = tuple(
    f"C{j}" for _ in range(N_L1_TYPES_L2W) for j in range(N_L2_TYPES_L2W)
)

N_L1_TYPES_L2N = 2
N_L2_TYPES_L2N = 4
N_PROTOCOLS_L2N = N_L1_TYPES_L2N * N_L2_TYPES_L2N  # 8
N_CANDIDATES_L2N = N_PROTOCOLS_L2N * GRID_SIZE_PER_PROTOCOL  # 512
GRID_SIZE_L2N = N_L1_TYPES_L2N * GRID_SIZE_PER_PROTOCOL * (1 + N_L2_TYPES_L2N)  # 640
PROTOCOL_LAYER1_TYPE_L2N = tuple(
    f"A{i}" for i in range(N_L1_TYPES_L2N) for _ in range(N_L2_TYPES_L2N)
)
PROTOCOL_LAYER2_TYPE_L2N = tuple(
    f"C{j}" for _ in range(N_L1_TYPES_L2N) for j in range(N_L2_TYPES_L2N)
)


# ---------------------------------------------------------------------------
# M12 (2026-08-22) mixed-depth "cross-depth warm-up" library
# (U15_PROTOCOL_BANDITS_PLAN.md's "M12: cross-depth warm-up" section):
# layer-1 types A1..A4 (fixed 64-grid, shared factor), ONE layer-2 type B
# and ONE layer-3 type C (each drawn JOINTLY at the concatenated 4*64=256
# induced points of the previous layer, A-index-major), terminal R pooled
# over all 8 protocols. Simple protocols 0-3 = R.A_i (depth 2, penultimate
# = h_A_i); target protocols 4-7 = R.C.B.A_i (depth 4, penultimate =
# h_C_i). Whitened state = 4 layer-1 blocks of width G (xi_A1..xi_A4) then
# ONE layer-2 block of width 4*G (xi_B) then ONE layer-3 block of width
# 4*G (xi_C): total 3*4*G = 768. Candidate space = 2*4*64 = 512 (simple
# then target, in that protocol order). PB-D24, family_index 112.
# ---------------------------------------------------------------------------
N_L1_TYPES_M12 = 4
N_SIMPLE_PROTOCOLS_M12 = N_L1_TYPES_M12  # 4 (protocols 0-3)
N_TARGET_PROTOCOLS_M12 = N_L1_TYPES_M12  # 4 (protocols 4-7)
N_PROTOCOLS_M12 = N_SIMPLE_PROTOCOLS_M12 + N_TARGET_PROTOCOLS_M12  # 8
N_CANDIDATES_M12 = N_PROTOCOLS_M12 * GRID_SIZE_PER_PROTOCOL  # 512
GRID_SIZE_M12 = 3 * N_L1_TYPES_M12 * GRID_SIZE_PER_PROTOCOL  # 768
PROTOCOL_DEPTHS_M12 = (2,) * N_SIMPLE_PROTOCOLS_M12 + (4,) * N_TARGET_PROTOCOLS_M12


# ---------------------------------------------------------------------------
# M13a (2026-08-27) posterior screen: two additive libraries built on top of
# the M12 mixed-depth machinery above (see U15_PROTOCOL_BANDITS_PLAN.md's
# "M12 outcome and the TRANSFER LAW" section and the u15_m13a_posterior_screen
# workflow's shared context). Both are selected via
# ``SharedProtocolGpnBackend(..., n_l3_types=K)`` for K in (2, 3) -- K=1
# remains the M12 PB-D24 path above, untouched.
#
# LIB-S ("siblings", PB-SIB, family_index 115): n_l1_types (6) UNIFORM
# depth-4 protocols -- the 4 D4-law targets T_i = R.C.B.A_i (i=1..4) PLUS 2
# "sibling" protocols U_j = R.C.B.A'_j (j=1..2) that share the ENTIRE
# downstream chain (B, C, R) with the targets and differ only in their
# layer-1 type -- the exact configuration the CPU design screen
# (u15_design_screen.py's "D4") found to transfer information efficiently
# (R^2_warm=0.677 there). n_l3_types=2. Candidate space 6*64=384, in
# layer-1-index order [T1..T4, U1, U2] (targets first, siblings after).
#
# LIB-B ("coverage battery", PB-BAT, family_index 114): M12's own 8-protocol
# mixed-depth library (4 simple depth-2, 4 target depth-4) PLUS two "ramp"
# protocols S_B = R.B.w, S_C = R.C.w evaluating the SHARED B/C types at a
# KNOWN, fixed calibration input w = linspace(-2,2,64) (part of the model
# for both teacher and learner -- never inferred, so it needs no extra
# whitened state). n_l3_types=3. Candidate space (2*4+2)*64=640, in the
# order [T1..T4 (target, from h_C), S1..S4 (simple, from h_A), S_B, S_C] --
# note this is TARGET-first, the OPPOSITE of PB-D24's own simple-first
# convention, per the workflow's explicit "[targets 256, simple 256, B(w)
# 64, C(w) 64]" precommitment.
#
# Both S_B and S_C are computed as the DETERMINISTIC GP conditional mean
# ("BLUP": best linear unbiased predictor) of B (resp. C) at w GIVEN the
# already-realised joint draw of B at the 256 A-outputs (resp. C at the 256
# B-outputs) -- NOT an independent extra-residual draw. This is the only
# construction consistent with "w needs no whitened state" (an actual joint
# 320-dim draw would need 64 more latent dimensions per stage) and with the
# self-test requirement that the teacher and learner reproduce the SAME
# joint law (a real residual would inflate the teacher's marginal variance
# of S_B/S_C above what a residual-free learner models, failing the
# variance-match self-test). Since h_B = chol_b @ xi_B, the standard GP
# regression "alpha" vector K_AA^{-1} h_B collapses to chol_b^{-T} @ xi_B
# (one triangular solve, no second one needed) -- see
# ``pushforward_shared_h_battery``.
#
# CONFIRM BEFORE USING battery24 RESULTS FOR THE M13 DECISION: consequently
# S_B/S_C do NOT carry the full amp^2=0.49 marginal prior variance every
# other candidate here gets. Var(S_B) = amp^2 - k_wA K_AA^{-1} k_Aw (the
# usual GP conditional-variance shrinkage against the 256-point A block;
# generically > 0 for this 0.50 lengthscale against a 4x64 grid), and
# likewise for Var(S_C) against the 256-point B block. This is the reading
# of the (self-contradictory) "drawn jointly at 320 points" / "w needs no
# whitened state" spec pair that this module implements -- treat S_B/S_C's
# "coverage" contribution as reduced-variance, not full-amplitude, when
# interpreting the battery24 screen.
# ---------------------------------------------------------------------------
RAMP_W_LIB_B = np.linspace(-2.0, 2.0, GRID_SIZE_PER_PROTOCOL)


# ---------------------------------------------------------------------------
# M7b remedy: adaptive + blocked pCN rejuvenation (binding; see the task
# shared context / U15_PROTOCOL_BANDITS_PLAN.md's M7 gate diagnosis). The M7
# calibration gate FAILED at both 16,384 and 65,536 particles because the
# FIXED beta schedule (still reachable via ``pcn_mode="fixed"``, for
# byte-for-byte reproducibility of the M7 runs) leaves pCN steps far too
# large once the n=40 posterior concentrates (onset n>=14-21): pCN
# acceptance collapsed to a median of ~0.03 by n=40 at BOTH particle counts.
# Only the rejuvenation kernel changes below -- teacher, seeds, UCB, the RB
# terminal layer, and the npz schema (beyond the additive keys documented at
# ``assimilate_u15`` and in ``u15_protocol_bandits.py``) are untouched.
# ---------------------------------------------------------------------------
PCN_MODES = ("fixed", "adaptive", "adaptive-blocked", "segment", "segment-blocked")
# SharedProtocolGpnBackend's 4 blocks are the type blocks A, D, B, C (in
# whitened-state column order); IndependentProtocolGpnBackend's 4 blocks are
# the per-protocol stacks P1..P4. Both backends have exactly 4 blocks under
# the M8 default library (n_l2_types=2 / n_protocols=4), so this module
# constant remains the default block count and every M8 caller that never
# passes a block count keeps using it unchanged. Under the M9 8-protocol
# library each backend has MORE blocks (SharedProtocolGpnBackend: 6 -- A, D,
# B, C, G, H; IndependentProtocolGpnBackend: 8 -- P1..P8) -- both backend
# classes expose their own actual block count as ``self.n_pcn_blocks``
# (computed from the library size passed to the constructor), and
# ``PcnBetaState`` takes a matching ``n_blocks`` keyword (default: this
# constant, so omitting it reproduces the pre-M9 behaviour exactly).
N_PCN_BLOCKS = 4
ADAPTIVE_BETA_INITIAL = 0.30
ADAPTIVE_BETA_TARGET_ACCEPTANCE = 0.23
ADAPTIVE_BETA_MIN = 0.01
ADAPTIVE_BETA_MAX = 0.50

# M7c remedy (binding; see this module's docstring's "M7c remedy" paragraph
# and the 2026-08-20 amendment in U15_PROTOCOL_BANDITS_PLAN.md): the
# within-round segmented pcn_mode values ("segment", "segment-blocked")
# split a round's pcn_steps into consecutive segments of this length (must
# divide pcn_steps evenly; enforced in both backend constructors), and use
# a LOWER beta floor than ADAPTIVE_BETA_MIN -- within-round adaptation can
# legitimately need to reach smaller step sizes than the old between-round
# schedule ever needed, since it now tracks the posterior as it
# concentrates mid-round rather than only once per round.
PCN_SEGMENT_LENGTH = 8
SEGMENT_BETA_MIN = 0.002


def _segment_beta_update(beta: jax.Array, acceptance: jax.Array) -> jax.Array:
    """Pure-JAX (traced) analogue of ``adapt_pcn_beta``, called ONLY inside
    the "segment"/"segment-blocked" pCN kernels' ``jax.lax.scan`` over
    segments (never host-side). Same formula as ``adapt_pcn_beta``, floor
    lowered to ``SEGMENT_BETA_MIN`` (see its comment). ``acceptance`` here
    is always the POPULATION-mean acceptance of the just-finished segment
    (already psum'd across every device before this is called), which is
    what makes every device compute the SAME beta for the next segment --
    see the module docstring's "M7c remedy" paragraph for why that
    determinism is what keeps each segment's kernel a valid pi-invariant
    Metropolis step for the beta it actually used.
    """
    updated = beta * jnp.exp(0.5 * (acceptance - ADAPTIVE_BETA_TARGET_ACCEPTANCE))
    return jnp.clip(updated, SEGMENT_BETA_MIN, ADAPTIVE_BETA_MAX)


def adapt_pcn_beta(beta: Any, acceptance: Any) -> np.ndarray:
    """Host-side (never jitted) pCN step-size update, precommitted exactly::

        beta <- clip(beta * exp(0.5 * (acceptance - 0.23)), 0.01, 0.5)

    ``beta``/``acceptance`` are elementwise -- pass Python floats for the
    ``"adaptive"`` mode's single running beta, or length-``N_PCN_BLOCKS``
    arrays for ``"adaptive-blocked"``'s per-block betas (identical formula,
    applied independently per block, no cross-block coupling). Pure numpy,
    called only between rejuvenations (beta is frozen for the 48 pCN steps
    of any one rejuvenation, so pCN invariance per round is untouched --
    adaptation only ever affects the NEXT rejuvenation's step size). Always
    returns an ``np.ndarray`` (0-d for scalar input); callers needing a
    Python float wrap with ``float(...)``.
    """
    beta_arr = np.asarray(beta, dtype=np.float64)
    acceptance_arr = np.asarray(acceptance, dtype=np.float64)
    updated = beta_arr * np.exp(0.5 * (acceptance_arr - ADAPTIVE_BETA_TARGET_ACCEPTANCE))
    return np.clip(updated, ADAPTIVE_BETA_MIN, ADAPTIVE_BETA_MAX)


@dataclass
class SegmentRejuvenationInfo:
    """Returned by ``rejuvenate`` INSTEAD of a plain float/array acceptance
    when ``pcn_mode in {"segment", "segment-blocked"}`` (M7c). Every field
    is a Python float for ``"segment"`` and a length-``N_PCN_BLOCKS`` numpy
    array for ``"segment-blocked"`` -- callers that only need a scalar npz
    field reduce with ``np.mean`` themselves (exactly as the pre-existing
    blocked modes' plain array acceptance is already reduced for its own
    scalar npz fields); nothing here requires branching on which mode
    produced it.

    * ``last_segment_acceptance`` / ``beta_used_final_segment``: the
      population-mean acceptance measured during, and the beta actually
      used by, THIS round's LAST segment -- a matched pair (this round's
      diagnostic "what happened"), persisted as ``"pcn_acceptance"`` /
      ``"pcn_beta"``.
    * ``first_segment_acceptance``: the population-mean acceptance of
      THIS round's FIRST segment (using the beta warm-started from the
      previous round) -- persisted as the additive key
      ``"pcn_acceptance_first_segment"``, diagnosing how far off the
      warm start was.
    * ``beta_next``: the ADAPTED beta after the last segment's update --
      NOT the same value as ``beta_used_final_segment`` -- this is what
      ``PcnBetaState.update`` stores to warm-start the FIRST segment of
      the NEXT round (this round's freshest information, never actually
      applied to any pCN step in this round).
    * ``beta_trace`` / ``acceptance_trace``: the full per-segment
      ``(n_segments,)`` (or ``(n_segments, N_PCN_BLOCKS)``) sequence of
      betas USED and population-mean acceptances MEASURED, one entry per
      segment, in round order -- self-test/diagnostic use only (e.g. M7c's
      self-test 2), never persisted to the production npz schema.
    """

    last_segment_acceptance: Any
    first_segment_acceptance: Any
    beta_used_final_segment: Any
    beta_next: Any
    beta_trace: np.ndarray
    acceptance_trace: np.ndarray


@dataclass
class PcnBetaState:
    """Host-side (never jitted) running pCN step-size state for ONE replicate
    trajectory -- lives in the driver/assimilate layer, passed into
    ``rejuvenate`` as a plain array/float argument every call (never baked
    into a jitted closure). Reset fresh at the start of every replicate: a
    single compiled backend instance is reused across many replicates by
    the driver's ``backend_cache``, but each replicate is its own
    independent SMC trajectory/inference stream, so the running beta must
    not leak across replicates.

    * ``mode="fixed"``: ``current(n)`` reproduces the ORIGINAL M7 schedule
      exactly, ``fixed_beta * min(1, sqrt(4/n))``; ``update`` is a no-op
      (the schedule depends only on ``n``, never on observed acceptance) --
      this is the path the M7b invariance self-test checks is unchanged
      from the pre-M7b code.
    * ``mode="adaptive"``: one scalar ``beta``, seeded at
      ``ADAPTIVE_BETA_INITIAL`` (0.30); ``update(acceptance)`` applies
      ``adapt_pcn_beta`` using ONLY that rejuvenation's own observed mean
      acceptance.
    * ``mode="adaptive-blocked"``: a length-``N_PCN_BLOCKS`` ``beta_blocks``
      array, one entry per block, each adapted independently from that same
      block's own observed acceptance.
    * ``mode="segment"`` (M7c): one scalar ``beta``, seeded and warm-started
      exactly like ``"adaptive"``'s -- the difference is entirely inside
      the backend's kernel (within-round segmented adaptation; see the
      module docstring's "M7c remedy" paragraph). ``update`` here receives
      a ``SegmentRejuvenationInfo`` (not a plain acceptance float) and
      stores its ``beta_next`` verbatim -- no formula applied at this
      layer, since the backend's kernel already ran the full per-segment
      adaptation in-graph.
    * ``mode="segment-blocked"`` (M7c): a length-``N_PCN_BLOCKS``
      ``beta_blocks`` array, warm-started exactly like
      ``"adaptive-blocked"``'s; ``update`` stores the
      ``SegmentRejuvenationInfo.beta_next`` array verbatim, same rationale
      as ``"segment"``.
    """

    mode: str
    fixed_beta: float
    beta: float = ADAPTIVE_BETA_INITIAL
    beta_blocks: np.ndarray | None = None
    # M9 additive field: the number of pCN blocks the PAIRED backend
    # actually uses (``backend.n_pcn_blocks``) -- defaults to the module
    # constant (4), so every pre-M9 caller (which never passes this) is
    # completely unaffected. A caller driving an M9-library backend
    # (SharedProtocolGpnBackend with n_l2_types=4, or
    # IndependentProtocolGpnBackend with n_protocols=8) must pass its
    # backend's own ``n_pcn_blocks`` here so ``beta_blocks``'s default shape
    # (used only in "adaptive-blocked"/"segment-blocked" mode) matches what
    # the backend's blocked pCN kernel actually expects.
    n_blocks: int = N_PCN_BLOCKS

    def __post_init__(self) -> None:
        if self.mode not in PCN_MODES:
            raise ValueError(f"unknown pcn_mode {self.mode!r}; choices are {PCN_MODES}")
        if self.beta_blocks is None:
            self.beta_blocks = np.full(self.n_blocks, ADAPTIVE_BETA_INITIAL, dtype=np.float64)

    def current(self, n_observed: int) -> float | np.ndarray:
        """The beta value to pass into THIS round's ``assimilate_u15`` call
        (only actually consumed by ``rejuvenate`` if resampling triggers
        this round; otherwise computed but unused, exactly as the original
        fixed-schedule driver code already did every round). For the two
        segment modes this is the STARTING beta for the round's first
        segment; the round's kernel adapts it further internally."""
        if self.mode == "fixed":
            return self.fixed_beta * min(1.0, math.sqrt(4.0 / n_observed))
        if self.mode in ("adaptive", "segment"):
            return self.beta
        return np.array(self.beta_blocks, copy=True, dtype=np.float64)

    def update(self, acceptance: Any) -> None:
        """Called ONLY when a rejuvenation actually happened this round
        (i.e. the caller's ``acceptance is not None``); updates the running
        state consumed by FUTURE rounds' ``current()`` calls. No-op in
        fixed mode. In ``"segment"``/``"segment-blocked"`` mode,
        ``acceptance`` is actually a ``SegmentRejuvenationInfo`` (not a
        plain float/array) -- see that dataclass's ``beta_next`` field."""
        if self.mode == "fixed":
            return
        if self.mode == "adaptive":
            self.beta = float(adapt_pcn_beta(self.beta, acceptance))
        elif self.mode == "adaptive-blocked":
            self.beta_blocks = np.asarray(
                adapt_pcn_beta(self.beta_blocks, acceptance), dtype=np.float64
            )
        elif self.mode == "segment":
            self.beta = float(np.asarray(acceptance.beta_next))
        else:  # "segment-blocked"
            self.beta_blocks = np.asarray(acceptance.beta_next, dtype=np.float64)


@dataclass(frozen=True)
class ProtocolLibrarySpec:
    """Operation-type-library hyperparameters (precommitted defaults).

    Every type shares one amplitude (0.70).  Layer-1 types (A, D) use
    ``layer1_lengthscale`` (1.0) on the fixed warped input; layer-2 types
    (B, C) use ``layer2_lengthscale`` (0.50) on the concatenated
    layer-1-output induced points; the terminal type R uses
    ``terminal_lengthscale`` (0.50) on the concatenated penultimate outputs
    of all four protocols.
    """

    amplitude: float = 0.70
    layer1_lengthscale: float = 1.0
    layer2_lengthscale: float = 0.50
    terminal_lengthscale: float = 0.50


# ---------------------------------------------------------------------------
# Pure pushforward functions (no closure state -- callable both inside a
# pmap'd closure and directly by external prior-predictive self-tests,
# following gpn_deep_backend.pushforward_h's precedent).
# ---------------------------------------------------------------------------


def pushforward_shared_h(
    state: jax.Array,
    layer1_cholesky: jax.Array,
    layer2_amplitude: float,
    layer2_lengthscale: float,
    jitter: float,
    grid_size: int,
    chunk_size: int,
) -> jax.Array:
    """Whitened per-TYPE state ``(P, 6*G)`` -> joint penultimate ``(P, 4*G)``.

    ``state`` columns, in order: ``xi_A(0:G)``, ``xi_D(G:2G)``,
    ``xi_B(2G:4G)``, ``xi_C(4G:6G)`` with ``G = grid_size`` (64).  Returns
    the 4*G-dim joint penultimate vector in protocol order P1, P2, P3, P4::

        P1 penultimate = B(A(x))  = h_B[:, 0:G]
        P2 penultimate = C(A(x))  = h_C[:, 0:G]
        P3 penultimate = B(D(x))  = h_B[:, G:2G]
        P4 penultimate = C(D(x))  = h_C[:, G:2G]

    ``layer1_cholesky`` is the SAME fixed ``(G, G)`` factor for both A and D
    (they share amplitude/lengthscale by precommitment) -- reused, not
    recomputed.  B and C get their own separate ``(2G, 2G)`` per-particle
    covariance/Cholesky (kept separate, not shared, even though their
    hypers are numerically equal in the precommitted spec: a future
    sharing-degree sweep, U15_PROTOCOL_BANDITS_PLAN.md's optional M9, could
    give them different hypers).  Chunked via ``jax.lax.map`` exactly as
    ``gpn_deep_backend.pushforward_h`` chunks its inner layers -- the same
    mandatory pattern for any ``(P, d, d)`` tensor, here ``d = 2*grid_size``
    (128) for the B/C stage.
    """
    G = grid_size
    total_particles = state.shape[0]
    layer1_chol_T = layer1_cholesky.T
    eye2g = jnp.eye(2 * G, dtype=state.dtype)
    sf2_b = layer2_amplitude**2
    sf2_c = layer2_amplitude**2
    ell_b = layer2_lengthscale
    ell_c = layer2_lengthscale

    def chunk_fn(state_chunk: jax.Array) -> jax.Array:
        xi_A = state_chunk[:, 0:G]
        xi_D = state_chunk[:, G : 2 * G]
        xi_B = state_chunk[:, 2 * G : 4 * G]
        xi_C = state_chunk[:, 4 * G : 6 * G]
        h_A = xi_A @ layer1_chol_T
        h_D = xi_D @ layer1_chol_T
        induced = jnp.concatenate([h_A, h_D], axis=1)  # (chunk, 2G)
        difference = induced[:, :, None] - induced[:, None, :]

        cov_b = sf2_b * jnp.exp(-0.5 * (difference / ell_b) ** 2) + jitter * eye2g[None, :, :]
        chol_b = jnp.linalg.cholesky(cov_b)
        h_B = jnp.einsum("pij,pj->pi", chol_b, xi_B)

        cov_c = sf2_c * jnp.exp(-0.5 * (difference / ell_c) ** 2) + jitter * eye2g[None, :, :]
        chol_c = jnp.linalg.cholesky(cov_c)
        h_C = jnp.einsum("pij,pj->pi", chol_c, xi_C)

        return jnp.concatenate(
            [h_B[:, 0:G], h_C[:, 0:G], h_B[:, G : 2 * G], h_C[:, G : 2 * G]], axis=1
        )

    if chunk_size >= total_particles:
        return chunk_fn(state)
    n_chunks = total_particles // chunk_size
    chunks = state.reshape(n_chunks, chunk_size, state.shape[-1])
    joint_chunks = jax.lax.map(chunk_fn, chunks)
    return joint_chunks.reshape(total_particles, 4 * G)


def pushforward_shared_h_general(
    state: jax.Array,
    layer1_cholesky: jax.Array,
    layer2_amplitude: float,
    layer2_lengthscale: float,
    jitter: float,
    grid_size: int,
    chunk_size: int,
    n_l2_types: int,
    protocol_order: str = "l2_major",
) -> jax.Array:
    """Generalisation of ``pushforward_shared_h`` to an arbitrary number of
    layer-2 types (``n_l2_types``), used by the M9 8-protocol library
    (``n_l2_types=4``: B, C, G, H) and any future sharing-degree sweep
    (U15_PROTOCOL_BANDITS_PLAN.md's optional M9 section). NOT used by the
    ``n_l2_types=2`` (M8) default construction path --
    ``SharedProtocolGpnBackend`` calls the ORIGINAL, byte-unchanged
    ``pushforward_shared_h`` in that case, so M8's self-test 1 regression
    check is unaffected by this function's existence.

    ``state`` columns, in order: ``xi_A(0:G)``, ``xi_D(G:2G)``, then
    ``n_l2_types`` blocks of width ``2*G`` each, one per layer-2 type in
    type order (e.g. for M9: ``xi_B(2G:4G)``, ``xi_C(4G:6G)``,
    ``xi_G(6G:8G)``, ``xi_H(8G:10G)``). Each layer-2 type gets its OWN
    separately-computed ``(2G,2G)`` covariance/Cholesky (never shared across
    types, even though every type has numerically identical hypers under
    the precommitted spec -- matching ``pushforward_shared_h``'s own
    precedent, a hook for a future divergent-hyper sweep), evaluated at the
    SAME concatenated ``[h_A, h_D]`` induced points as every other type.

    Output order depends on ``protocol_order``:

    * ``"l2_major"`` (default, M9's convention): for each layer-2 type j in
      order, ``[that type at A, that type at D]`` -- i.e. for M9's B,C,G,H:
      P1=B.A, P2=B.D, P3=C.A, P4=C.D, P5=G.A, P6=G.D, P7=H.A, P8=H.D,
      matching U15_PROTOCOL_BANDITS_PLAN.md's M9 section EXACTLY. This is a
      DIFFERENT convention from ``pushforward_shared_h``'s L1-major M8
      order (P1=B.A, P2=C.A, P3=B.D, P4=C.D) -- the two are NOT
      interchangeable at ``n_l2_types=2``, which is why the M8 construction
      path keeps calling the original function rather than this one.
    * ``"l1_major"`` (M10's convention, U15_PROTOCOL_BANDITS_PLAN.md's M10
      section: "index p = i*8 + (j-1) for i=0 -> A, i=1 -> B"): ALL layer-2
      types at A first (in type order), then all layer-2 types at D (=B in
      M10's naming) -- i.e. for M10's C1..C8: P0=C1.A, P1=C2.A, ...,
      P7=C8.A, P8=C1.D, P9=C2.D, ..., P15=C8.D. This is the SAME convention
      ``pushforward_shared_h`` uses at ``n_l2_types=2`` (P1=B.A, P2=C.A,
      P3=B.D, P4=C.D reads as A-block [B,C] then D-block [B,C]), generalised
      to any ``n_l2_types``.

    The default ``"l2_major"`` reproduces the pre-M10 M9 behaviour exactly
    (byte-identical call signature and output for any caller that never
    passes ``protocol_order``), so this parameter is purely additive.
    """
    G = grid_size
    total_particles = state.shape[0]
    layer1_chol_T = layer1_cholesky.T
    eye2g = jnp.eye(2 * G, dtype=state.dtype)
    sf2 = layer2_amplitude**2
    ell = layer2_lengthscale
    if protocol_order not in ("l2_major", "l1_major"):
        raise ValueError(f"protocol_order={protocol_order!r} must be 'l2_major' or 'l1_major'")

    def chunk_fn(state_chunk: jax.Array) -> jax.Array:
        xi_A = state_chunk[:, 0:G]
        xi_D = state_chunk[:, G : 2 * G]
        h_A = xi_A @ layer1_chol_T
        h_D = xi_D @ layer1_chol_T
        induced = jnp.concatenate([h_A, h_D], axis=1)  # (chunk, 2G)
        difference = induced[:, :, None] - induced[:, None, :]
        covariance = sf2 * jnp.exp(-0.5 * (difference / ell) ** 2) + jitter * eye2g[None, :, :]
        # MANDATORY shared-Cholesky reuse (M10 cost-control precommitment,
        # U15_PROTOCOL_BANDITS_PLAN.md's "Cost control" section): every one
        # of the n_l2_types layer-2 types is evaluated at the SAME induced
        # points with the SAME hypers, so `covariance` above is one and the
        # same matrix for all j -- factorise it ONCE per particle (chunk)
        # and reuse the single Cholesky factor for every type's independent
        # xi_j (the xi_j are independent whitened draws, so h_j = L @ xi_j
        # reproduces the exact joint law of n_l2_types i.i.d. GP draws,
        # exactly as one 8x-repeated factorisation would, just without
        # repeating the O(G^3) factorisation cost n_l2_types times).
        chol = jnp.linalg.cholesky(covariance)

        if protocol_order == "l1_major":
            a_parts = []
            d_parts = []
            for j in range(n_l2_types):
                xi_j = state_chunk[:, (2 + 2 * j) * G : (2 + 2 * j + 2) * G]
                h_j = jnp.einsum("pij,pj->pi", chol, xi_j)
                a_parts.append(h_j[:, 0:G])
                d_parts.append(h_j[:, G : 2 * G])
            return jnp.concatenate(a_parts + d_parts, axis=1)

        parts = []
        for j in range(n_l2_types):
            xi_j = state_chunk[:, (2 + 2 * j) * G : (2 + 2 * j + 2) * G]
            h_j = jnp.einsum("pij,pj->pi", chol, xi_j)
            parts.append(h_j[:, 0:G])
            parts.append(h_j[:, G : 2 * G])
        return jnp.concatenate(parts, axis=1)

    n_out = 2 * n_l2_types * G
    if chunk_size >= total_particles:
        return chunk_fn(state)
    n_chunks = total_particles // chunk_size
    chunks = state.reshape(n_chunks, chunk_size, state.shape[-1])
    joint_chunks = jax.lax.map(chunk_fn, chunks)
    return joint_chunks.reshape(total_particles, n_out)


def pushforward_shared_h_general_nl1(
    state: jax.Array,
    layer1_cholesky: jax.Array,
    layer2_amplitude: float,
    layer2_lengthscale: float,
    jitter: float,
    grid_size: int,
    chunk_size: int,
    n_l1_types: int,
    n_l2_types: int,
) -> jax.Array:
    """Further generalisation of ``pushforward_shared_h_general`` to an
    arbitrary number of layer-1 types (``n_l1_types``), used by the M11
    PB-L2W/PB-L2N families (U15_PROTOCOL_BANDITS_PLAN.md's "M11: widening
    LAYER-2 sharing" section). NOT used at ``n_l1_types=2`` --
    ``SharedProtocolGpnBackend`` keeps calling the byte-unchanged
    ``pushforward_shared_h``/``pushforward_shared_h_general`` in that case
    (dispatched in the constructor), so M8/M9/M10's regression self-test is
    completely unaffected by this function's existence.

    ``state`` columns, in order: ``n_l1_types`` layer-1 blocks of width
    ``G = grid_size`` each (``xi_0(0:G), xi_1(G:2G), ..., xi_{L1-1}``), then
    ``n_l2_types`` layer-2 blocks of width ``n_l1_types*G`` each, one per
    layer-2 type in type order. ``layer1_cholesky`` is the SAME fixed
    ``(G,G)`` factor reused for every one of the ``n_l1_types`` layer-1
    types (they all share amplitude/lengthscale by precommitment, exactly
    as A/D did before). Every layer-2 type is evaluated JOINTLY at the
    concatenation of ALL ``n_l1_types`` layer-1 outputs (layer-1-index-major,
    width ``n_l1_types*G``) -- so its covariance is the SAME
    ``(n_l1_types*G, n_l1_types*G)`` matrix for every ``j``, factorised
    ONCE per particle (chunk) and reused for all ``n_l2_types`` types'
    independent ``xi_j`` (the mandatory M10/M11 Cholesky-reuse
    precommitment, generalised).

    Output is in the precommitted l1-major protocol order
    ``p = i*n_l2_types + j`` (i = layer-1 index, j = layer-2 index): for
    each layer-1 index ``i`` in order, all ``n_l2_types`` layer-2 types'
    values AT that layer-1 type's outputs, in layer-2-type order. At
    ``n_l1_types=2`` this is EXACTLY ``pushforward_shared_h_general``'s
    ``protocol_order="l1_major"`` branch (verified by self-test 5's
    Cholesky-reuse-exactness check), but this function is never called at
    ``n_l1_types=2`` in production (see above).
    """
    G = grid_size
    total_particles = state.shape[0]
    layer1_chol_T = layer1_cholesky.T
    L1 = int(n_l1_types)
    l2_width = L1 * G
    eye_l2 = jnp.eye(l2_width, dtype=state.dtype)
    sf2 = layer2_amplitude**2
    ell = layer2_lengthscale
    l1_offset = L1 * G

    def chunk_fn(state_chunk: jax.Array) -> jax.Array:
        h_list = [
            state_chunk[:, i * G : (i + 1) * G] @ layer1_chol_T for i in range(L1)
        ]
        induced = jnp.concatenate(h_list, axis=1)  # (chunk, L1*G)
        difference = induced[:, :, None] - induced[:, None, :]
        covariance = sf2 * jnp.exp(-0.5 * (difference / ell) ** 2) + jitter * eye_l2[None, :, :]
        # MANDATORY shared-Cholesky reuse (M10/M11 cost-control
        # precommitment): every one of the n_l2_types layer-2 types shares
        # the SAME covariance -- factorise ONCE per particle (chunk) and
        # reuse for every type's independent xi_j.
        chol = jnp.linalg.cholesky(covariance)

        blocks_by_i: list[list[jax.Array]] = [[] for _ in range(L1)]
        for j in range(n_l2_types):
            xi_j = state_chunk[:, l1_offset + j * l2_width : l1_offset + (j + 1) * l2_width]
            h_j = jnp.einsum("pij,pj->pi", chol, xi_j)
            for i in range(L1):
                blocks_by_i[i].append(h_j[:, i * G : (i + 1) * G])
        out = []
        for i in range(L1):
            out.extend(blocks_by_i[i])
        return jnp.concatenate(out, axis=1)

    n_out = L1 * n_l2_types * G
    if chunk_size >= total_particles:
        return chunk_fn(state)
    n_chunks = total_particles // chunk_size
    chunks = state.reshape(n_chunks, chunk_size, state.shape[-1])
    joint_chunks = jax.lax.map(chunk_fn, chunks)
    return joint_chunks.reshape(total_particles, n_out)


def pushforward_shared_h_m12(
    state: jax.Array,
    layer1_cholesky: jax.Array,
    layer2_amplitude: float,
    layer2_lengthscale: float,
    jitter: float,
    grid_size: int,
    chunk_size: int,
    n_l1_types: int,
) -> jax.Array:
    """M12 mixed-depth pushforward (cross-depth warm-up library; see this
    module's "M12" constants block and U15_PROTOCOL_BANDITS_PLAN.md's "M12"
    section). ``state`` columns, in order: ``n_l1_types`` layer-1 blocks of
    width ``G`` each (``xi_A1(0:G), ..., xi_A{L1}``), then ONE layer-2 block
    of width ``L1*G`` (``xi_B``), then ONE layer-3 block of width ``L1*G``
    (``xi_C``) -- total width ``3*L1*G``.

    Algebra: ``h_A = [h_A1..h_A{L1}]`` (A-index-major, ``L1*G``-wide) is the
    fixed-grid layer-1 pushforward, reusing the SAME precomputed ``(G,G)``
    Cholesky for every layer-1 type. B is drawn JOINTLY at the ``L1*G``
    concatenated ``h_A`` points (ONE covariance/Cholesky, since amplitude/
    lengthscale are shared and identical for every "type" -- there is only
    one B here, unlike the multi-layer-2-type functions above): ``h_B =
    chol_B @ xi_B``, and ``h_B[i*G:(i+1)*G] = B(A_i(x))`` for each layer-1
    index ``i`` in the SAME order as ``h_A``. C is then drawn JOINTLY at the
    ``L1*G`` concatenated ``h_B`` points (a SECOND covariance/Cholesky, same
    hypers): ``h_C = chol_C @ xi_C``, ``h_C[i*G:(i+1)*G] = C(B(A_i(x)))``.

    Output (the penultimate values fed to the pooled terminal R) is
    ``concat(h_A, h_C)``, width ``2*L1*G`` -- protocol order is the
    SIMPLE set first (protocols 0..L1-1, penultimate ``h_A_i``, depth 2),
    then the TARGET set (protocols L1..2*L1-1, penultimate ``h_C_i``, depth
    4), matching ``U15_PROTOCOL_BANDITS_PLAN.md``'s M12 protocol-order
    precommitment exactly.
    """
    G = grid_size
    total_particles = state.shape[0]
    layer1_chol_T = layer1_cholesky.T
    L1 = int(n_l1_types)
    width = L1 * G
    eye = jnp.eye(width, dtype=state.dtype)
    sf2 = layer2_amplitude**2
    ell = layer2_lengthscale

    def chunk_fn(state_chunk: jax.Array) -> jax.Array:
        h_list = [state_chunk[:, i * G : (i + 1) * G] @ layer1_chol_T for i in range(L1)]
        h_A = jnp.concatenate(h_list, axis=1)  # (chunk, L1*G), A-index-major
        xi_B = state_chunk[:, width : 2 * width]
        xi_C = state_chunk[:, 2 * width : 3 * width]

        diff_A = h_A[:, :, None] - h_A[:, None, :]
        cov_b = sf2 * jnp.exp(-0.5 * (diff_A / ell) ** 2) + jitter * eye[None, :, :]
        chol_b = jnp.linalg.cholesky(cov_b)
        h_B = jnp.einsum("pij,pj->pi", chol_b, xi_B)  # (chunk, L1*G)

        diff_B = h_B[:, :, None] - h_B[:, None, :]
        cov_c = sf2 * jnp.exp(-0.5 * (diff_B / ell) ** 2) + jitter * eye[None, :, :]
        chol_c = jnp.linalg.cholesky(cov_c)
        h_C = jnp.einsum("pij,pj->pi", chol_c, xi_C)  # (chunk, L1*G)

        return jnp.concatenate([h_A, h_C], axis=1)  # (chunk, 2*L1*G)

    n_out = 2 * width
    if chunk_size >= total_particles:
        return chunk_fn(state)
    n_chunks = total_particles // chunk_size
    chunks = state.reshape(n_chunks, chunk_size, state.shape[-1])
    joint_chunks = jax.lax.map(chunk_fn, chunks)
    return joint_chunks.reshape(total_particles, n_out)


def pushforward_shared_h_lib_s(
    state: jax.Array,
    layer1_cholesky: jax.Array,
    layer2_amplitude: float,
    layer2_lengthscale: float,
    jitter: float,
    grid_size: int,
    chunk_size: int,
    n_l1_types: int,
) -> jax.Array:
    """LIB-S ("siblings", PB-SIB) pushforward: ``n_l1_types`` (6) UNIFORM
    depth-4 protocols sharing one B and one C layer, exactly
    ``pushforward_shared_h_m12``'s algebra generalised to an arbitrary
    ``n_l1_types`` with NO simple/depth-2 set. Reuses
    ``pushforward_shared_h_m12`` byte-for-byte (same state layout: n_l1_types
    layer-1 blocks, then one B block, then one C block, each width
    ``n_l1_types*grid_size``) and simply keeps only its ``h_C`` half
    (``concat(h_A, h_C)[:, width:2*width]``) -- every protocol here is depth
    4, so there is no separate depth-2 "simple" set to concatenate in front
    of it."""
    width = int(n_l1_types) * grid_size
    combined = pushforward_shared_h_m12(
        state,
        layer1_cholesky,
        layer2_amplitude,
        layer2_lengthscale,
        jitter,
        grid_size,
        chunk_size,
        n_l1_types,
    )
    return combined[:, width : 2 * width]


def pushforward_shared_h_battery(
    state: jax.Array,
    layer1_cholesky: jax.Array,
    layer2_amplitude: float,
    layer2_lengthscale: float,
    jitter: float,
    grid_size: int,
    chunk_size: int,
    n_l1_types: int,
    ramp_w: jax.Array,
) -> jax.Array:
    """LIB-B ("coverage battery", PB-BAT) pushforward: M12's mixed-depth
    algebra (``n_l1_types`` simple depth-2 protocols, ``n_l1_types`` target
    depth-4 protocols sharing one B and one C layer) PLUS two ramp
    evaluations ``S_B = R.B.w``, ``S_C = R.C.w`` at the KNOWN, fixed input
    ``ramp_w`` (width ``grid_size``) -- see this module's "M13a posterior
    screen" constants-block docstring for why these are the deterministic
    GP-conditional-mean ("BLUP") readouts, not extra-residual draws, and
    hence need no extra whitened state (``state`` is the SAME
    ``3*n_l1_types*grid_size``-wide layout as ``pushforward_shared_h_m12``).

    Output order (penultimate values fed to the pooled terminal R):
    ``concat(h_C, h_A, b_w, c_w)`` -- TARGET set first, then simple, then
    the two ramp blocks, width ``2*n_l1_types*grid_size + 2*grid_size``, per
    the workflow's explicit "[targets 256, simple 256, B(w) 64, C(w) 64]"
    precommitment (the OPPOSITE order from ``pushforward_shared_h_m12``'s
    own simple-first convention -- a deliberate, documented difference).
    """
    G = grid_size
    total_particles = state.shape[0]
    layer1_chol_T = layer1_cholesky.T
    L1 = int(n_l1_types)
    width = L1 * G
    eye = jnp.eye(width, dtype=state.dtype)
    sf2 = layer2_amplitude**2
    ell = layer2_lengthscale
    w = ramp_w

    def chunk_fn(state_chunk: jax.Array) -> jax.Array:
        h_list = [state_chunk[:, i * G : (i + 1) * G] @ layer1_chol_T for i in range(L1)]
        h_A = jnp.concatenate(h_list, axis=1)  # (chunk, width)
        xi_B = state_chunk[:, width : 2 * width]
        xi_C = state_chunk[:, 2 * width : 3 * width]

        diff_A = h_A[:, :, None] - h_A[:, None, :]
        cov_b = sf2 * jnp.exp(-0.5 * (diff_A / ell) ** 2) + jitter * eye[None, :, :]
        chol_b = jnp.linalg.cholesky(cov_b)
        h_B = jnp.einsum("pij,pj->pi", chol_b, xi_B)  # (chunk, width)

        diff_B = h_B[:, :, None] - h_B[:, None, :]
        cov_c = sf2 * jnp.exp(-0.5 * (diff_B / ell) ** 2) + jitter * eye[None, :, :]
        chol_c = jnp.linalg.cholesky(cov_c)
        h_C = jnp.einsum("pij,pj->pi", chol_c, xi_C)  # (chunk, width)

        # Deterministic BLUP readouts at the known ramp w: alpha = K_AA^{-1}
        # h = chol^{-T} chol^{-1} h = chol^{-T} xi (since h = chol @ xi) --
        # ONE triangular solve, no second one needed.
        alpha_B = jax.scipy.linalg.solve_triangular(
            jnp.swapaxes(chol_b, 1, 2), xi_B[..., None], lower=False
        )[..., 0]
        diff_Aw = h_A[:, :, None] - w[None, None, :]  # (chunk, width, G)
        cross_Aw = sf2 * jnp.exp(-0.5 * (diff_Aw / ell) ** 2)
        b_w = jnp.einsum("pij,pi->pj", cross_Aw, alpha_B)  # (chunk, G)

        alpha_C = jax.scipy.linalg.solve_triangular(
            jnp.swapaxes(chol_c, 1, 2), xi_C[..., None], lower=False
        )[..., 0]
        diff_Bw = h_B[:, :, None] - w[None, None, :]
        cross_Bw = sf2 * jnp.exp(-0.5 * (diff_Bw / ell) ** 2)
        c_w = jnp.einsum("pij,pi->pj", cross_Bw, alpha_C)  # (chunk, G)

        return jnp.concatenate([h_C, h_A, b_w, c_w], axis=1)  # (chunk, 2*width+2G)

    n_out = 2 * width + 2 * G
    if chunk_size >= total_particles:
        return chunk_fn(state)
    n_chunks = total_particles // chunk_size
    chunks = state.reshape(n_chunks, chunk_size, state.shape[-1])
    joint_chunks = jax.lax.map(chunk_fn, chunks)
    return joint_chunks.reshape(total_particles, n_out)


def shared_pcn_block_bounds_m12(grid_size: int, n_l1_types: int) -> tuple[tuple[int, int], ...]:
    """Blocked-pCN block boundaries for ``SharedProtocolGpnBackend``'s M12
    mixed-depth whitened state: ``n_l1_types`` fixed layer-1 blocks of width
    ``grid_size`` each, then ONE layer-2 (B) block and ONE layer-3 (C) block,
    each width ``n_l1_types*grid_size`` -- ``n_l1_types + 2`` blocks total
    (6 at the precommitted ``n_l1_types=4``)."""
    G = grid_size
    L1 = n_l1_types
    width = L1 * G
    bounds = [(i * G, (i + 1) * G) for i in range(L1)]
    bounds.append((L1 * G, L1 * G + width))
    bounds.append((L1 * G + width, L1 * G + 2 * width))
    return tuple(bounds)


def shared_pcn_block_bounds(
    grid_size: int, n_l2_types: int, n_l1_types: int = 2
) -> tuple[tuple[int, int], ...]:
    """Blocked-pCN block boundaries for ``SharedProtocolGpnBackend``'s
    whitened state, generalised from the hardcoded 4-block (A, D, B, C)
    tuple to an arbitrary number of layer-1 types (``n_l1_types``, M11
    additive, default 2 reproducing the pre-M11 signature/behaviour
    exactly) and layer-2 types: ``n_l1_types`` fixed layer-1 blocks of
    width ``grid_size`` each, then ``n_l2_types`` layer-2 blocks in type
    order, each width ``n_l1_types*grid_size``. At ``n_l1_types=2,
    n_l2_types=2`` this returns EXACTLY the same 4 tuples the pre-M9 code
    hardcoded literally (``((0,G),(G,2G),(2G,4G),(4G,6G))``) -- pure
    integer arithmetic, so M8's byte-reproducibility self-test is
    unaffected by using this helper in place of the old literal.
    """
    G = grid_size
    bounds = [(i * G, (i + 1) * G) for i in range(n_l1_types)]
    l2_width = n_l1_types * G
    start = n_l1_types * G
    for _ in range(n_l2_types):
        bounds.append((start, start + l2_width))
        start += l2_width
    return tuple(bounds)


# ---------------------------------------------------------------------------
# Rao-Blackwellised terminal-layer closures, generalising
# ExactGpnGpuBackend/DeepGpnGpuBackend's last-layer RB tail to an arbitrary
# padded-observation capacity (N_MAX_U15 = 40) and candidate count (256 for
# the pooled joint space; 64 for one protocol's own space in the
# independent path).  Line-for-line the same algebra as
# ``u11_exact_gpn_ucb_initial_design.ExactGpnGpuBackend``'s
# ``loglik_local``/``summary_extended_local``, parameterised instead of
# hardcoded, so this module never needs to touch u11/gpn_deep_backend.
# ---------------------------------------------------------------------------


def build_terminal_rb_functions(
    n_candidates: int,
    n_max: int,
    amplitude: float,
    lengthscale: float,
    noise_variance: float,
    jitter: float,
    chunk_size: int | None = None,
):
    """Return ``(loglik_from_h, moments_from_h, summary_extended_from_h)``.

    Each is a pure function of ``(h_last, obs_indices, y_padded, active[,
    truth_values])`` where ``h_last`` has shape ``(P, n_candidates)``.
    ``loglik_from_h`` and ``moments_from_h`` have no ``axis_name``
    dependency (safe to call directly, single- or multi-device).
    ``summary_extended_from_h`` uses ``jax.lax.pmin/pmax/psum`` with
    ``axis_name="device"`` for the global 42-step bisection exactly as
    ``gpn_deep_backend.DeepGpnGpuBackend``'s does, so it must be called
    from inside a ``pmap(..., axis_name="device")`` (a single-device pmap
    is a valid, if trivial, way to satisfy that when testing standalone).

    ``chunk_size`` sizes the ``jax.lax.map`` chunking of
    ``_conditional_mean_variance``'s ``(P, n_candidates, n_max)``-shaped
    cross-covariance/whitened-cross tensors (used by both
    ``moments_from_h`` and ``summary_extended_from_h``) -- the same
    mandatory pattern ``pushforward_shared_h``/``gpn_deep_backend.pushforward_h``
    already apply to their own ``(P, d, d)`` tensors. At U15's joint scale
    (``n_candidates=256``, ``n_max=40``) these buffers are ~8x larger per
    particle than anything U11/U14 exercised (``n_candidates<=64``,
    ``n_max<=20``, never chunked there because the un-chunked footprint
    was small enough): ~5 GiB per buffer at 65,536 local particles with
    multiple such buffers live at once, an OOM risk on a 16 GiB V100.
    ``chunk_size=None`` (or ``>= local particle count``) disables chunking
    (single call, matching the previous unchunked behaviour) -- callers
    should size it via ``compute_chunk_size`` as the other tensors here do.
    """
    sf2_sq = float(amplitude) ** 2
    ell2 = float(lengthscale)
    noise_var = float(noise_variance)
    jitter_const = float(jitter)
    eye_max = jnp.eye(n_max, dtype=jnp.float64)
    levels = jnp.asarray(EXTENDED_QUANTILE_LEVELS, dtype=jnp.float64)
    n_levels = levels.shape[0]
    rb_chunk_size = int(chunk_size) if chunk_size is not None else None

    def covariance_from_difference(difference: jax.Array) -> jax.Array:
        return sf2_sq * jnp.exp(-0.5 * (difference / ell2) ** 2)

    def loglik_from_h(
        h_last: jax.Array, obs_indices: jax.Array, y_padded: jax.Array, active: jax.Array
    ) -> jax.Array:
        z_obs = h_last[:, obs_indices]
        difference = z_obs[:, :, None] - z_obs[:, None, :]
        covariance = covariance_from_difference(difference)
        pair_mask = active[None, :, None] * active[None, None, :]
        covariance = covariance * pair_mask
        diagonal = (noise_var + jitter_const) * active + (1.0 - active)
        covariance = covariance + eye_max[None, :, :] * diagonal[None, :, None]
        cholesky = jnp.linalg.cholesky(covariance)
        rhs = jnp.broadcast_to(y_padded[None, :, None], (h_last.shape[0], n_max, 1))
        solved = jax.scipy.linalg.solve_triangular(cholesky, rhs, lower=True)[..., 0]
        quadratic = jnp.sum(solved * solved, axis=1)
        logdet = 2.0 * jnp.sum(jnp.log(jnp.diagonal(cholesky, axis1=1, axis2=2)), axis=1)
        return -0.5 * (quadratic + logdet + jnp.sum(active) * LOG2PI)

    def _conditional_mean_variance_chunk(
        h_chunk: jax.Array, obs_indices: jax.Array, y_padded: jax.Array, active: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        z_obs = h_chunk[:, obs_indices]
        difference_oo = z_obs[:, :, None] - z_obs[:, None, :]
        covariance = covariance_from_difference(difference_oo)
        pair_mask = active[None, :, None] * active[None, None, :]
        covariance = covariance * pair_mask
        diagonal = (noise_var + jitter_const) * active + (1.0 - active)
        covariance = covariance + eye_max[None, :, :] * diagonal[None, :, None]
        cholesky = jnp.linalg.cholesky(covariance)

        difference_xo = h_chunk[:, :, None] - z_obs[:, None, :]
        cross_covariance = covariance_from_difference(difference_xo)
        cross_covariance = cross_covariance * active[None, None, :]
        rhs = jnp.broadcast_to(y_padded[None, :, None], (h_chunk.shape[0], n_max, 1))
        intermediate = jax.scipy.linalg.solve_triangular(cholesky, rhs, lower=True)
        alpha = jax.scipy.linalg.solve_triangular(
            jnp.swapaxes(cholesky, 1, 2), intermediate, lower=False
        )[..., 0]
        conditional_mean = jnp.einsum("pmn,pn->pm", cross_covariance, alpha)
        whitened_cross = jax.scipy.linalg.solve_triangular(
            cholesky, jnp.swapaxes(cross_covariance, 1, 2), lower=True
        )
        conditional_variance = jnp.maximum(
            sf2_sq - jnp.sum(whitened_cross * whitened_cross, axis=1), 0.0
        )
        return conditional_mean, conditional_variance

    def _conditional_mean_variance(
        h_last: jax.Array, obs_indices: jax.Array, y_padded: jax.Array, active: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Chunked over particles via ``jax.lax.map`` (mandatory pattern for
        any ``(P, d, d)``-or-larger tensor here -- see ``build_terminal_rb_
        functions``'s ``chunk_size`` docstring paragraph). ``cholesky`` is
        NOT returned: both callers below (``moments_from_h``,
        ``summary_extended_from_h``) already discarded it, so keeping it
        out of the chunked/reassembled outputs avoids stacking a needless
        ``(P, n_max, n_max)`` tensor across chunks.
        """
        total_particles = h_last.shape[0]

        def chunk_fn(h_chunk: jax.Array) -> tuple[jax.Array, jax.Array]:
            return _conditional_mean_variance_chunk(h_chunk, obs_indices, y_padded, active)

        if rb_chunk_size is None or rb_chunk_size >= total_particles:
            return chunk_fn(h_last)
        n_chunks = total_particles // rb_chunk_size
        chunks = h_last.reshape(n_chunks, rb_chunk_size, h_last.shape[-1])
        mean_chunks, variance_chunks = jax.lax.map(chunk_fn, chunks)
        conditional_mean = mean_chunks.reshape(total_particles, n_candidates)
        conditional_variance = variance_chunks.reshape(total_particles, n_candidates)
        return conditional_mean, conditional_variance

    def moments_from_h(
        h_last: jax.Array,
        local_weights: jax.Array,
        obs_indices: jax.Array,
        y_padded: jax.Array,
        active: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        conditional_mean, conditional_variance = _conditional_mean_variance(
            h_last, obs_indices, y_padded, active
        )
        weighted_mean = jnp.sum(local_weights[:, None] * conditional_mean, axis=0)
        weighted_second = jnp.sum(
            local_weights[:, None] * (conditional_variance + conditional_mean * conditional_mean),
            axis=0,
        )
        weighted_within = jnp.sum(local_weights[:, None] * conditional_variance, axis=0)
        return weighted_mean, weighted_second, weighted_within

    def summary_extended_from_h(
        h_last: jax.Array,
        local_weights: jax.Array,
        obs_indices: jax.Array,
        y_padded: jax.Array,
        active: jax.Array,
        truth_values: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        conditional_mean, conditional_variance = _conditional_mean_variance(
            h_last, obs_indices, y_padded, active
        )
        conditional_sd = jnp.sqrt(jnp.maximum(conditional_variance, 1e-15))

        weighted_mean = jnp.sum(local_weights[:, None] * conditional_mean, axis=0)
        weighted_second = jnp.sum(
            local_weights[:, None] * (conditional_variance + conditional_mean * conditional_mean),
            axis=0,
        )
        weighted_within = jnp.sum(local_weights[:, None] * conditional_variance, axis=0)

        positive = local_weights[:, None] > 0.0
        lower_bound = jax.lax.pmin(
            jnp.min(
                jnp.where(positive, conditional_mean - 12.0 * conditional_sd, jnp.inf), axis=0
            ),
            axis_name="device",
        )
        upper_bound = jax.lax.pmax(
            jnp.max(
                jnp.where(positive, conditional_mean + 12.0 * conditional_sd, -jnp.inf), axis=0
            ),
            axis_name="device",
        )

        def mixture_cdf_single(threshold: jax.Array) -> jax.Array:
            standardized = (threshold[None, :] - conditional_mean) / conditional_sd
            local_cdf = jnp.sum(
                local_weights[:, None] * jax.scipy.special.ndtr(standardized), axis=0
            )
            return jax.lax.psum(local_cdf, axis_name="device")

        def mixture_cdf_batched(threshold: jax.Array) -> jax.Array:
            standardized = (
                threshold[:, None, :] - conditional_mean[None, :, :]
            ) / conditional_sd[None, :, :]
            local_cdf = jnp.sum(
                local_weights[None, :, None] * jax.scipy.special.ndtr(standardized), axis=1
            )
            return jax.lax.psum(local_cdf, axis_name="device")

        def mixture_quantiles_all_levels() -> jax.Array:
            low0 = jnp.broadcast_to(lower_bound[None, :], (n_levels, lower_bound.shape[0]))
            high0 = jnp.broadcast_to(upper_bound[None, :], (n_levels, upper_bound.shape[0]))

            def bisect_body(_, bounds):
                low, high = bounds
                midpoint = 0.5 * (low + high)
                global_cdf = mixture_cdf_batched(midpoint)
                below = global_cdf < levels[:, None]
                return (
                    jnp.where(below, midpoint, low),
                    jnp.where(below, high, midpoint),
                )

            low, high = jax.lax.fori_loop(0, 42, bisect_body, (low0, high0))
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

    return loglik_from_h, moments_from_h, summary_extended_from_h


# ---------------------------------------------------------------------------
# SharedProtocolGpnBackend
# ---------------------------------------------------------------------------


class SharedProtocolGpnBackend:
    """Protocol-bandits shared learner: one whitened state per TYPE.

    Under the M8 default library (``n_l2_types=2``): whitened per-particle
    state, width ``6*G = 384`` (``G = 64``): ``[xi_A(G), xi_D(G), xi_B(2G),
    xi_C(2G)]``. The terminal type R is Rao-Blackwellised jointly over the
    pooled 256-point candidate space.

    Under the M9 8-protocol library (``n_l2_types=4``, additive --
    U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-21 section): whitened state width
    ``10*G = 640``: ``[xi_A(G), xi_D(G), xi_B(2G), xi_C(2G), xi_G(2G),
    xi_H(2G)]``; the pooled candidate space is 512-wide, in the M9 L2-major
    protocol order (see ``pushforward_shared_h_general``). Both libraries
    share the identical class/kernel scaffolding below -- only the
    pushforward function, state width, candidate count, and blocked-pCN
    block layout depend on ``n_l2_types``; the ``n_l2_types=2`` path calls
    the ORIGINAL, byte-unchanged ``pushforward_shared_h`` and computes
    exactly the pre-M9 literal block bounds, so M8's self-test 1 regression
    is unaffected.
    """

    def __init__(
        self,
        warped_x: np.ndarray,
        library_spec: ProtocolLibrarySpec,
        noise_variance: float,
        kernel_jitter: float,
        n_particles: int,
        pcn_steps: int,
        *,
        pcn_mode: str = "adaptive",
        chunk_target_bytes: int = 256 * 1024 * 1024,
        pcn_segment_length: int | None = None,
        n_l2_types: int = 2,
        protocol_order: str = "l2_major",
        n_l1_types: int = 2,
        n_l3_types: int = 0,
        ramp_w: np.ndarray | None = None,
    ) -> None:
        devices = jax.devices("gpu")
        if not devices:
            raise RuntimeError("No JAX GPU devices are visible")
        if n_particles % len(devices):
            raise ValueError(
                f"particles={n_particles} must be divisible by devices={len(devices)}"
            )
        if pcn_mode not in PCN_MODES:
            raise ValueError(f"pcn_mode={pcn_mode!r} must be one of {PCN_MODES}")
        if protocol_order not in ("l2_major", "l1_major"):
            raise ValueError(
                f"protocol_order={protocol_order!r} must be 'l2_major' or 'l1_major'"
            )
        self.devices = devices
        self.n_devices = len(devices)
        self.n_particles = n_particles
        self.local_particles = n_particles // self.n_devices
        self.library_spec = library_spec
        G = int(warped_x.shape[0])
        if G != GRID_SIZE_PER_PROTOCOL:
            raise ValueError(f"expected a {GRID_SIZE_PER_PROTOCOL}-point grid, got {G}")
        if n_l2_types < 1:
            raise ValueError(f"n_l2_types={n_l2_types} must be >= 1")
        if n_l1_types < 1:
            raise ValueError(f"n_l1_types={n_l1_types} must be >= 1")
        if n_l3_types not in (0, 1, 2, 3):
            raise ValueError(f"n_l3_types={n_l3_types} must be 0, 1, 2, or 3")
        if n_l3_types in (1, 2, 3) and n_l2_types != 1:
            raise ValueError(
                "n_l3_types in (1, 2, 3) (M12 mixed-depth / M13a LIB-S / "
                "M13a LIB-B) requires n_l2_types=1 (ONE shared B type and "
                f"ONE shared C type), got n_l2_types={n_l2_types}"
            )
        # M9 additive generalisation: n_l2_types=2 (default) reproduces the
        # M8 four-protocol library exactly (grid_size=6*G=384,
        # n_candidates=N_CANDIDATES=256, byte-identical values below);
        # n_l2_types=4 gives the M9 eight-protocol library
        # (grid_size=10*G=640, n_candidates=N_CANDIDATES_M9=512). See the
        # class docstring. M10 additive: n_l2_types=8, protocol_order=
        # "l1_major" gives M10's 16-protocol library (n_candidates=1024) --
        # see pushforward_shared_h_general's docstring for the ordering
        # convention. protocol_order only matters when n_l2_types != 2 (the
        # n_l2_types==2 path below always calls the ORIGINAL
        # pushforward_shared_h, which is hardcoded to the M8 L1-major
        # ordering already, so a caller passing protocol_order="l2_major"
        # -- the default -- at n_l2_types==2 gets the untouched M8 path
        # regardless; only a HYPOTHETICAL n_l2_types==2, protocol_order=
        # "l2_major" combination on the *general* function would actually
        # differ from pushforward_shared_h, and no caller here ever
        # constructs that combination since n_l2_types==2 always takes the
        # dedicated fast path).
        # M11 additive: n_l1_types (default 2, reproducing every pre-M11
        # caller's behaviour byte-for-byte -- the n_l1_types==2 branches
        # below are UNCHANGED from pre-M11 code) generalises the number of
        # layer-1 types (previously hardcoded to 2, "A" and "D"). At
        # n_l1_types!=2 the joint space is n_l1_types*n_l2_types protocols
        # in the l1-major order p = i*n_l2_types + j (see
        # ``pushforward_shared_h_general_nl1``'s docstring) -- used by the
        # M11 PB-L2W (n_l1_types=4, n_l2_types=2) and PB-L2N (n_l1_types=2,
        # n_l2_types=4) families.
        self.n_l2_types = int(n_l2_types)
        self.n_l1_types = int(n_l1_types)
        self.n_l3_types = int(n_l3_types)
        # M12 additive: n_l3_types=1 selects the mixed-depth "cross-depth
        # warm-up" library (PB-D24) -- SIMPLE protocols 0..n_l1_types-1 at
        # depth 2 (penultimate = h_A_i) and TARGET protocols at depth 4
        # (penultimate = h_C_i, after ONE shared B and ONE shared C layer),
        # 2*n_l1_types protocols total.
        # M13a additive: n_l3_types=2 selects LIB-S (PB-SIB) -- n_l1_types
        # (6) UNIFORM depth-4 protocols, no simple set, candidate space
        # n_l1_types*G; n_l3_types=3 selects LIB-B (PB-BAT) -- M12's own
        # mixed-depth library PLUS two ramp protocols evaluating the shared
        # B/C types at the known ``ramp_w``, candidate space
        # (2*n_l1_types+2)*G. All three override the generic
        # n_protocols/grid_size/n_candidates/n_pcn_blocks formulas below
        # (which assume n_l2_types independent layer-2 TYPES, not a single
        # B followed by a single C) -- see pushforward_shared_h_m12/
        # pushforward_shared_h_lib_s/pushforward_shared_h_battery's
        # docstrings / this module's "M12"/"M13a posterior screen" constants
        # blocks.
        self.mixed_depth = self.n_l3_types in (1, 3)
        self.uniform_deep = self.n_l3_types == 2
        self.battery = self.n_l3_types == 3
        self.protocol_order = protocol_order
        self.n_protocols = self.n_l1_types * self.n_l2_types
        self.grid_size = self.n_l1_types * G * (1 + self.n_l2_types)  # whitened state width
        self.n_candidates = self.n_protocols * G
        # Blocked-pCN block count (n_l1_types layer-1 blocks, then one block
        # per L2 type) -- exposed unconditionally (regardless of pcn_mode)
        # so a driver can size PcnBetaState's beta_blocks correctly before
        # choosing a mode.
        self.n_pcn_blocks = self.n_l1_types + self.n_l2_types
        if self.n_l3_types == 1:  # M12 PB-D24
            self.n_protocols = 2 * self.n_l1_types
            self.grid_size = 3 * self.n_l1_types * G
            self.n_candidates = self.n_protocols * G
            self.n_pcn_blocks = self.n_l1_types + 2
        elif self.n_l3_types == 2:  # M13a LIB-S (PB-SIB)
            self.n_protocols = self.n_l1_types
            self.grid_size = 3 * self.n_l1_types * G
            self.n_candidates = self.n_protocols * G
            self.n_pcn_blocks = self.n_l1_types + 2
        elif self.n_l3_types == 3:  # M13a LIB-B (PB-BAT)
            self.n_protocols = 2 * self.n_l1_types + 2
            self.grid_size = 3 * self.n_l1_types * G
            self.n_candidates = self.n_protocols * G
            self.n_pcn_blocks = self.n_l1_types + 2
            self.ramp_w = jnp.asarray(
                RAMP_W_LIB_B if ramp_w is None else ramp_w, dtype=jnp.float64
            )
            if self.ramp_w.shape[0] != G:
                raise ValueError(
                    f"ramp_w has {self.ramp_w.shape[0]} points, expected {G}"
                )
        self.pcn_steps = pcn_steps
        # M7b remedy: "fixed" and "adaptive" both use the SAME joint pCN
        # kernel below (self.blocked=False) -- the two modes differ ONLY in
        # what beta VALUE the driver computes and passes into rejuvenate()
        # (a fixed sqrt(4/n) schedule vs a running adapted value), never in
        # this backend's kernel structure. Only "adaptive-blocked" changes
        # the kernel itself (sequential per-type-block sweeps below).
        self.pcn_mode = pcn_mode
        self.blocked = pcn_mode in ("adaptive-blocked", "segment-blocked")
        # M7c remedy: "segment"/"segment-blocked" additionally split each
        # rejuvenation's pcn_steps into within-round segments (module
        # docstring's "M7c remedy" paragraph). pcn_segment_length defaults
        # to the module constant; a self-test may override it (see the
        # module docstring's closing paragraph).
        self.segment_mode = pcn_mode in ("segment", "segment-blocked")
        if self.segment_mode:
            segment_length = (
                PCN_SEGMENT_LENGTH if pcn_segment_length is None else int(pcn_segment_length)
            )
            if segment_length <= 0 or pcn_steps % segment_length != 0:
                raise ValueError(
                    f"pcn_steps={pcn_steps} must be a positive multiple of "
                    f"pcn_segment_length={segment_length} in pcn_mode={pcn_mode!r}"
                )
            self.pcn_segment_length = segment_length
            self.n_pcn_segments = pcn_steps // segment_length
        self.particle_sharding = NamedSharding(Mesh(np.asarray(devices), ("device",)), P("device"))

        layer1_covariance = rbf_covariance(
            warped_x, library_spec.amplitude, library_spec.layer1_lengthscale
        )
        layer1_cholesky_np, layer1_jitter_used = stable_cholesky(layer1_covariance, kernel_jitter)
        self.layer1_jitter_used = layer1_jitter_used
        # ALL n_l1_types layer-1 types share amplitude/lengthscale by
        # precommitment on the SAME fixed grid -> ONE precomputed (G,G)
        # factor serves every one of them (named A/D for backward
        # compatibility with pre-M11 callers at n_l1_types==2).
        layer1_cholesky = jnp.asarray(layer1_cholesky_np, dtype=jnp.float64)
        self.layer1_cholesky_A = layer1_cholesky
        self.layer1_cholesky_D = layer1_cholesky
        self.layer1_cholesky = layer1_cholesky

        jitter_const = float(kernel_jitter)
        self._jitter_const = jitter_const
        self._layer2_amplitude = float(library_spec.amplitude)
        self._layer2_lengthscale = float(library_spec.layer2_lengthscale)

        # M9 additive: conservatively scale the memory target down as more
        # L2 types are added, so the chunk-size safety margin never shrinks
        # below what M9 already ran with. At n_l2_types=2 this reduces to
        # ``chunk_target_bytes`` exactly (int(chunk_target_bytes*2/2) ==
        # chunk_target_bytes), so compute_chunk_size is called with THE SAME
        # arguments as before -- byte-identical chunk_size_local for M8.
        # M10 note: the mandatory shared-Cholesky reuse (see
        # ``pushforward_shared_h_general``'s chunk_fn) means only ONE
        # (2G,2G) covariance/Cholesky pair is actually live per chunk
        # regardless of n_l2_types (down from n_l2_types pairs before the
        # reuse), so this formula is now MORE conservative than the true
        # footprint requires at n_l2_types>2 -- left unchanged anyway
        # (never loosened) both because it is still a safe, sufficient
        # margin and because loosening it would change ``chunk_size_local``
        # for the already-byte-reproducible M9 n_l2_types=4 path for no
        # correctness benefit (chunking never changes results, only
        # chunk_size_local's own value, which the M9 regression fixture
        # does not pin down independently of the run's output arrays, but
        # there is no reason to touch it).
        if self.n_l1_types == 2:
            # Pre-M11 chunk-sizing formula, left byte-identical at
            # n_l1_types==2 (its default) so M8/M9/M10 remain
            # byte-reproducible.
            layer2_chunk_target_bytes = int(chunk_target_bytes * 2 / max(2, self.n_l2_types))
            chunk_size_local = compute_chunk_size(
                self.local_particles, 2 * G, layer2_chunk_target_bytes
            )
        else:
            # M11 additive: the layer-2 covariance/Cholesky is now
            # (n_l1_types*G, n_l1_types*G) -- size the chunk off the ACTUAL
            # tensor dimension (compute_chunk_size's own contract), rather
            # than the pre-M11 formula's fixed 2*G assumption. Only one such
            # (n_l1_types*G)^2 buffer is live per chunk at a time (the
            # mandatory Cholesky-reuse precommitment), so chunk_target_bytes
            # is used directly (no extra conservative scaling needed).
            chunk_size_local = compute_chunk_size(
                self.local_particles, self.n_l1_types * G, chunk_target_bytes
            )
        self.chunk_size_local = chunk_size_local

        if self.n_l3_types >= 1:
            # M12/M13a: cross-depth warm-up / posterior-screen libraries --
            # see pushforward_shared_h_m12/pushforward_shared_h_lib_s/
            # pushforward_shared_h_battery's docstrings. Checked FIRST since
            # all three always have n_l1_types != 2 (4 or 6, precommitted)
            # and would otherwise fall into the n_l1_types!=2 ("else")
            # branch below, which calls the WRONG function
            # (pushforward_shared_h_general_nl1, which assumes n_l2_types
            # independent layer-2 TYPES rather than one shared B followed by
            # one shared C).
            if self.n_l3_types == 1:  # M12 PB-D24

                def pushforward(state: jax.Array) -> jax.Array:
                    return pushforward_shared_h_m12(
                        state,
                        layer1_cholesky,
                        self._layer2_amplitude,
                        self._layer2_lengthscale,
                        jitter_const,
                        G,
                        chunk_size_local,
                        self.n_l1_types,
                    )
            elif self.n_l3_types == 2:  # M13a LIB-S (PB-SIB)

                def pushforward(state: jax.Array) -> jax.Array:
                    return pushforward_shared_h_lib_s(
                        state,
                        layer1_cholesky,
                        self._layer2_amplitude,
                        self._layer2_lengthscale,
                        jitter_const,
                        G,
                        chunk_size_local,
                        self.n_l1_types,
                    )
            else:  # n_l3_types == 3, M13a LIB-B (PB-BAT)
                ramp_w_local = self.ramp_w

                def pushforward(state: jax.Array) -> jax.Array:
                    return pushforward_shared_h_battery(
                        state,
                        layer1_cholesky,
                        self._layer2_amplitude,
                        self._layer2_lengthscale,
                        jitter_const,
                        G,
                        chunk_size_local,
                        self.n_l1_types,
                        ramp_w_local,
                    )
        elif self.n_l1_types == 2 and self.n_l2_types == 2:
            # M8 byte-reproducible path: call the ORIGINAL, untouched
            # pushforward_shared_h exactly as before -- self-test 1's
            # regression check depends on this function never changing
            # behaviour or call signature.
            def pushforward(state: jax.Array) -> jax.Array:
                return pushforward_shared_h(
                    state,
                    layer1_cholesky,
                    self._layer2_amplitude,
                    self._layer2_lengthscale,
                    jitter_const,
                    G,
                    chunk_size_local,
                )
        elif self.n_l1_types == 2:
            # M9/M10 (and any future sharing-degree sweep): general
            # pushforward -- see pushforward_shared_h_general's docstring
            # for why this is a DIFFERENT function, not something reachable
            # from the n_l2_types==2 path above with a different argument.
            # ``self.protocol_order`` selects M9's "l2_major" (default) or
            # M10's "l1_major" convention.
            def pushforward(state: jax.Array) -> jax.Array:
                return pushforward_shared_h_general(
                    state,
                    layer1_cholesky,
                    self._layer2_amplitude,
                    self._layer2_lengthscale,
                    jitter_const,
                    G,
                    chunk_size_local,
                    self.n_l2_types,
                    self.protocol_order,
                )
        else:
            # M11: arbitrary n_l1_types (PB-L2W/PB-L2N). Protocol order is
            # always the l1-major convention generalised to n_l1_types (see
            # pushforward_shared_h_general_nl1's docstring); no other
            # protocol_order is meaningful here.
            if self.protocol_order != "l1_major":
                raise ValueError(
                    f"protocol_order={self.protocol_order!r} must be 'l1_major' "
                    f"when n_l1_types={self.n_l1_types} != 2"
                )

            def pushforward(state: jax.Array) -> jax.Array:
                return pushforward_shared_h_general_nl1(
                    state,
                    layer1_cholesky,
                    self._layer2_amplitude,
                    self._layer2_lengthscale,
                    jitter_const,
                    G,
                    chunk_size_local,
                    self.n_l1_types,
                    self.n_l2_types,
                )

        self._pushforward = pushforward

        # The pooled RB terminal tail's (P, 256, 40)/(P, 40, 256) tensors are
        # ~8x larger per particle than anything U11/U14 ever ran unchunked
        # (n_candidates<=64, n_max<=20 there); at the driver's default
        # particles=65536/gpus-per-worker=1 (local_particles=65536) a single
        # such buffer is ~5 GiB, an OOM risk on a 16 GiB V100 with several
        # live at once. Chunk it via the same jax.lax.map pattern as the
        # pushforward above -- sized conservatively using the LARGER of the
        # two tensor dimensions (n_candidates, n_max) as compute_chunk_size's
        # square-tensor assumption, which upper-bounds the true rectangular
        # footprint.
        rb_chunk_size_local = compute_chunk_size(
            self.local_particles, max(self.n_candidates, N_MAX_U15), chunk_target_bytes
        )
        self.rb_chunk_size_local = rb_chunk_size_local

        loglik_from_h, moments_from_h, summary_extended_from_h = build_terminal_rb_functions(
            n_candidates=self.n_candidates,
            n_max=N_MAX_U15,
            amplitude=library_spec.amplitude,
            lengthscale=library_spec.terminal_lengthscale,
            noise_variance=noise_variance,
            jitter=jitter_const,
            chunk_size=rb_chunk_size_local,
        )
        self._loglik_from_h = loglik_from_h
        self._moments_from_h = moments_from_h
        self._summary_extended_from_h = summary_extended_from_h

        def loglik_local(state, obs_indices, y_padded, active):
            return loglik_from_h(pushforward(state), obs_indices, y_padded, active)

        def initialise_local(key: jax.Array) -> jax.Array:
            return jax.random.normal(
                key, (self.local_particles, self.grid_size), dtype=jnp.float64
            )

        if pcn_mode == "segment":
            # M7c "segment" kernel: same joint (whole-384-dim) proposal as
            # "fixed"/"adaptive" below, but pcn_steps is split into
            # n_pcn_segments consecutive segments of pcn_segment_length
            # steps each; beta is frozen within a segment and adapted
            # between segments from that segment's POPULATION-mean
            # acceptance (psum'd across devices -- module docstring's "M7c
            # remedy" paragraph). Implemented as an OUTER lax.scan over
            # segments wrapping an INNER lax.scan over the segment's steps
            # (rather than the fori_loop used by the pre-M7c kernels) so
            # both the per-segment beta USED and the per-segment acceptance
            # MEASURED can be collected as scan outputs for
            # self-test/diagnostic use (SegmentRejuvenationInfo.beta_trace/
            # acceptance_trace).
            n_segments = self.n_pcn_segments
            segment_length = self.pcn_segment_length

            def pcn_local(state, loglik, key, obs_indices, y_padded, active, beta0):
                def pcn_step(carry, _):
                    current, current_loglik, state_key, beta = carry
                    shrink = jnp.sqrt(1.0 - beta * beta)
                    state_key, normal_key, uniform_key = jax.random.split(state_key, 3)
                    white = jax.random.normal(normal_key, current.shape, dtype=jnp.float64)
                    proposal = shrink * current + beta * white
                    proposal_loglik = loglik_local(proposal, obs_indices, y_padded, active)
                    accepted = jnp.log(
                        jax.random.uniform(uniform_key, (current.shape[0],), dtype=jnp.float64)
                    ) < (proposal_loglik - current_loglik)
                    current = jnp.where(accepted[:, None], proposal, current)
                    current_loglik = jnp.where(accepted, proposal_loglik, current_loglik)
                    return (current, current_loglik, state_key, beta), jnp.sum(accepted)

                def segment_body(carry, _):
                    current, current_loglik, state_key, beta = carry
                    (current, current_loglik, state_key, _), accepted_per_step = jax.lax.scan(
                        pcn_step,
                        (current, current_loglik, state_key, beta),
                        None,
                        length=segment_length,
                    )
                    local_accepted = jnp.sum(accepted_per_step)
                    global_accepted = jax.lax.psum(local_accepted, axis_name="device")
                    seg_acceptance = global_accepted / (segment_length * self.n_particles)
                    new_beta = _segment_beta_update(beta, seg_acceptance)
                    return (current, current_loglik, state_key, new_beta), (beta, seg_acceptance)

                (state, loglik, _, beta_final), (beta_trace, acceptance_trace) = jax.lax.scan(
                    segment_body, (state, loglik, key, beta0), None, length=n_segments
                )
                return state, loglik, beta_final, beta_trace, acceptance_trace
        elif pcn_mode == "segment-blocked":
            # M7c "segment-blocked" kernel: same per-type-block structure as
            # "adaptive-blocked" below, wrapped in the same outer/inner
            # lax.scan-over-segments structure as "segment" above, with a
            # length-N_PCN_BLOCKS beta_blocks state and per-block
            # population-mean segment acceptance.
            n_segments = self.n_pcn_segments
            segment_length = self.pcn_segment_length
            # M9 additive: generalised from the pre-M9 literal 4-tuple to
            # ``self.n_pcn_blocks`` blocks (identical values at
            # n_l2_types=2 -- see shared_pcn_block_bounds's docstring).
            block_bounds = (
                shared_pcn_block_bounds_m12(G, self.n_l1_types)
                if self.n_l3_types >= 1
                else shared_pcn_block_bounds(G, self.n_l2_types, self.n_l1_types)
            )
            n_blocks = len(block_bounds)

            def pcn_local(state, loglik, key, obs_indices, y_padded, active, beta_blocks0):
                def pcn_sweep(carry, _):
                    current, current_loglik, state_key, beta_blocks = carry
                    accepted_this_sweep = jnp.zeros(n_blocks, dtype=jnp.float64)
                    for k, (start, end) in enumerate(block_bounds):
                        state_key, normal_key, uniform_key = jax.random.split(state_key, 3)
                        block_current = current[:, start:end]
                        white = jax.random.normal(
                            normal_key, block_current.shape, dtype=jnp.float64
                        )
                        shrink_k = jnp.sqrt(1.0 - beta_blocks[k] * beta_blocks[k])
                        block_proposal = shrink_k * block_current + beta_blocks[k] * white
                        proposal = current.at[:, start:end].set(block_proposal)
                        proposal_loglik = loglik_local(proposal, obs_indices, y_padded, active)
                        accepted = jnp.log(
                            jax.random.uniform(
                                uniform_key, (current.shape[0],), dtype=jnp.float64
                            )
                        ) < (proposal_loglik - current_loglik)
                        block_new = jnp.where(accepted[:, None], block_proposal, block_current)
                        current = current.at[:, start:end].set(block_new)
                        current_loglik = jnp.where(accepted, proposal_loglik, current_loglik)
                        accepted_this_sweep = accepted_this_sweep.at[k].add(jnp.sum(accepted))
                    return (current, current_loglik, state_key, beta_blocks), accepted_this_sweep

                def segment_body(carry, _):
                    current, current_loglik, state_key, beta_blocks = carry
                    (
                        (current, current_loglik, state_key, _),
                        accepted_per_sweep,
                    ) = jax.lax.scan(
                        pcn_sweep,
                        (current, current_loglik, state_key, beta_blocks),
                        None,
                        length=segment_length,
                    )
                    local_accepted_blocks = jnp.sum(accepted_per_sweep, axis=0)
                    global_accepted_blocks = jax.lax.psum(
                        local_accepted_blocks, axis_name="device"
                    )
                    seg_acceptance_blocks = global_accepted_blocks / (
                        segment_length * self.n_particles
                    )
                    new_beta_blocks = _segment_beta_update(beta_blocks, seg_acceptance_blocks)
                    return (
                        (current, current_loglik, state_key, new_beta_blocks),
                        (beta_blocks, seg_acceptance_blocks),
                    )

                (
                    (state, loglik, _, beta_blocks_final),
                    (beta_blocks_trace, acceptance_blocks_trace),
                ) = jax.lax.scan(
                    segment_body, (state, loglik, key, beta_blocks0), None, length=n_segments
                )
                return state, loglik, beta_blocks_final, beta_blocks_trace, acceptance_blocks_trace
        elif self.blocked:
            # M7b "adaptive-blocked" kernel: one pCN step = a SEQUENTIAL scan
            # over the 4 type blocks (A, D, B, C, in whitened-state column
            # order), each proposing ONLY its own slice with its own beta_k
            # and accepting on the FULL likelihood ratio -- the full
            # pushforward is recomputed on every block update (touching all
            # 4 types' worth of covariance/Cholesky work even though only
            # one block's columns changed), a genuine 4x cost per sweep
            # versus the joint kernel below (which computes the pushforward
            # once per step). ``lax.fori_loop`` over ``pcn_steps`` SWEEPS,
            # each sweep a fixed (Python-unrolled, so `k` below is a static
            # int) sequence of 4 block updates, per the task's
            # implementation notes.
            # M9 additive: generalised from the pre-M9 literal 4-tuple to
            # ``self.n_pcn_blocks`` blocks (identical values at
            # n_l2_types=2 -- see shared_pcn_block_bounds's docstring).
            block_bounds = (
                shared_pcn_block_bounds_m12(G, self.n_l1_types)
                if self.n_l3_types >= 1
                else shared_pcn_block_bounds(G, self.n_l2_types, self.n_l1_types)
            )
            n_blocks = len(block_bounds)

            def pcn_local(state, loglik, key, obs_indices, y_padded, active, beta_blocks):
                shrink_blocks = jnp.sqrt(1.0 - beta_blocks * beta_blocks)

                def sweep_body(_, carry):
                    current, current_loglik, state_key, accepted_totals = carry
                    for k, (start, end) in enumerate(block_bounds):
                        state_key, normal_key, uniform_key = jax.random.split(state_key, 3)
                        block_current = current[:, start:end]
                        white = jax.random.normal(
                            normal_key, block_current.shape, dtype=jnp.float64
                        )
                        block_proposal = shrink_blocks[k] * block_current + beta_blocks[k] * white
                        proposal = current.at[:, start:end].set(block_proposal)
                        proposal_loglik = loglik_local(proposal, obs_indices, y_padded, active)
                        accepted = jnp.log(
                            jax.random.uniform(
                                uniform_key, (current.shape[0],), dtype=jnp.float64
                            )
                        ) < (proposal_loglik - current_loglik)
                        block_new = jnp.where(accepted[:, None], block_proposal, block_current)
                        current = current.at[:, start:end].set(block_new)
                        current_loglik = jnp.where(accepted, proposal_loglik, current_loglik)
                        accepted_totals = accepted_totals.at[k].add(jnp.sum(accepted))
                    return current, current_loglik, state_key, accepted_totals

                accepted_totals0 = jnp.zeros(n_blocks, dtype=jnp.float64)
                state, loglik, _, accepted_totals = jax.lax.fori_loop(
                    0,
                    self.pcn_steps,
                    sweep_body,
                    (state, loglik, key, accepted_totals0),
                )
                return state, loglik, accepted_totals / (self.pcn_steps * state.shape[0])
        else:

            def pcn_local(state, loglik, key, obs_indices, y_padded, active, beta):
                shrink = jnp.sqrt(1.0 - beta * beta)

                def body(_, carry):
                    current, current_loglik, state_key, accepted_total = carry
                    state_key, normal_key, uniform_key = jax.random.split(state_key, 3)
                    white = jax.random.normal(normal_key, current.shape, dtype=jnp.float64)
                    proposal = shrink * current + beta * white
                    proposal_loglik = loglik_local(proposal, obs_indices, y_padded, active)
                    accepted = jnp.log(
                        jax.random.uniform(uniform_key, (current.shape[0],), dtype=jnp.float64)
                    ) < (proposal_loglik - current_loglik)
                    current = jnp.where(accepted[:, None], proposal, current)
                    current_loglik = jnp.where(accepted, proposal_loglik, current_loglik)
                    return current, current_loglik, state_key, accepted_total + jnp.sum(accepted)

                state, loglik, _, accepted_total = jax.lax.fori_loop(
                    0,
                    self.pcn_steps,
                    body,
                    (state, loglik, key, jnp.asarray(0.0, dtype=jnp.float64)),
                )
                return state, loglik, accepted_total / (self.pcn_steps * state.shape[0])

        def moments_local(state, local_weights, obs_indices, y_padded, active):
            return moments_from_h(pushforward(state), local_weights, obs_indices, y_padded, active)

        def summary_extended_local(state, local_weights, obs_indices, y_padded, active, truth):
            return summary_extended_from_h(
                pushforward(state), local_weights, obs_indices, y_padded, active, truth
            )

        self._init = jax.pmap(initialise_local, devices=self.devices)
        self._loglik = jax.pmap(loglik_local, in_axes=(0, None, None, None), devices=self.devices)
        if self.segment_mode:
            # M7c: the segment kernels' between-segment beta update needs a
            # cross-device psum (module docstring's "M7c remedy" paragraph),
            # so (unlike the pre-M7c kernels' _pcn pmap) this one needs
            # axis_name="device".
            self._pcn = jax.pmap(
                pcn_local,
                in_axes=(0, 0, 0, None, None, None, None),
                axis_name="device",
                devices=self.devices,
            )
        else:
            self._pcn = jax.pmap(
                pcn_local, in_axes=(0, 0, 0, None, None, None, None), devices=self.devices
            )
        self._moments = jax.pmap(
            moments_local, in_axes=(0, 0, None, None, None), devices=self.devices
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
        self, latent: jax.Array, obs_indices: np.ndarray, y_padded: np.ndarray, active: np.ndarray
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
        beta: float | np.ndarray,
    ) -> tuple[jax.Array, jax.Array, float | np.ndarray | SegmentRejuvenationInfo]:
        """``beta`` is a scalar for ``pcn_mode in {"fixed","adaptive",
        "segment"}`` and a length-``N_PCN_BLOCKS`` array for
        ``pcn_mode in {"adaptive-blocked","segment-blocked"}`` (the
        driver's ``PcnBetaState.current()`` already returns the right
        shape). The returned acceptance mirrors that shape for
        ``pcn_mode in {"fixed","adaptive","adaptive-blocked"}``: a scalar
        mean acceptance for the joint kernel, or a length-``N_PCN_BLOCKS``
        array of per-block mean acceptances for the blocked kernel (mean
        taken over devices only, in both cases). For
        ``pcn_mode in {"segment","segment-blocked"}`` the return is instead
        a ``SegmentRejuvenationInfo`` (see that dataclass) -- its fields
        are already reduced over devices (index ``[0]`` below), never
        needing the ``np.mean(..., axis=0)`` the other two return shapes
        use, because every device computes the identical (psum'd)
        per-segment beta/acceptance trace by construction.
        """
        keys = jax.random.split(jax.random.PRNGKey(seed), self.n_devices)
        beta_arg = np.asarray(beta, dtype=np.float64)
        if self.segment_mode:
            latent, loglik, beta_final, beta_trace, acceptance_trace = self._pcn(
                latent, loglik, keys, obs_indices, y_padded, active, beta_arg
            )
            loglik.block_until_ready()
            # beta_final/beta_trace/acceptance_trace are bit-identical on
            # every device (psum'd inside the kernel -- see the module
            # docstring's "M7c remedy" paragraph), so device 0's copy is
            # the whole answer; no np.mean(..., axis=0) needed here.
            beta_trace_np = np.asarray(beta_trace)[0]
            acceptance_trace_np = np.asarray(acceptance_trace)[0]
            beta_final_np = np.asarray(beta_final)[0]
            info = SegmentRejuvenationInfo(
                last_segment_acceptance=acceptance_trace_np[-1],
                first_segment_acceptance=acceptance_trace_np[0],
                beta_used_final_segment=beta_trace_np[-1],
                beta_next=beta_final_np,
                beta_trace=beta_trace_np,
                acceptance_trace=acceptance_trace_np,
            )
            return latent, loglik, info
        latent, loglik, local_acceptance = self._pcn(
            latent, loglik, keys, obs_indices, y_padded, active, beta_arg
        )
        loglik.block_until_ready()
        if self.blocked:
            return latent, loglik, np.mean(np.asarray(local_acceptance), axis=0)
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
        result = self._moments(latent, local_weights, obs_indices, y_padded, active)
        mean_sum, second_sum, within_sum = [np.sum(np.asarray(v), axis=0) for v in result]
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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``(mean, variance, within_variance, quantiles, cdf_at_quantiles,
        pit)`` over all 256 joint candidates; ``quantiles``/``cdf_at_quantiles``
        have shape ``(10, 256)``, ``pit`` has shape ``(256,)``.
        """
        local_weights = weights.reshape(self.n_devices, self.local_particles)
        result = self._summary_extended(latent, local_weights, obs_indices, y_padded, active, truth)
        mean_sum, second_sum, within_sum = [np.sum(np.asarray(result[i]), axis=0) for i in range(3)]
        quantiles = np.asarray(result[3])[0]
        cdf_at_quantiles = np.asarray(result[4])[0]
        pit = np.asarray(result[5])[0]
        variance = np.maximum(second_sum - mean_sum * mean_sum, 0.0)
        return mean_sum, variance, within_sum, quantiles, cdf_at_quantiles, pit

    def host_particles(self, latent: jax.Array) -> np.ndarray:
        return np.asarray(latent).reshape(self.n_particles, self.grid_size)

    def shard_particles(self, particles: np.ndarray) -> jax.Array:
        shaped = np.asarray(particles, dtype=np.float64).reshape(
            self.n_devices, self.local_particles, self.grid_size
        )
        return jax.device_put(shaped, self.particle_sharding)

    def sample_prior_h(self, key: jax.Array, n_samples: int | None = None) -> np.ndarray:
        """Test utility: push ``n_samples`` fresh whitened prior draws to the
        joint ``n_candidates``-dim PENULTIMATE (pre-terminal-R) values.
        Eager, runs on the default device (no pmap sharding), calling the
        SAME pure pushforward closure (``self._pushforward`` -- either
        ``pushforward_shared_h`` at ``n_l2_types=2`` or
        ``pushforward_shared_h_general`` otherwise) used inside the
        production pmap'd closures.  Mirrors
        ``gpn_deep_backend.DeepGpnGpuBackend.sample_prior_h``.  Uses its OWN
        eager chunk size (not ``self.chunk_size_local``, which is sized for
        ``self.local_particles``) since ``n_samples`` here is independent of
        the compiled backend's particle count.
        """
        n = self.n_particles if n_samples is None else int(n_samples)
        state = jax.random.normal(key, (n, self.grid_size), dtype=jnp.float64)
        chunk_size = compute_chunk_size(n, self.n_l1_types * GRID_SIZE_PER_PROTOCOL, 256 * 1024 * 1024)
        if self.n_l3_types == 1:
            h_last = pushforward_shared_h_m12(
                state,
                self.layer1_cholesky_A,
                self._layer2_amplitude,
                self._layer2_lengthscale,
                self._jitter_const,
                GRID_SIZE_PER_PROTOCOL,
                chunk_size,
                self.n_l1_types,
            )
        elif self.n_l3_types == 2:
            h_last = pushforward_shared_h_lib_s(
                state,
                self.layer1_cholesky_A,
                self._layer2_amplitude,
                self._layer2_lengthscale,
                self._jitter_const,
                GRID_SIZE_PER_PROTOCOL,
                chunk_size,
                self.n_l1_types,
            )
        elif self.n_l3_types == 3:
            h_last = pushforward_shared_h_battery(
                state,
                self.layer1_cholesky_A,
                self._layer2_amplitude,
                self._layer2_lengthscale,
                self._jitter_const,
                GRID_SIZE_PER_PROTOCOL,
                chunk_size,
                self.n_l1_types,
                self.ramp_w,
            )
        elif self.n_l1_types == 2 and self.n_l2_types == 2:
            h_last = pushforward_shared_h(
                state,
                self.layer1_cholesky_A,
                self._layer2_amplitude,
                self._layer2_lengthscale,
                self._jitter_const,
                GRID_SIZE_PER_PROTOCOL,
                chunk_size,
            )
        elif self.n_l1_types == 2:
            h_last = pushforward_shared_h_general(
                state,
                self.layer1_cholesky_A,
                self._layer2_amplitude,
                self._layer2_lengthscale,
                self._jitter_const,
                GRID_SIZE_PER_PROTOCOL,
                chunk_size,
                self.n_l2_types,
                self.protocol_order,
            )
        else:
            h_last = pushforward_shared_h_general_nl1(
                state,
                self.layer1_cholesky_A,
                self._layer2_amplitude,
                self._layer2_lengthscale,
                self._jitter_const,
                GRID_SIZE_PER_PROTOCOL,
                chunk_size,
                self.n_l1_types,
                self.n_l2_types,
            )
        h_last.block_until_ready()
        return np.asarray(h_last)


# ---------------------------------------------------------------------------
# IndependentProtocolGpnBackend
# ---------------------------------------------------------------------------


def split_flat_observations_by_protocol(
    obs_indices: np.ndarray,
    y_padded: np.ndarray,
    active: np.ndarray,
    n_max_per_protocol: int = N_MAX_U15,
    grid_size: int = GRID_SIZE_PER_PROTOCOL,
    n_protocols: int = N_PROTOCOLS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Host-side (numpy) split of a pooled flat-index padded observation
    triple into per-protocol padded arrays, each shape
    ``(n_protocols, n_max_per_protocol)``.  ``n_max_per_protocol`` (40) is a
    safe bound: no single protocol can receive more observations than the
    total joint budget (40), so it never overflows regardless of how
    adaptive acquisition concentrates across protocols.
    """
    per_indices = np.zeros((n_protocols, n_max_per_protocol), dtype=np.int32)
    per_y = np.zeros((n_protocols, n_max_per_protocol), dtype=np.float64)
    per_active = np.zeros((n_protocols, n_max_per_protocol), dtype=np.float64)
    counts = np.zeros(n_protocols, dtype=np.int64)
    for slot in range(len(obs_indices)):
        if active[slot] <= 0.0:
            continue
        flat_index = int(obs_indices[slot])
        protocol = flat_index // grid_size
        local_index = flat_index % grid_size
        slot_p = int(counts[protocol])
        per_indices[protocol, slot_p] = local_index
        per_y[protocol, slot_p] = y_padded[slot]
        per_active[protocol, slot_p] = 1.0
        counts[protocol] += 1
    return per_indices, per_y, per_active


class IndependentProtocolGpnBackend:
    """``n_protocols`` independent depth-3 whitened GPN stacks under one
    joint interface (M8 default ``n_protocols=4``; M9 additive
    ``n_protocols=8`` -- U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-21 section).

    See the module docstring for why this reuses ``gpn_deep_backend``'s pure
    ``pushforward_h``/``compute_chunk_size`` helpers (not the
    ``DeepGpnGpuBackend`` class itself, whose hardcoded capacity-20 padding
    would silently overflow under U15's 40-observation adaptive budget).
    Whitened state width ``n_protocols * 2 * 64`` (each protocol a depth-3
    stack: one 64-dim layer-1 whitened state, one 64-dim layer-2 whitened
    state) -- ``512`` at the M8 default, ``1024`` at M9's 8 protocols.
    ``n_candidates = n_protocols * 64`` for interface parity with
    ``SharedProtocolGpnBackend`` (``256``/``512`` respectively), but every
    candidate's posterior is a function of that protocol's own state and
    observations only: the joint pCN step proposes all ``n_protocols``
    128-dim blocks at once (one vectorized isotropic whitened proposal
    covering the full state, cheaper than separate proposal draws) but then
    accepts/rejects EACH protocol block INDEPENDENTLY, using only that
    protocol's own log-likelihood delta -- genuinely equivalent to
    ``n_protocols`` independent pCN chains run inside one vectorized loop,
    since the protocols never interact statistically in this ablation (no
    shared types). This is deliberately NOT a single joint accept/reject
    decision built from the summed log-likelihood: that would still target
    the correct joint stationary distribution (a valid Metropolis kernel),
    but would couple the protocols' effective mixing/acceptance rates for
    reasons unrelated to the model, artificially depressing this arm's own
    inference quality relative to what truly separate chains achieve --
    exactly the failure mode this ablation exists to avoid, since
    ``indep_gpn`` is the no-sharing baseline shared_gpn is compared against.
    """

    def __init__(
        self,
        warped_x: np.ndarray,
        library_spec: ProtocolLibrarySpec,
        noise_variance: float,
        kernel_jitter: float,
        n_particles: int,
        pcn_steps: int,
        *,
        pcn_mode: str = "adaptive",
        chunk_target_bytes: int = 256 * 1024 * 1024,
        pcn_segment_length: int | None = None,
        n_protocols: int = N_PROTOCOLS,
        protocol_depths: tuple[int, ...] | None = None,
        protocol_layer1_cholesky: tuple[jax.Array, ...] | None = None,
    ) -> None:
        devices = jax.devices("gpu")
        if not devices:
            raise RuntimeError("No JAX GPU devices are visible")
        if n_particles % len(devices):
            raise ValueError(
                f"particles={n_particles} must be divisible by devices={len(devices)}"
            )
        if pcn_mode not in PCN_MODES:
            raise ValueError(f"pcn_mode={pcn_mode!r} must be one of {PCN_MODES}")
        self.devices = devices
        self.n_devices = len(devices)
        self.n_particles = n_particles
        self.local_particles = n_particles // self.n_devices
        self.library_spec = library_spec
        G = int(warped_x.shape[0])
        if G != GRID_SIZE_PER_PROTOCOL:
            raise ValueError(f"expected a {GRID_SIZE_PER_PROTOCOL}-point grid, got {G}")
        if n_protocols < 1:
            raise ValueError(f"n_protocols={n_protocols} must be >= 1")
        # M9 additive generalisation: n_protocols=4 (default) reproduces the
        # M8 four-protocol library exactly (grid_size=512, n_candidates=256,
        # byte-identical values below); n_protocols=8 gives M9's library
        # (grid_size=1024, n_candidates=512). See the class docstring.
        self.n_protocols = int(n_protocols)
        # M12 additive: ``protocol_depths`` (default None -> every protocol
        # depth 3, byte-identical to every pre-M12 caller) lets each
        # protocol have its OWN depth -- PB-D24's per-protocol-depth
        # independent learner: protocols 0..n_l1_types-1 (the SIMPLE set)
        # depth 2 (per-protocol state width G, a bare layer-1 whitened
        # state -- the terminal R is still Rao-Blackwellised, never
        # whitened), protocols n_l1_types..2*n_l1_types-1 (the TARGET set)
        # depth 4 (state width 3*G: layer-1, B, C whitened states), each on
        # its OWN 64 points -- no sharing of anything, R included (the
        # class docstring's "no-sharing ablation" contract, generalised to
        # mixed depth). ``self.depth`` (the old uniform-depth attribute) is
        # kept ONLY when every protocol shares one depth, for any external
        # caller that still reads it; mixed-depth construction leaves it
        # unset (``None``) since it is meaningless there.
        if protocol_depths is None:
            self.protocol_depths = tuple([3] * self.n_protocols)
        else:
            self.protocol_depths = tuple(int(d) for d in protocol_depths)
            if len(self.protocol_depths) != self.n_protocols:
                raise ValueError(
                    f"protocol_depths has {len(self.protocol_depths)} entries, "
                    f"expected n_protocols={self.n_protocols}"
                )
            if any(d < 2 for d in self.protocol_depths):
                raise ValueError(f"protocol_depths={self.protocol_depths}: every depth must be >= 2")
        self.depth = self.protocol_depths[0] if len(set(self.protocol_depths)) == 1 else None
        self.per_protocol_state_widths = tuple((d - 1) * G for d in self.protocol_depths)
        # Backward-compat scalar (meaningful only when every protocol shares
        # one depth/width, i.e. every pre-M12 caller); mixed-depth callers
        # must use ``self.per_protocol_state_widths``/``self._protocol_state_
        # bounds`` instead.
        self.per_protocol_state_width = (
            self.per_protocol_state_widths[0] if self.depth is not None else None
        )
        bounds: list[tuple[int, int]] = []
        start = 0
        for width_p in self.per_protocol_state_widths:
            bounds.append((start, start + width_p))
            start += width_p
        self._protocol_state_bounds = tuple(bounds)
        self.grid_size = start
        self.n_candidates = self.n_protocols * G  # joint interface parity
        # Blocked-pCN block count: one block per protocol (unconditional,
        # regardless of pcn_mode -- see SharedProtocolGpnBackend's analogous
        # attribute).
        self.n_pcn_blocks = self.n_protocols
        self.pcn_steps = pcn_steps
        # See SharedProtocolGpnBackend's analogous comment: "fixed" and
        # "adaptive" share the same joint kernel (self.blocked=False), only
        # "adaptive-blocked" switches to the sequential per-protocol-block
        # kernel below.
        self.pcn_mode = pcn_mode
        self.blocked = pcn_mode in ("adaptive-blocked", "segment-blocked")
        # M7c remedy: see SharedProtocolGpnBackend's analogous comment.
        self.segment_mode = pcn_mode in ("segment", "segment-blocked")
        if self.segment_mode:
            segment_length = (
                PCN_SEGMENT_LENGTH if pcn_segment_length is None else int(pcn_segment_length)
            )
            if segment_length <= 0 or pcn_steps % segment_length != 0:
                raise ValueError(
                    f"pcn_steps={pcn_steps} must be a positive multiple of "
                    f"pcn_segment_length={segment_length} in pcn_mode={pcn_mode!r}"
                )
            self.pcn_segment_length = segment_length
            self.n_pcn_segments = pcn_steps // segment_length
        self.particle_sharding = NamedSharding(Mesh(np.asarray(devices), ("device",)), P("device"))

        layer1_covariance = rbf_covariance(
            warped_x, library_spec.amplitude, library_spec.layer1_lengthscale
        )
        layer1_cholesky_np, layer1_jitter_used = stable_cholesky(layer1_covariance, kernel_jitter)
        self.layer1_jitter_used = layer1_jitter_used
        layer1_cholesky = jnp.asarray(layer1_cholesky_np, dtype=jnp.float64)
        self._layer1_cholesky = layer1_cholesky
        # M13a additive: a PER-PROTOCOL override of which (G,G) Cholesky
        # factor serves as that protocol's OWN first whitened layer --
        # defaults to the standard grid-based ``layer1_cholesky`` for every
        # protocol (byte-identical to every pre-M13a caller, which never
        # passes this). Used by LIB-B's (PB-BAT's) independent-learner
        # counterpart to give its two ramp protocols (private B/C copies
        # "evaluated at w only") their OWN first-layer factor -- the (G,G)
        # RBF Cholesky at amplitude/lengthscale (0.70, 0.50) evaluated at the
        # known ``RAMP_W_LIB_B`` -- instead of the grid-based one, since
        # ``pushforward_h``'s ``first_cholesky`` argument is a fully generic
        # (G,G) factor, not hardwired to any particular domain.
        if protocol_layer1_cholesky is None:
            self._protocol_layer1_cholesky = tuple([layer1_cholesky] * self.n_protocols)
        else:
            self._protocol_layer1_cholesky = tuple(
                jnp.asarray(c, dtype=jnp.float64) for c in protocol_layer1_cholesky
            )
            if len(self._protocol_layer1_cholesky) != self.n_protocols:
                raise ValueError(
                    f"protocol_layer1_cholesky has {len(self._protocol_layer1_cholesky)} "
                    f"entries, expected n_protocols={self.n_protocols}"
                )

        jitter_const = float(kernel_jitter)
        self._jitter_const = jitter_const
        # Sized off the DEEPEST protocol's inner-layer count (M12 additive;
        # at the pre-M12 uniform depth=3 default this is exactly 1, so the
        # array is byte-identical to before). Every entry has the same
        # numeric value (amplitude 0.70 / lengthscale 0.50, precommitted) --
        # a shallower protocol's own ``pushforward_h`` call below simply
        # never indexes past its own ``depth_p - 2`` inner layers, so a
        # longer-than-needed array is always safe.
        max_inner_layers = max(d - 2 for d in self.protocol_depths)
        inner_amplitudes = jnp.asarray(
            [library_spec.amplitude] * max_inner_layers, dtype=jnp.float64
        )
        inner_lengthscales = jnp.asarray(
            [library_spec.layer2_lengthscale] * max_inner_layers, dtype=jnp.float64
        )
        self._inner_amplitudes = inner_amplitudes
        self._inner_lengthscales = inner_lengthscales

        chunk_size_local = compute_chunk_size(self.local_particles, G, chunk_target_bytes)
        self.chunk_size_local = chunk_size_local

        # M12 additive: ONE pushforward closure per protocol, each closing
        # over its OWN (static) depth -- byte-identical to the old single
        # ``pushforward_one`` closure when every protocol shares depth 3
        # (every pre-M12 caller), since ``pushforward_fns[p]`` then calls
        # ``pushforward_h`` with the same ``self.depth=3`` argument for
        # every ``p``.
        def _make_pushforward(depth_p: int, chol_p: jax.Array):
            def fn(state_p: jax.Array) -> jax.Array:
                return pushforward_h(
                    state_p,
                    chol_p,
                    inner_amplitudes,
                    inner_lengthscales,
                    jitter_const,
                    G,
                    depth_p,
                    chunk_size_local,
                )

            return fn

        pushforward_fns = [
            _make_pushforward(d, c)
            for d, c in zip(self.protocol_depths, self._protocol_layer1_cholesky)
        ]
        self._pushforward_fns = tuple(pushforward_fns)

        # See SharedProtocolGpnBackend's analogous comment: chunk the pooled
        # RB tail's (P, n_candidates, n_max) tensors via jax.lax.map, sized
        # conservatively off the larger of the two dimensions. Here
        # n_candidates=G=64 (one protocol's own space) and n_max=40, so the
        # per-protocol footprint is smaller than the shared backend's pooled
        # 256-candidate tail, but moments_local/summary_extended_local below
        # loop over all 4 protocols and concatenate -- chunking keeps each
        # protocol's own tensors bounded too.
        rb_chunk_size_local = compute_chunk_size(
            self.local_particles, max(G, N_MAX_U15), chunk_target_bytes
        )
        self.rb_chunk_size_local = rb_chunk_size_local

        loglik_from_h, moments_from_h, summary_extended_from_h = build_terminal_rb_functions(
            n_candidates=G,
            n_max=N_MAX_U15,
            amplitude=library_spec.amplitude,
            lengthscale=library_spec.terminal_lengthscale,
            noise_variance=noise_variance,
            jitter=jitter_const,
            chunk_size=rb_chunk_size_local,
        )
        self._loglik_from_h = loglik_from_h
        self._moments_from_h = moments_from_h
        self._summary_extended_from_h = summary_extended_from_h
        # M12 additive: per-protocol (start, end) state-column bounds
        # (uniform width ``W = (depth-1)*G`` for every protocol at the
        # pre-M12 default, so ``starts[p]:ends[p]`` below is exactly
        # ``p*W:(p+1)*W`` in that case -- byte-identical arithmetic).
        starts = [bound[0] for bound in self._protocol_state_bounds]
        ends = [bound[1] for bound in self._protocol_state_bounds]
        pushforward_fns = self._pushforward_fns
        n_protocols = self.n_protocols

        def per_protocol_loglik_local(state, obs_indices_pp, y_padded_pp, active_pp):
            """``(n_protocols, P)`` -- each protocol's OWN log-likelihood,
            kept unsummed so ``pcn_local`` can accept/reject each protocol
            block independently (see the class docstring). ``loglik_local``
            below is just this summed over axis 0 -- no extra pushforward
            cost versus the old sum-only version, since computing the sum
            already required computing all ``n_protocols`` terms."""
            per_protocol = []
            for p in range(n_protocols):
                state_p = state[:, starts[p] : ends[p]]
                h_last_p = pushforward_fns[p](state_p)
                per_protocol.append(
                    loglik_from_h(h_last_p, obs_indices_pp[p], y_padded_pp[p], active_pp[p])
                )
            return jnp.stack(per_protocol, axis=0)

        def loglik_local(state, obs_indices_pp, y_padded_pp, active_pp):
            return jnp.sum(
                per_protocol_loglik_local(state, obs_indices_pp, y_padded_pp, active_pp),
                axis=0,
            )

        def initialise_local(key: jax.Array) -> jax.Array:
            return jax.random.normal(
                key, (self.local_particles, self.grid_size), dtype=jnp.float64
            )

        if pcn_mode == "segment":
            # M7c "segment" kernel: same joint (whole-512-dim proposal,
            # per-protocol-block accept/reject) structure as "adaptive"
            # below, wrapped in the same outer/inner lax.scan-over-segments
            # structure as SharedProtocolGpnBackend's "segment" kernel (see
            # its comment / the module docstring's "M7c remedy" paragraph).
            # The population for the segment's acceptance denominator here
            # is (segment_length * n_protocols * self.n_particles), summing
            # over protocol blocks too, exactly mirroring the pre-existing
            # "adaptive" kernel's own denominator below.
            n_segments = self.n_pcn_segments
            segment_length = self.pcn_segment_length

            def pcn_local(state, loglik, key, obs_indices_pp, y_padded_pp, active_pp, beta0):
                current_per_protocol_loglik0 = per_protocol_loglik_local(
                    state, obs_indices_pp, y_padded_pp, active_pp
                )

                def pcn_step(carry, _):
                    current, current_pp_loglik, state_key, beta = carry
                    shrink = jnp.sqrt(1.0 - beta * beta)
                    state_key, normal_key, uniform_key = jax.random.split(state_key, 3)
                    white = jax.random.normal(normal_key, current.shape, dtype=jnp.float64)
                    proposal = shrink * current + beta * white
                    proposal_pp_loglik = per_protocol_loglik_local(
                        proposal, obs_indices_pp, y_padded_pp, active_pp
                    )
                    uniforms = jax.random.uniform(
                        uniform_key, (n_protocols, current.shape[0]), dtype=jnp.float64
                    )
                    accepted = jnp.log(uniforms) < (proposal_pp_loglik - current_pp_loglik)
                    current_blocks = []
                    next_pp_loglik = []
                    for p in range(n_protocols):
                        accepted_p = accepted[p]
                        current_block = jnp.where(
                            accepted_p[:, None],
                            proposal[:, starts[p] : ends[p]],
                            current[:, starts[p] : ends[p]],
                        )
                        current_blocks.append(current_block)
                        next_pp_loglik.append(
                            jnp.where(accepted_p, proposal_pp_loglik[p], current_pp_loglik[p])
                        )
                    current = jnp.concatenate(current_blocks, axis=1)
                    current_pp_loglik = jnp.stack(next_pp_loglik, axis=0)
                    return (current, current_pp_loglik, state_key, beta), jnp.sum(accepted)

                def segment_body(carry, _):
                    current, current_pp_loglik, state_key, beta = carry
                    (
                        (current, current_pp_loglik, state_key, _),
                        accepted_per_step,
                    ) = jax.lax.scan(
                        pcn_step,
                        (current, current_pp_loglik, state_key, beta),
                        None,
                        length=segment_length,
                    )
                    local_accepted = jnp.sum(accepted_per_step)
                    global_accepted = jax.lax.psum(local_accepted, axis_name="device")
                    seg_acceptance = global_accepted / (
                        segment_length * n_protocols * self.n_particles
                    )
                    new_beta = _segment_beta_update(beta, seg_acceptance)
                    return (current, current_pp_loglik, state_key, new_beta), (
                        beta,
                        seg_acceptance,
                    )

                (
                    (state, final_pp_loglik, _, beta_final),
                    (beta_trace, acceptance_trace),
                ) = jax.lax.scan(
                    segment_body,
                    (state, current_per_protocol_loglik0, key, beta0),
                    None,
                    length=n_segments,
                )
                loglik = jnp.sum(final_pp_loglik, axis=0)
                return state, loglik, beta_final, beta_trace, acceptance_trace
        elif pcn_mode == "segment-blocked":
            # M7c "segment-blocked" kernel: same per-protocol-block
            # structure as "adaptive-blocked" below, wrapped in the same
            # outer/inner lax.scan-over-segments structure as
            # SharedProtocolGpnBackend's "segment-blocked" kernel.
            n_segments = self.n_pcn_segments
            segment_length = self.pcn_segment_length

            def pcn_local(state, loglik, key, obs_indices_pp, y_padded_pp, active_pp, beta_blocks0):
                current_per_protocol_loglik0 = per_protocol_loglik_local(
                    state, obs_indices_pp, y_padded_pp, active_pp
                )

                def pcn_sweep(carry, _):
                    current, current_pp_loglik, state_key, beta_blocks = carry
                    accepted_this_sweep = jnp.zeros(n_protocols, dtype=jnp.float64)
                    for p in range(n_protocols):
                        state_key, normal_key, uniform_key = jax.random.split(state_key, 3)
                        block_current = current[:, starts[p] : ends[p]]
                        white = jax.random.normal(
                            normal_key, block_current.shape, dtype=jnp.float64
                        )
                        shrink_p = jnp.sqrt(1.0 - beta_blocks[p] * beta_blocks[p])
                        block_proposal = shrink_p * block_current + beta_blocks[p] * white
                        h_last_p = pushforward_fns[p](block_proposal)
                        proposal_loglik_p = loglik_from_h(
                            h_last_p, obs_indices_pp[p], y_padded_pp[p], active_pp[p]
                        )
                        accepted = jnp.log(
                            jax.random.uniform(
                                uniform_key, (current.shape[0],), dtype=jnp.float64
                            )
                        ) < (proposal_loglik_p - current_pp_loglik[p])
                        block_new = jnp.where(accepted[:, None], block_proposal, block_current)
                        current = current.at[:, starts[p] : ends[p]].set(block_new)
                        current_pp_loglik = current_pp_loglik.at[p].set(
                            jnp.where(accepted, proposal_loglik_p, current_pp_loglik[p])
                        )
                        accepted_this_sweep = accepted_this_sweep.at[p].add(jnp.sum(accepted))
                    return (current, current_pp_loglik, state_key, beta_blocks), accepted_this_sweep

                def segment_body(carry, _):
                    current, current_pp_loglik, state_key, beta_blocks = carry
                    (
                        (current, current_pp_loglik, state_key, _),
                        accepted_per_sweep,
                    ) = jax.lax.scan(
                        pcn_sweep,
                        (current, current_pp_loglik, state_key, beta_blocks),
                        None,
                        length=segment_length,
                    )
                    local_accepted_blocks = jnp.sum(accepted_per_sweep, axis=0)
                    global_accepted_blocks = jax.lax.psum(
                        local_accepted_blocks, axis_name="device"
                    )
                    seg_acceptance_blocks = global_accepted_blocks / (
                        segment_length * self.n_particles
                    )
                    new_beta_blocks = _segment_beta_update(beta_blocks, seg_acceptance_blocks)
                    return (
                        (current, current_pp_loglik, state_key, new_beta_blocks),
                        (beta_blocks, seg_acceptance_blocks),
                    )

                (
                    (state, final_pp_loglik, _, beta_blocks_final),
                    (beta_blocks_trace, acceptance_blocks_trace),
                ) = jax.lax.scan(
                    segment_body,
                    (state, current_per_protocol_loglik0, key, beta_blocks0),
                    None,
                    length=n_segments,
                )
                loglik = jnp.sum(final_pp_loglik, axis=0)
                return state, loglik, beta_blocks_final, beta_blocks_trace, acceptance_blocks_trace
        elif self.blocked:
            # M7b "adaptive-blocked" kernel: one pCN step = a SEQUENTIAL scan
            # over the n_protocols protocol blocks (P1..Pn), each proposing
            # ONLY its own 128-dim slice with its own beta_p and accepting
            # on the FULL likelihood ratio. Because the protocols never
            # interact statistically in this ablation (no shared types --
            # see the class docstring), the full joint likelihood ratio
            # restricted to one block reduces algebraically to that
            # protocol's OWN log-likelihood delta: the other protocols'
            # terms are identical on both sides of the ratio and cancel
            # exactly, so recomputing them here would be wasted compute, not
            # extra correctness -- this mirrors
            # ``per_protocol_loglik_local``'s existing design (computing
            # each protocol's pushforward once, never combined into the
            # others). ``lax.fori_loop`` over ``pcn_steps`` SWEEPS, each
            # sweep a fixed (Python-unrolled, static ``p``) sequence of
            # n_protocols block updates, per the task's implementation
            # notes.
            def pcn_local(state, loglik, key, obs_indices_pp, y_padded_pp, active_pp, beta_blocks):
                shrink_blocks = jnp.sqrt(1.0 - beta_blocks * beta_blocks)
                current_per_protocol_loglik0 = per_protocol_loglik_local(
                    state, obs_indices_pp, y_padded_pp, active_pp
                )

                def sweep_body(_, carry):
                    current, current_pp_loglik, state_key, accepted_totals = carry
                    for p in range(n_protocols):
                        state_key, normal_key, uniform_key = jax.random.split(state_key, 3)
                        block_current = current[:, starts[p] : ends[p]]
                        white = jax.random.normal(
                            normal_key, block_current.shape, dtype=jnp.float64
                        )
                        block_proposal = (
                            shrink_blocks[p] * block_current + beta_blocks[p] * white
                        )
                        h_last_p = pushforward_fns[p](block_proposal)
                        proposal_loglik_p = loglik_from_h(
                            h_last_p, obs_indices_pp[p], y_padded_pp[p], active_pp[p]
                        )
                        accepted = jnp.log(
                            jax.random.uniform(
                                uniform_key, (current.shape[0],), dtype=jnp.float64
                            )
                        ) < (proposal_loglik_p - current_pp_loglik[p])
                        block_new = jnp.where(accepted[:, None], block_proposal, block_current)
                        current = current.at[:, starts[p] : ends[p]].set(block_new)
                        current_pp_loglik = current_pp_loglik.at[p].set(
                            jnp.where(accepted, proposal_loglik_p, current_pp_loglik[p])
                        )
                        accepted_totals = accepted_totals.at[p].add(jnp.sum(accepted))
                    return current, current_pp_loglik, state_key, accepted_totals

                accepted_totals0 = jnp.zeros(n_protocols, dtype=jnp.float64)
                state, final_pp_loglik, _, accepted_totals = jax.lax.fori_loop(
                    0,
                    self.pcn_steps,
                    sweep_body,
                    (state, current_per_protocol_loglik0, key, accepted_totals0),
                )
                loglik = jnp.sum(final_pp_loglik, axis=0)
                return state, loglik, accepted_totals / (self.pcn_steps * state.shape[0])
        else:

            def pcn_local(state, loglik, key, obs_indices_pp, y_padded_pp, active_pp, beta):
                """Isotropic whitened pCN over the full state (one proposal
                draw covering all ``n_protocols`` 128-dim protocol blocks at
                once), but accept/reject is decided PER PROTOCOL BLOCK --
                ``n_protocols`` independent Bernoulli draws per particle per
                step, each thresholded against only that block's own
                log-likelihood delta -- not one joint decision from the
                summed log-likelihood (see the class docstring for why).
                The incoming scalar ``loglik`` (this backend's public
                per-particle total, matching ``self._loglik``'s output) is
                recomputed here as its per-protocol breakdown at the start
                of the loop, since the per-protocol terms are not
                recoverable from the sum alone.
                """
                shrink = jnp.sqrt(1.0 - beta * beta)
                current_per_protocol_loglik0 = per_protocol_loglik_local(
                    state, obs_indices_pp, y_padded_pp, active_pp
                )

                def body(_, carry):
                    current, current_per_protocol_loglik, state_key, accepted_total = carry
                    state_key, normal_key, uniform_key = jax.random.split(state_key, 3)
                    white = jax.random.normal(normal_key, current.shape, dtype=jnp.float64)
                    proposal = shrink * current + beta * white
                    proposal_per_protocol_loglik = per_protocol_loglik_local(
                        proposal, obs_indices_pp, y_padded_pp, active_pp
                    )
                    uniforms = jax.random.uniform(
                        uniform_key, (n_protocols, current.shape[0]), dtype=jnp.float64
                    )
                    accepted = jnp.log(uniforms) < (
                        proposal_per_protocol_loglik - current_per_protocol_loglik
                    )  # (n_protocols, P): one independent decision per protocol block

                    current_blocks = []
                    next_per_protocol_loglik = []
                    for p in range(n_protocols):
                        accepted_p = accepted[p]
                        current_block = jnp.where(
                            accepted_p[:, None],
                            proposal[:, starts[p] : ends[p]],
                            current[:, starts[p] : ends[p]],
                        )
                        current_blocks.append(current_block)
                        next_per_protocol_loglik.append(
                            jnp.where(
                                accepted_p,
                                proposal_per_protocol_loglik[p],
                                current_per_protocol_loglik[p],
                            )
                        )
                    current = jnp.concatenate(current_blocks, axis=1)
                    current_per_protocol_loglik = jnp.stack(next_per_protocol_loglik, axis=0)
                    return (
                        current,
                        current_per_protocol_loglik,
                        state_key,
                        accepted_total + jnp.sum(accepted),
                    )

                state, final_per_protocol_loglik, _, accepted_total = jax.lax.fori_loop(
                    0,
                    self.pcn_steps,
                    body,
                    (state, current_per_protocol_loglik0, key, jnp.asarray(0.0, dtype=jnp.float64)),
                )
                loglik = jnp.sum(final_per_protocol_loglik, axis=0)
                acceptance = accepted_total / (self.pcn_steps * n_protocols * state.shape[0])
                return state, loglik, acceptance

        def moments_local(state, local_weights, obs_indices_pp, y_padded_pp, active_pp):
            means, seconds, withins = [], [], []
            for p in range(n_protocols):
                state_p = state[:, starts[p] : ends[p]]
                h_last_p = pushforward_fns[p](state_p)
                mean_p, second_p, within_p = moments_from_h(
                    h_last_p, local_weights, obs_indices_pp[p], y_padded_pp[p], active_pp[p]
                )
                means.append(mean_p)
                seconds.append(second_p)
                withins.append(within_p)
            return (
                jnp.concatenate(means, axis=0),
                jnp.concatenate(seconds, axis=0),
                jnp.concatenate(withins, axis=0),
            )

        def summary_extended_local(state, local_weights, obs_indices_pp, y_padded_pp, active_pp, truth_pp):
            means, seconds, withins = [], [], []
            quantiles_list, cdfs_list, pits = [], [], []
            for p in range(n_protocols):
                state_p = state[:, starts[p] : ends[p]]
                h_last_p = pushforward_fns[p](state_p)
                mean_p, second_p, within_p, quantiles_p, cdf_p, pit_p = summary_extended_from_h(
                    h_last_p,
                    local_weights,
                    obs_indices_pp[p],
                    y_padded_pp[p],
                    active_pp[p],
                    truth_pp[p],
                )
                means.append(mean_p)
                seconds.append(second_p)
                withins.append(within_p)
                quantiles_list.append(quantiles_p)
                cdfs_list.append(cdf_p)
                pits.append(pit_p)
            return (
                jnp.concatenate(means, axis=0),
                jnp.concatenate(seconds, axis=0),
                jnp.concatenate(withins, axis=0),
                jnp.concatenate(quantiles_list, axis=1),
                jnp.concatenate(cdfs_list, axis=1),
                jnp.concatenate(pits, axis=0),
            )

        self._init = jax.pmap(initialise_local, devices=self.devices)
        self._loglik = jax.pmap(loglik_local, in_axes=(0, None, None, None), devices=self.devices)
        if self.segment_mode:
            # M7c: see SharedProtocolGpnBackend's analogous comment -- the
            # segment kernels' between-segment beta update needs a
            # cross-device psum, so this pmap needs axis_name="device"
            # (unlike the pre-M7c _pcn pmap below).
            self._pcn = jax.pmap(
                pcn_local,
                in_axes=(0, 0, 0, None, None, None, None),
                axis_name="device",
                devices=self.devices,
            )
        else:
            self._pcn = jax.pmap(
                pcn_local, in_axes=(0, 0, 0, None, None, None, None), devices=self.devices
            )
        self._moments = jax.pmap(
            moments_local, in_axes=(0, 0, None, None, None), devices=self.devices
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
        self, latent: jax.Array, obs_indices: np.ndarray, y_padded: np.ndarray, active: np.ndarray
    ) -> jax.Array:
        pp_indices, pp_y, pp_active = split_flat_observations_by_protocol(
            obs_indices, y_padded, active, n_protocols=self.n_protocols
        )
        result = self._loglik(latent, pp_indices, pp_y, pp_active)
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
        beta: float | np.ndarray,
    ) -> tuple[jax.Array, jax.Array, float | np.ndarray | SegmentRejuvenationInfo]:
        """See ``SharedProtocolGpnBackend.rejuvenate``'s docstring: ``beta``
        is a scalar for ``pcn_mode in {"fixed","adaptive","segment"}`` and a
        length-``N_PCN_BLOCKS`` (per-protocol) array for
        ``pcn_mode in {"adaptive-blocked","segment-blocked"}``; the returned
        acceptance mirrors that shape, except in
        ``pcn_mode in {"segment","segment-blocked"}`` where it is instead a
        ``SegmentRejuvenationInfo`` (see that dataclass and
        ``SharedProtocolGpnBackend.rejuvenate``'s docstring).
        """
        pp_indices, pp_y, pp_active = split_flat_observations_by_protocol(
            obs_indices, y_padded, active, n_protocols=self.n_protocols
        )
        keys = jax.random.split(jax.random.PRNGKey(seed), self.n_devices)
        beta_arg = np.asarray(beta, dtype=np.float64)
        if self.segment_mode:
            latent, loglik, beta_final, beta_trace, acceptance_trace = self._pcn(
                latent, loglik, keys, pp_indices, pp_y, pp_active, beta_arg
            )
            loglik.block_until_ready()
            beta_trace_np = np.asarray(beta_trace)[0]
            acceptance_trace_np = np.asarray(acceptance_trace)[0]
            beta_final_np = np.asarray(beta_final)[0]
            info = SegmentRejuvenationInfo(
                last_segment_acceptance=acceptance_trace_np[-1],
                first_segment_acceptance=acceptance_trace_np[0],
                beta_used_final_segment=beta_trace_np[-1],
                beta_next=beta_final_np,
                beta_trace=beta_trace_np,
                acceptance_trace=acceptance_trace_np,
            )
            return latent, loglik, info
        latent, loglik, local_acceptance = self._pcn(
            latent, loglik, keys, pp_indices, pp_y, pp_active, beta_arg
        )
        loglik.block_until_ready()
        if self.blocked:
            return latent, loglik, np.mean(np.asarray(local_acceptance), axis=0)
        return latent, loglik, float(np.mean(np.asarray(local_acceptance)))

    def posterior_moments(
        self,
        latent: jax.Array,
        weights: np.ndarray,
        obs_indices: np.ndarray,
        y_padded: np.ndarray,
        active: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pp_indices, pp_y, pp_active = split_flat_observations_by_protocol(
            obs_indices, y_padded, active, n_protocols=self.n_protocols
        )
        local_weights = weights.reshape(self.n_devices, self.local_particles)
        result = self._moments(latent, local_weights, pp_indices, pp_y, pp_active)
        mean_sum, second_sum, within_sum = [np.sum(np.asarray(v), axis=0) for v in result]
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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pp_indices, pp_y, pp_active = split_flat_observations_by_protocol(
            obs_indices, y_padded, active, n_protocols=self.n_protocols
        )
        truth_pp = np.asarray(truth, dtype=np.float64).reshape(self.n_protocols, GRID_SIZE_PER_PROTOCOL)
        local_weights = weights.reshape(self.n_devices, self.local_particles)
        result = self._summary_extended(
            latent, local_weights, pp_indices, pp_y, pp_active, truth_pp
        )
        mean_sum, second_sum, within_sum = [np.sum(np.asarray(result[i]), axis=0) for i in range(3)]
        quantiles = np.asarray(result[3])[0]
        cdf_at_quantiles = np.asarray(result[4])[0]
        pit = np.asarray(result[5])[0]
        variance = np.maximum(second_sum - mean_sum * mean_sum, 0.0)
        return mean_sum, variance, within_sum, quantiles, cdf_at_quantiles, pit

    def host_particles(self, latent: jax.Array) -> np.ndarray:
        return np.asarray(latent).reshape(self.n_particles, self.grid_size)

    def shard_particles(self, particles: np.ndarray) -> jax.Array:
        shaped = np.asarray(particles, dtype=np.float64).reshape(
            self.n_devices, self.local_particles, self.grid_size
        )
        return jax.device_put(shaped, self.particle_sharding)

    def sample_prior_h(self, key: jax.Array, n_samples: int | None = None) -> np.ndarray:
        """Test utility: push ``n_samples`` fresh whitened prior draws to the
        joint ``n_candidates``-dim PENULTIMATE (pre-terminal-R) values, one
        independent depth-3 pushforward per protocol (protocol-major order,
        matching the flat-index convention).  Eager, single device.
        """
        n = self.n_particles if n_samples is None else int(n_samples)
        G = GRID_SIZE_PER_PROTOCOL
        keys = jax.random.split(key, self.n_protocols)
        chunk_size = compute_chunk_size(n, G, 256 * 1024 * 1024)
        h_parts = []
        for p in range(self.n_protocols):
            state_p = jax.random.normal(
                keys[p], (n, self.per_protocol_state_widths[p]), dtype=jnp.float64
            )
            h_p = pushforward_h(
                state_p,
                self._protocol_layer1_cholesky[p],
                self._inner_amplitudes,
                self._inner_lengthscales,
                self._jitter_const,
                G,
                self.protocol_depths[p],
                chunk_size,
            )
            h_parts.append(h_p)
        h_last = jnp.concatenate(h_parts, axis=1)
        h_last.block_until_ready()
        return np.asarray(h_last)


# ---------------------------------------------------------------------------
# U15-local assimilate + padded-observation helpers.
#
# Pattern-copied from u11_exact_gpn_ucb_initial_design.padded_observations/
# assimilate, with N_MAX -> N_MAX_U15 (40) and grid indices -> flat joint
# indices in [0, 256).  u11 itself is untouched; derive_stream_seed,
# normalize_logweights, systematic_resample are reused unchanged (imports
# above).  Works identically for either backend class above, since both
# expose the same (loglik, rejuvenate, host_particles, shard_particles,
# n_particles) duck-typed interface.
# ---------------------------------------------------------------------------


def padded_observations_u15(
    observed_flat: list[int], noisy_truth_flat: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.zeros(N_MAX_U15, dtype=np.int32)
    values = np.zeros(N_MAX_U15, dtype=np.float64)
    active = np.zeros(N_MAX_U15, dtype=np.float64)
    n = len(observed_flat)
    indices[:n] = np.asarray(observed_flat, dtype=np.int32)
    values[:n] = noisy_truth_flat[np.asarray(observed_flat, dtype=int)]
    active[:n] = 1.0
    return indices, values, active


def assimilate_u15(
    backend: Any,
    latent: jax.Array,
    old_loglik: np.ndarray,
    logweights: np.ndarray,
    observed_flat: list[int],
    noisy_truth_flat: np.ndarray,
    ess_fraction: float,
    pcn_beta: float | np.ndarray,
    inference_seed: int,
    n_initial: int,
    resampling_count: int,
    *,
    force_rejuvenate: bool = False,
) -> tuple[jax.Array, np.ndarray, np.ndarray, float, Any, int, bool]:
    """Unchanged by the M7b remedy except this signature's widened type:
    ``pcn_beta`` is forwarded verbatim to ``backend.rejuvenate`` (only
    consumed if a resampling event actually triggers this call), so it is
    already agnostic to whether it is a scalar (``pcn_mode in
    {"fixed","adaptive"}``) or a length-``N_PCN_BLOCKS`` array
    (``pcn_mode="adaptive-blocked"``) -- the caller (the driver's
    ``PcnBetaState.current()``) decides which shape to pass, and the
    returned ``acceptance`` mirrors that same shape (``None`` when no
    resampling happened this round, exactly as before); in
    ``pcn_mode in {"segment","segment-blocked"}`` (M7c) it is instead a
    ``SegmentRejuvenationInfo``, again forwarded verbatim from
    ``backend.rejuvenate``.

    M7c ADDITIVE parameter ``force_rejuvenate`` (default ``False``, so the
    pre-M7c ESS-trigger-only behaviour is exactly preserved when omitted):
    when ``True`` AND the ESS trigger does NOT fire this round, rejuvenate
    IN PLACE anyway -- a resampling-free move step -- rather than doing
    nothing. This is a valid SMC move step even though the particles are
    NOT resampled to equal weights first: a pCN kernel is, by construction,
    an exact Markov kernel invariant to the CURRENT full posterior (exactly
    reversible w.r.t. the whitened prior, MH-corrected on the likelihood of
    ALL current observations); applying a pi-invariant kernel to each
    particle's STATE while leaving its IMPORTANCE WEIGHT untouched leaves
    the weighted empirical measure sum_i w_i * delta_{x_i} an equally valid
    (unbiased) approximation of that same posterior in distribution --
    the weights need not be uniform for that argument, unlike the
    ESS-triggered branch below (which resamples FIRST only because
    ``systematic_resample`` itself needs uniform incoming weights to
    produce an equal-count particle set, not because pCN itself requires
    it). When the ESS trigger DOES fire, behaviour is unchanged (resample
    then rejuvenate) regardless of ``force_rejuvenate`` -- per the task's
    precommitment, resampling always takes priority over the force path.
    Returns an additional ``rejuvenated`` bool (``True`` iff EITHER branch
    actually ran a rejuvenation this call), the M7c additive npz key.
    """
    obs_indices, y_padded, active = padded_observations_u15(observed_flat, noisy_truth_flat)
    loglik_device = backend.loglik(latent, obs_indices, y_padded, active)
    new_loglik = np.asarray(loglik_device).reshape(backend.n_particles)
    logweights = logweights + new_loglik - old_loglik
    weights, ess = normalize_logweights(logweights)
    acceptance = None
    rejuvenated = False
    if ess < ess_fraction * backend.n_particles:
        indices = systematic_resample(
            weights,
            derive_stream_seed(inference_seed, n_initial, len(observed_flat), purpose=0),
        )
        particles = backend.host_particles(latent)[indices]
        latent = backend.shard_particles(particles)
        logweights = np.full(backend.n_particles, -math.log(backend.n_particles))
        weights = np.full(backend.n_particles, 1.0 / backend.n_particles)
        loglik_device = backend.loglik(latent, obs_indices, y_padded, active)
        latent, loglik_device, acceptance = backend.rejuvenate(
            latent,
            loglik_device,
            derive_stream_seed(inference_seed, n_initial, len(observed_flat), purpose=1),
            obs_indices,
            y_padded,
            active,
            pcn_beta,
        )
        new_loglik = np.asarray(loglik_device).reshape(backend.n_particles)
        ess = float(backend.n_particles)
        resampling_count += 1
        rejuvenated = True
    elif force_rejuvenate:
        # M7c "--rejuvenate-every-round" branch: move step only, weights
        # and ess are left exactly as computed above (no resampling), per
        # the docstring's invariance argument.
        latent, loglik_device, acceptance = backend.rejuvenate(
            latent,
            loglik_device,
            derive_stream_seed(inference_seed, n_initial, len(observed_flat), purpose=1),
            obs_indices,
            y_padded,
            active,
            pcn_beta,
        )
        new_loglik = np.asarray(loglik_device).reshape(backend.n_particles)
        rejuvenated = True
    return latent, new_loglik, logweights, ess, acceptance, resampling_count, rejuvenated


def assimilate_batches_u15(
    backend: Any,
    latent: jax.Array,
    old_loglik: np.ndarray,
    logweights: np.ndarray,
    observed: list[int],
    obs_batches: list[list[int]],
    noisy_truth_flat: np.ndarray,
    ess_fraction: float,
    pcn_state: Any,
    inference_seed: int,
    n_initial: int,
    resampling_count: int,
    is_segment_mode: bool,
) -> tuple[jax.Array, np.ndarray, np.ndarray, int, float | None, float | None]:
    """M13 additive: BATCH conditioning helper -- ``observed`` (grown IN
    PLACE, same list object the caller keeps) is extended by each batch in
    ``obs_batches`` (in order) before ONE ``assimilate_u15`` call per batch,
    exactly the M13a posterior-screen's batch-conditioning path
    (``u15_posterior_screen.py``'s ``run_replicate`` -- see its module
    docstring for why calling ``assimilate_u15`` once per batch of B new
    observations, instead of once per single observation, is already the
    valid SMC multi-observation-jump update: ``assimilate_u15`` always
    recomputes ``new_loglik`` from the CURRENT COMPLETE ``observed`` list, so
    the weight update ``new_loglik - old_loglik`` is exactly the loglik
    DIFFERENCE of the full observed list before vs. after the call,
    regardless of how many observations were added since the last call).
    Factored out here (rather than inlined separately in both driver
    scripts) so ``u15_posterior_screen.py`` and ``u15_compare.py`` share ONE
    copy of this batch-conditioning logic -- see each script's own docstring
    for how it is wired in.

    ``n_initial`` is forwarded verbatim to every ``assimilate_u15`` call as
    its own ``n_initial`` argument (the ``derive_stream_seed`` input that
    stays FIXED across a whole trajectory, not the batch's own size) --
    callers must pass the SAME value they use for every other
    ``assimilate_u15`` call in the same trajectory (the screen passes
    ``len(obs_order)`` (or 1 if empty); ``u15_compare.py``'s ``run_gpn_arm``
    passes its own ``n0``), so that switching an existing per-item
    assimilation loop over to this batched helper does not change the
    ``derive_stream_seed`` inputs consumed at any given ``len(observed)``.

    Returns ``(latent, old_loglik, logweights, resampling_count,
    last_acceptance, last_pcn_beta)`` -- the last two ``None`` if no batch
    ever triggered a rejuvenation (mirrors the per-item callers' own
    ``last_acceptance``/``last_pcn_beta`` convention, pre-reduced by
    ``np.mean`` exactly as they do, so callers can assign straight into
    their own trajectory-level state without re-deriving the segment/
    non-segment branching here).
    """
    last_acceptance: float | None = None
    last_pcn_beta: float | None = None
    for batch in obs_batches:
        observed.extend(int(i) for i in batch)
        effective_beta = pcn_state.current(len(observed))
        (
            latent, old_loglik, logweights, _ess, acceptance, resampling_count, _rejuvenated,
        ) = assimilate_u15(
            backend, latent, old_loglik, logweights, observed, noisy_truth_flat,
            ess_fraction, effective_beta, inference_seed, n_initial, resampling_count,
        )
        if acceptance is not None:
            if is_segment_mode:
                last_acceptance = float(np.mean(np.asarray(acceptance.last_segment_acceptance)))
                last_pcn_beta = float(np.mean(np.asarray(acceptance.beta_used_final_segment)))
            else:
                last_acceptance = float(np.mean(np.asarray(acceptance)))
                last_pcn_beta = float(np.mean(np.asarray(effective_beta)))
            pcn_state.update(acceptance)
    return latent, old_loglik, logweights, resampling_count, last_acceptance, last_pcn_beta
