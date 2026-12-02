#!/usr/bin/env python3
"""U15 comparison aggregator: Protocol-bandits shared-type sharing analysis.

Reads one ``u15_compare.py`` run directory (layout
``<run-dir>/<family>/<arm>/rep_NNNN.npz``, schema precommitted in
``U15_PROTOCOL_BANDITS_PLAN.md`` and ``u15_compare.py``'s own docstring) and
produces the preregistered scenario-2 analysis over the joint 256-point
(protocol, x) space:

1. ``regret_checkpoints.csv`` -- per (family, arm): mean/median simple
   regret, replicate-bootstrap 95% CIs, at the registered checkpoints for
   each library size, including n in {16, 20, 24, 40} for the extended
   16-protocol experiment
   (``checkpoints_for_n_protocols``, keyed off each family's own loaded
   ``n_protocols`` -- see ``U15_PROTOCOL_BANDITS_PLAN.md``'s 2026-08-21 M9
   section).
2. ``paired_tests.csv`` -- the PRIMARY analysis, per family, at each of
   that family's primary checkpoints -- {16, 40} for M8 (n=16 early/
   transfer regime, n=40 final) or {12, 16} for M9 (n=16 primary, n=12
   reported alongside): ``shared_gpn`` vs ``indep_single`` and
   ``shared_gpn`` vs ``indep_gpn``. Paired
   per-replicate differences (matched by the replicate index parsed from
   each file's name), bootstrap 95% CI of the mean/median difference, a
   win/tie/loss VERDICT from the CI (as in u14), PLUS raw per-replicate
   win/tie/loss SIGN COUNTS (new for U15 -- the plan's "Win/tie/loss sign
   counts ... reported as in M6").
3. ``tail_failure.csv`` -- per (family, arm, checkpoint): fraction of
   replicates with simple regret > 0.1 (M6's tail-failure convention).
4. ``best_protocol_rate.csv`` -- per (family, arm, checkpoint): fraction of
   replicates whose recommended protocol (``recommendation_flat // 64``)
   equals the teacher's true best protocol (``argmax(truth) // 64``).
5. ``transfer_probe.csv`` -- per (family, arm, protocol) at the primary
   transfer checkpoint (n=16): mean observation count in that protocol
   (from ``observed_flat[:16]``) and mean per-protocol posterior RMSE
   (from the additive ``mean_probe_n16`` field -- see ``u15_compare.py``'s
   docstring; ``nan``/``rmse_n_valid=0`` for arms without a posterior mean,
   i.e. ``random``). This is the plan's descriptive check that sharing
   keeps RMSE low on protocols with few direct observations.
6. ``wallclock_curves.csv`` -- reused verbatim from ``u14_aggregate``
   (duck-typed on ``ArmData``/``ReplicateRecord`` attributes both modules'
   dataclasses share: ``rounds``, ``records``, ``simple_regret``,
   ``seconds_by_round``, ``family``, ``arm``, ``particle_count``,
   ``replicate_indices``).
7. Figures (150 dpi PNG, one set per family): regret-by-arm boxplots,
   primary paired-difference histograms at n=16 and n=40, regret-vs-
   wall-clock curve.
8. ``summary.md`` tying all of the above together, including each family's
   preregistered expectation from ``u15_compare.FAMILY_REGISTRY``.

Pairing discipline (load-bearing, identical to u13/u14): every replicate is
identified by the integer parsed from its OWN filename (``rep_NNNN.npz`` ->
``NNNN``), never by position in a directory listing -- reuses
``u14_aggregate.load_arm``'s pairing-by-parsed-index convention directly via
``u14_aggregate.paired_diffs`` (duck-typed: this module's own
``ArmData``/``ReplicateRecord`` expose the same ``rounds``/``records``/
``family``/``arm``/``simple_regret`` attributes ``paired_diffs`` reads, so
the identical, already-tested pairing logic applies unchanged to the
256-point joint schema without copying it).

Generic pieces reused BY IMPORT from ``u14_aggregate`` (pure, duck-typed, no
U14-specific schema assumptions): ``find_families``, ``find_arms``,
``parse_replicate_index``, ``extract_particle_count``,
``particle_count_for_arm``, ``bootstrap_mean_ci``, ``bootstrap_median_ci``,
``paired_diffs``, ``compute_wallclock_curve``, ``write_csv``. NOT reused
(hardcode U14-specific globals like ``CHECKPOINT_ROUNDS=(8,14,20)`` or
``PRIMARY_CHECKPOINT=20`` as closures, which U15 must override, and modifying
u14_aggregate.py itself is forbidden): ``compute_regret_checkpoints``,
``compute_paired_tests``, ``compute_ladder`` (U15 has no particle ladder --
GPN arms share one particle count by design, see ``u15_compare.py``), the
figure functions, ``write_summary``. Family registry / constants reused BY
IMPORT from ``u15_compare`` (also JAX-free at module scope):
``FAMILY_REGISTRY``, ``N_PROTOCOLS``, ``GRID_SIZE_PER_PROTOCOL``,
``N_CANDIDATES``, ``RMSE_PROBE_ROUND``, ``ARMS_WITH_POSTERIOR_MEAN``.

No GPU and no JAX are required -- numpy/scipy/matplotlib only (matches
u14_aggregate.py's own convention).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/cx-bayes-matplotlib")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from u14_aggregate import (  # noqa: E402 -- pure, duck-typed, no JAX
    bootstrap_mean_ci,
    bootstrap_median_ci,
    compute_wallclock_curve,
    extract_particle_count,
    find_arms,
    find_families,
    paired_diffs,
    parse_replicate_index,
    particle_count_for_arm,
    write_csv,
)
from u15_compare import (  # noqa: E402 -- also JAX-free at module scope
    ARMS_WITH_POSTERIOR_MEAN,
    FAMILY_REGISTRY,
    GRID_SIZE_PER_PROTOCOL,
    N_CANDIDATES,
    N_PROTOCOLS,
    RMSE_PROBE_ROUND,
    family_n_protocols,
)

# ---------------------------------------------------------------------------
# Precommitted constants (U15_PROTOCOL_BANDITS_PLAN.md / task shared context)
# ---------------------------------------------------------------------------

# M8's 4-protocol families (PB-A/PB-IND/PB-B, total_observations=40) use
# this checkpoint set. M9's 8-protocol families (PB-A8/PB-IND8,
# total_observations=16) use a DIFFERENT precommitted set --
# U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-21 M9 section: "checkpoints
# {12, 16}, primary paired tests at n=16 (n=12 reported alongside)" -- so a
# single hardcoded module-level tuple can never serve both. Keyed by
# n_protocols, read off each family's own loaded ``ArmData.n_protocols``
# (shape-from-data, same convention as ``load_arm``'s n_candidates/
# n_protocols derivation), never off the M8-default module constants
# N_PROTOCOLS/N_PROTOCOLS_M9 imported above.
CHECKPOINT_ROUNDS: tuple[int, ...] = (8, 16, 24, 40)  # M8 default / fallback
PRIMARY_CHECKPOINTS: tuple[int, ...] = (16, 40)  # M8 default / fallback
CHECKPOINT_ROUNDS_BY_N_PROTOCOLS: dict[int, tuple[int, ...]] = {
    4: CHECKPOINT_ROUNDS,
    8: (12, 16),
    # M10 additive (U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-22 section):
    # 16-protocol families (PB-W16/PB-WIND16), originally run through 24
    # observations and subsequently extended to 40 observations.
    16: (16, 20, 24, 40),
}
PRIMARY_CHECKPOINTS_BY_N_PROTOCOLS: dict[int, tuple[int, ...]] = {
    4: PRIMARY_CHECKPOINTS,
    8: (12, 16),
    16: (20, 24, 40),
}


def checkpoints_for_n_protocols(n_protocols: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return ``(checkpoint_rounds, primary_checkpoints)`` for a family with
    this many protocols. Falls back to the M8 defaults for any
    ``n_protocols`` not explicitly registered above, so an unanticipated
    library size degrades to the original hardcoded behaviour rather than
    silently dropping checkpoints.
    """
    return (
        CHECKPOINT_ROUNDS_BY_N_PROTOCOLS.get(n_protocols, CHECKPOINT_ROUNDS),
        PRIMARY_CHECKPOINTS_BY_N_PROTOCOLS.get(n_protocols, PRIMARY_CHECKPOINTS),
    )


BOOTSTRAP_DRAWS = 10_000
# Distinct from u14_aggregate's own BOOTSTRAP_SEED (1_400_000) -- no shared
# RNG state between the two aggregators, but the value itself doesn't need
# to differ for correctness; kept distinct simply to avoid any appearance of
# coupling between independent analyses.
BOOTSTRAP_SEED = 1_500_000
# The 40-observation extension was added after the original 16-protocol
# analysis.  A separate stream keeps the archived intervals at n <= 24
# unchanged when the extension is regenerated.
BOOTSTRAP_EXTENSION_SEED = BOOTSTRAP_SEED + 40_000

PRIMARY_CHALLENGER = "shared_gpn"
PRIMARY_BASELINES: tuple[str, ...] = ("indep_single", "indep_gpn")
TAIL_FAILURE_THRESHOLD = 0.1
RANDOM_ARM = "random"

ARM_ORDER: tuple[str, ...] = ("shared_gpn", "indep_gpn", "indep_single", RANDOM_ARM)

FAMILY_EXPECTATION: dict[str, str] = {
    family: entry["expectation"] for family, entry in FAMILY_REGISTRY.items()
}

MEAN_PROBE_KEY = f"mean_probe_n{RMSE_PROBE_ROUND}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--families",
        nargs="+",
        default=None,
        help="Restrict to these family subdirectory names (default: all found).",
    )
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    if not args.run_dir.is_dir():
        parser.error(f"--run-dir: {args.run_dir} is not a directory")
    args.output_dir = (
        args.run_dir / "aggregate" if args.output_dir is None else args.output_dir.resolve()
    )
    return args


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


@dataclass
class ReplicateRecord:
    replicate: int
    truth: np.ndarray  # (256,)
    protocol_index: np.ndarray  # (256,) int64, = flat_index // 64
    rounds: np.ndarray  # (R,) int64, n from 4..40
    simple_regret: np.ndarray  # (R,)
    recommendation_flat: np.ndarray  # (R,) int64
    observed_flat: np.ndarray  # (total_observations,) int64
    seconds_by_round: np.ndarray  # (R,)
    pcn_acceptance: np.ndarray  # (R,), nan for non-GPN arms
    mean_probe: np.ndarray | None  # (256,) or None (arm has no posterior mean, e.g. random)
    # M10 additive (U15_PROTOCOL_BANDITS_PLAN.md's M10 "Endpoints" section):
    # Primary-B (profiling) endpoint, mean over the n_protocols protocols of
    # the additive "per_protocol_regret" field, shape (R,) -- None for
    # older archives written before the M10 additive keys existed.
    profiling_regret: np.ndarray | None
    particles: int | None
    config: dict[str, Any]
    path: Path


@dataclass
class ArmData:
    family: str
    arm: str
    # Keyed by the replicate index PARSED FROM THE FILENAME -- the pairing
    # key used everywhere below (via u14_aggregate.paired_diffs), never
    # list/glob position.
    records: dict[int, ReplicateRecord]
    rounds: np.ndarray  # (R,) shared across every replicate in this arm
    particle_count: int | None
    # M9 additive: derived from the loaded data's OWN truth.shape (shape-
    # from-data, not the imported M8-default module constants N_CANDIDATES/
    # N_PROTOCOLS) -- 256/4 for the M8 library, 512/8 for M9's. Every
    # replicate within one arm is validated to share the same value (see
    # load_arm).
    n_candidates: int
    n_protocols: int

    @property
    def replicate_indices(self) -> list[int]:
        return sorted(self.records)

    @property
    def n_replicates(self) -> int:
        return len(self.records)


def _expected_protocol_index(n_protocols: int) -> np.ndarray:
    return np.repeat(np.arange(n_protocols, dtype=np.int64), GRID_SIZE_PER_PROTOCOL)


def load_arm(family_dir: Path, arm: str, paths: list[Path] | None = None) -> ArmData:
    """Load every ``rep_*.npz`` in ``family_dir/arm`` into an ``ArmData``.

    ``paths`` defaults to ``(family_dir/arm).glob("rep_*.npz")`` but can be
    passed explicitly (e.g. deliberately shuffled) -- the result is
    identical either way, since every replicate is keyed by the integer
    parsed from its own filename (see ``u14_aggregate.load_arm``'s docstring
    for the same discipline, tested there and reused unchanged here via
    ``parse_replicate_index``).
    """
    arm_dir = family_dir / arm
    if paths is None:
        paths = list(arm_dir.glob("rep_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no rep_*.npz files under {arm_dir}")

    records: dict[int, ReplicateRecord] = {}
    rounds_ref: np.ndarray | None = None
    particle_counts: list[int] = []
    # M9 additive: derived from the FIRST loaded replicate's own truth.shape
    # (shape-from-data), not the imported M8-default module constants --
    # every subsequent replicate in this arm is validated to match.
    n_candidates_ref: int | None = None
    n_protocols_ref: int | None = None

    for path in paths:
        replicate = parse_replicate_index(path)
        if replicate in records:
            raise ValueError(
                f"duplicate replicate index {replicate} under {arm_dir} "
                f"(already loaded from another file, also found at {path})"
            )
        with np.load(path, allow_pickle=False) as data:
            truth = np.asarray(data["truth"], dtype=np.float64)
            protocol_index = np.asarray(data["protocol_index"], dtype=np.int64)
            rounds = np.asarray(data["rounds"], dtype=np.int64)
            simple_regret = np.asarray(data["simple_regret"], dtype=np.float64)
            recommendation_flat = np.asarray(data["recommendation_flat"], dtype=np.int64)
            observed_flat = np.asarray(data["observed_flat"], dtype=np.int64)
            seconds_by_round = np.asarray(data["seconds_by_round"], dtype=np.float64)
            pcn_acceptance = np.asarray(data["pcn_acceptance"], dtype=np.float64)
            mean_probe = (
                np.asarray(data[MEAN_PROBE_KEY], dtype=np.float64)
                if MEAN_PROBE_KEY in data.files
                else None
            )
            # M10 additive: Primary-B endpoint = mean over protocols of
            # per_protocol_regret, one scalar per round (same shape as
            # simple_regret) -- None for pre-M10 archives lacking the key.
            profiling_regret = (
                np.mean(np.asarray(data["per_protocol_regret"], dtype=np.float64), axis=1)
                if "per_protocol_regret" in data.files
                else None
            )
            config = json.loads(str(data["config_json"].item()))

        # M9 additive: n_candidates/n_protocols derived from THIS record's
        # own truth.shape (shape-from-data) -- 256/4 for the M8 library,
        # 512/8 for M9's -- rather than asserted against a hardcoded
        # module constant.
        n_candidates = int(truth.shape[0])
        if n_candidates % GRID_SIZE_PER_PROTOCOL != 0:
            raise ValueError(
                f"{path}: truth has shape {truth.shape}, not a multiple of "
                f"GRID_SIZE_PER_PROTOCOL={GRID_SIZE_PER_PROTOCOL}"
            )
        n_protocols = n_candidates // GRID_SIZE_PER_PROTOCOL
        if n_candidates_ref is None:
            n_candidates_ref, n_protocols_ref = n_candidates, n_protocols
        elif n_candidates != n_candidates_ref:
            raise ValueError(
                f"{path}: truth has shape {truth.shape} (n_candidates={n_candidates}), "
                f"but another replicate in {arm_dir} has n_candidates={n_candidates_ref} "
                "-- every replicate in one arm must share the same joint-space size"
            )
        if protocol_index.shape != (n_candidates,):
            raise ValueError(
                f"{path}: protocol_index has shape {protocol_index.shape}, "
                f"expected ({n_candidates},)"
            )
        if not np.array_equal(protocol_index, _expected_protocol_index(n_protocols)):
            raise ValueError(
                f"{path}: protocol_index does not match the fixed "
                f"flat_index // {GRID_SIZE_PER_PROTOCOL} convention"
            )
        expected_total_observations = int(rounds[-1]) if rounds.size else 0
        if observed_flat.shape != (expected_total_observations,):
            raise ValueError(
                f"{path}: observed_flat has shape {observed_flat.shape}, "
                f"expected ({expected_total_observations},) from rounds[-1]"
            )
        r = rounds.shape[0]
        for name, arr in (
            ("simple_regret", simple_regret),
            ("recommendation_flat", recommendation_flat),
            ("seconds_by_round", seconds_by_round),
            ("pcn_acceptance", pcn_acceptance),
        ):
            if arr.shape != (r,):
                raise ValueError(
                    f"{path}: {name} has shape {arr.shape}, expected ({r},) to match rounds"
                )
        if mean_probe is not None and mean_probe.shape != (n_candidates,):
            raise ValueError(
                f"{path}: {MEAN_PROBE_KEY} has shape {mean_probe.shape}, "
                f"expected ({n_candidates},)"
            )
        if rounds_ref is None:
            rounds_ref = rounds
        elif not np.array_equal(rounds, rounds_ref):
            raise ValueError(
                f"{path}: rounds {rounds.tolist()} mismatch within arm {arm_dir} "
                f"(expected {rounds_ref.tolist()})"
            )

        particles = extract_particle_count(config)
        if particles is not None:
            particle_counts.append(particles)

        records[replicate] = ReplicateRecord(
            replicate=replicate,
            truth=truth,
            protocol_index=protocol_index,
            rounds=rounds,
            simple_regret=simple_regret,
            recommendation_flat=recommendation_flat,
            observed_flat=observed_flat,
            seconds_by_round=seconds_by_round,
            pcn_acceptance=pcn_acceptance,
            mean_probe=mean_probe,
            profiling_regret=profiling_regret,
            particles=particles,
            config=config,
            path=path,
        )

    assert rounds_ref is not None
    particle_count = particle_counts[0] if particle_counts else None
    if particle_counts and any(p != particle_count for p in particle_counts):
        print(
            f"WARNING: arm={arm_dir} has replicates with differing particle "
            f"counts {sorted(set(particle_counts))}; reporting the first "
            f"({particle_count})",
            flush=True,
        )
    assert n_candidates_ref is not None and n_protocols_ref is not None
    return ArmData(
        family=family_dir.name, arm=arm, records=records, rounds=rounds_ref,
        particle_count=particle_count,
        n_candidates=n_candidates_ref, n_protocols=n_protocols_ref,
    )


# ---------------------------------------------------------------------------
# 1. Regret checkpoints (U15's own checkpoint set, not u14's)
# ---------------------------------------------------------------------------


def compute_regret_checkpoints(
    ad: ArmData, checkpoints: Sequence[int], rng: np.random.Generator
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    replicate_indices = ad.replicate_indices
    n = len(replicate_indices)
    for checkpoint in checkpoints:
        matches = np.nonzero(ad.rounds == checkpoint)[0]
        if matches.size == 0:
            print(
                f"WARNING: family={ad.family} arm={ad.arm} missing round "
                f"n={checkpoint}; skipping checkpoint",
                flush=True,
            )
            continue
        ridx = int(matches[0])
        values = np.array(
            [ad.records[r].simple_regret[ridx] for r in replicate_indices], dtype=np.float64
        )
        mean_point, mean_lo, mean_hi = bootstrap_mean_ci(values, rng)
        median_point, median_lo, median_hi = bootstrap_median_ci(values, rng)
        rows.append(
            {
                "family": ad.family,
                "arm": ad.arm,
                "particle_count": ad.particle_count,
                "checkpoint_n": checkpoint,
                "n_replicates": n,
                "mean_regret": mean_point,
                "mean_ci_lo": mean_lo,
                "mean_ci_hi": mean_hi,
                "median_regret": median_point,
                "median_ci_lo": median_lo,
                "median_ci_hi": median_hi,
                "bootstrap_draws": BOOTSTRAP_DRAWS,
            }
        )
    return rows


REGRET_FIELDS: list[str] = [
    "family", "arm", "particle_count", "checkpoint_n", "n_replicates",
    "mean_regret", "mean_ci_lo", "mean_ci_hi", "median_regret",
    "median_ci_lo", "median_ci_hi", "bootstrap_draws",
]


# ---------------------------------------------------------------------------
# 2. Primary paired tests at n=16 AND n=40, with win/tie/loss sign counts
# ---------------------------------------------------------------------------


# M10 additive (U15_PROTOCOL_BANDITS_PLAN.md's M10 "Endpoints" section):
# Primary-B (profiling) is the SAME paired-bootstrap machinery as
# u14_aggregate.paired_diffs, applied to ArmData.records[r].profiling_regret
# instead of .simple_regret -- duplicated (not parameterised into
# u14_aggregate.paired_diffs, which modifying u14_aggregate.py is
# forbidden from doing) exactly as this module's own docstring already
# documents for every other U15-specific override.
def paired_diffs_profiling(
    challenger: ArmData, baseline: ArmData, checkpoint: int
) -> tuple[np.ndarray, list[int]] | None:
    """Per-replicate ``challenger - baseline`` PROFILING (Primary-B, mean
    over protocols of per_protocol_regret) difference at ``checkpoint``.
    Identical pairing/warning discipline to ``u14_aggregate.paired_diffs``;
    returns ``None`` if either arm lacks the checkpoint, lacks a common
    replicate, or (pre-M10 archives) lacks ``profiling_regret`` entirely."""
    c_matches = np.nonzero(challenger.rounds == checkpoint)[0]
    b_matches = np.nonzero(baseline.rounds == checkpoint)[0]
    if c_matches.size == 0 or b_matches.size == 0:
        return None
    challenger_keys = set(challenger.records)
    baseline_keys = set(baseline.records)
    common = sorted(challenger_keys & baseline_keys)
    challenger_only = sorted(challenger_keys - baseline_keys)
    baseline_only = sorted(baseline_keys - challenger_keys)
    if challenger_only or baseline_only:
        print(
            f"WARNING: family={challenger.family} checkpoint n={checkpoint} "
            f"{challenger.arm} vs {baseline.arm} (profiling endpoint): "
            f"mismatched replicate sets -- dropping {len(challenger_only)} "
            f"replicate(s) present only in {challenger.arm} {challenger_only} "
            f"and {len(baseline_only)} replicate(s) present only in "
            f"{baseline.arm} {baseline_only}; {len(common)} replicate(s) "
            "remain paired",
            flush=True,
        )
    if not common:
        return None
    c_ridx = int(c_matches[0])
    b_ridx = int(b_matches[0])
    missing = [
        r for r in common
        if challenger.records[r].profiling_regret is None
        or baseline.records[r].profiling_regret is None
    ]
    if missing:
        print(
            f"WARNING: family={challenger.family} checkpoint n={checkpoint} "
            f"{challenger.arm} vs {baseline.arm}: {len(missing)} replicate(s) "
            f"lack profiling_regret (pre-M10 archive?) -- dropping {missing} "
            "from the profiling-endpoint paired test",
            flush=True,
        )
    common = [r for r in common if r not in missing]
    if not common:
        return None
    diffs = np.array(
        [
            challenger.records[r].profiling_regret[c_ridx]
            - baseline.records[r].profiling_regret[b_ridx]
            for r in common
        ],
        dtype=np.float64,
    )
    return diffs, common


def compute_paired_tests(
    family: str, arms: dict[str, ArmData], checkpoints: Sequence[int], rng: np.random.Generator
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if PRIMARY_CHALLENGER not in arms:
        print(
            f"WARNING: family={family} missing challenger arm "
            f"{PRIMARY_CHALLENGER!r}; skipping primary paired tests",
            flush=True,
        )
        return rows
    challenger = arms[PRIMARY_CHALLENGER]
    # M10 additive: Primary-A ("joint", the pre-existing simple_regret
    # endpoint) and Primary-B ("profiling", mean per-protocol regret) run
    # through the SAME paired-bootstrap machinery below, tagged by the
    # "endpoint" column -- see PAIRED_FIELDS.
    endpoints: tuple[tuple[str, Any], ...] = (
        ("joint", paired_diffs),
        ("profiling", paired_diffs_profiling),
    )
    for endpoint_name, diff_fn in endpoints:
        for checkpoint in checkpoints:
            for baseline_name in PRIMARY_BASELINES:
                if baseline_name not in arms:
                    print(
                        f"WARNING: family={family} missing baseline arm "
                        f"{baseline_name!r}; skipping paired test vs {baseline_name} "
                        f"at n={checkpoint}",
                        flush=True,
                    )
                    continue
                baseline = arms[baseline_name]
                result = diff_fn(challenger, baseline, checkpoint)
                if result is None:
                    print(
                        f"WARNING: family={family} no common replicates or missing "
                        f"checkpoint n={checkpoint} for {PRIMARY_CHALLENGER} "
                        f"vs {baseline_name} (endpoint={endpoint_name}); skipping",
                        flush=True,
                    )
                    continue
                diffs, common = result
                mean_point, mean_lo, mean_hi = bootstrap_mean_ci(diffs, rng)
                median_point, median_lo, median_hi = bootstrap_median_ci(diffs, rng)
                # diff = challenger - baseline; negative means the challenger
                # (shared_gpn) has LOWER regret, i.e. the challenger wins.
                mean_win = bool(mean_lo > 0.0 or mean_hi < 0.0)
                mean_winner = (
                    ("baseline" if mean_point > 0.0 else "challenger") if mean_win else "tie"
                )
                median_win = bool(median_lo > 0.0 or median_hi < 0.0)
                median_winner = (
                    ("baseline" if median_point > 0.0 else "challenger") if median_win else "tie"
                )
                win_count = int(np.sum(diffs < 0.0))
                loss_count = int(np.sum(diffs > 0.0))
                tie_count = int(np.sum(diffs == 0.0))
                rows.append(
                    {
                        "family": family,
                        "endpoint": endpoint_name,
                        "arm_challenger": PRIMARY_CHALLENGER,
                        "arm_baseline": baseline_name,
                        "checkpoint_n": checkpoint,
                        "n_paired": len(common),
                        "mean_diff": mean_point,
                        "mean_ci_lo": mean_lo,
                        "mean_ci_hi": mean_hi,
                        "mean_win": mean_win,
                        "mean_winner": mean_winner,
                        "median_diff": median_point,
                        "median_ci_lo": median_lo,
                        "median_ci_hi": median_hi,
                        "median_win": median_win,
                        "median_winner": median_winner,
                        "win_count": win_count,
                        "tie_count": tie_count,
                        "loss_count": loss_count,
                        "bootstrap_draws": BOOTSTRAP_DRAWS,
                    }
                )
    return rows


PAIRED_FIELDS: list[str] = [
    "family", "endpoint", "arm_challenger", "arm_baseline", "checkpoint_n", "n_paired",
    "mean_diff", "mean_ci_lo", "mean_ci_hi", "mean_win", "mean_winner",
    "median_diff", "median_ci_lo", "median_ci_hi", "median_win",
    "median_winner", "win_count", "tie_count", "loss_count", "bootstrap_draws",
]


# ---------------------------------------------------------------------------
# 3. Tail-failure rate (regret > 0.1), the M6 convention
# ---------------------------------------------------------------------------


def compute_tail_failure(
    ad: ArmData, checkpoints: Sequence[int], threshold: float = TAIL_FAILURE_THRESHOLD
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    replicate_indices = ad.replicate_indices
    n = len(replicate_indices)
    for checkpoint in checkpoints:
        matches = np.nonzero(ad.rounds == checkpoint)[0]
        if matches.size == 0:
            continue
        ridx = int(matches[0])
        values = np.array(
            [ad.records[r].simple_regret[ridx] for r in replicate_indices], dtype=np.float64
        )
        rate = float(np.mean(values > threshold)) if n else float("nan")
        rows.append(
            {
                "family": ad.family,
                "arm": ad.arm,
                "checkpoint_n": checkpoint,
                "n_replicates": n,
                "tail_failure_rate": rate,
                "threshold": threshold,
            }
        )
    return rows


TAIL_FAILURE_FIELDS: list[str] = [
    "family", "arm", "checkpoint_n", "n_replicates", "tail_failure_rate", "threshold",
]


# ---------------------------------------------------------------------------
# 4. Best-protocol identification rate
# ---------------------------------------------------------------------------


def compute_best_protocol_rate(
    ad: ArmData, checkpoints: Sequence[int]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    replicate_indices = ad.replicate_indices
    n = len(replicate_indices)
    for checkpoint in checkpoints:
        matches = np.nonzero(ad.rounds == checkpoint)[0]
        if matches.size == 0:
            continue
        ridx = int(matches[0])
        hits = 0
        for r in replicate_indices:
            rec = ad.records[r]
            true_protocol = int(np.argmax(rec.truth)) // GRID_SIZE_PER_PROTOCOL
            recommended_protocol = int(rec.recommendation_flat[ridx]) // GRID_SIZE_PER_PROTOCOL
            if recommended_protocol == true_protocol:
                hits += 1
        rate = hits / n if n else float("nan")
        rows.append(
            {
                "family": ad.family,
                "arm": ad.arm,
                "checkpoint_n": checkpoint,
                "n_replicates": n,
                "best_protocol_id_rate": rate,
            }
        )
    return rows


BEST_PROTOCOL_FIELDS: list[str] = [
    "family", "arm", "checkpoint_n", "n_replicates", "best_protocol_id_rate",
]


# ---------------------------------------------------------------------------
# 5. Per-protocol observation-count + posterior-RMSE transfer probe (n=16)
# ---------------------------------------------------------------------------


def compute_transfer_probe(
    ad: ArmData, probe_round: int = RMSE_PROBE_ROUND
) -> list[dict[str, Any]]:
    """Per-protocol mean observation count (from ``observed_flat[:probe_round]``)
    and mean posterior RMSE (from the additive ``mean_probe_n{probe_round}``
    field, present only for ``ARMS_WITH_POSTERIOR_MEAN``) at the transfer
    checkpoint. If a replicate's ``total_observations < probe_round`` (e.g. a
    reduced-budget smoke run), the observation count uses whatever prefix is
    available and is reported as a partial probe (not an error) -- this
    function does not otherwise gate on ``total_observations``.
    """
    rows: list[dict[str, Any]] = []
    replicate_indices = ad.replicate_indices
    n = len(replicate_indices)
    if n == 0:
        return rows
    n_protocols = ad.n_protocols
    obs_counts = np.zeros((n, n_protocols), dtype=np.float64)
    rmses = np.full((n, n_protocols), np.nan, dtype=np.float64)
    has_posterior_mean = ad.arm in ARMS_WITH_POSTERIOR_MEAN
    for i, r in enumerate(replicate_indices):
        rec = ad.records[r]
        n_prefix = min(probe_round, rec.observed_flat.shape[0])
        observed_upto = rec.observed_flat[:n_prefix]
        protocols_observed = observed_upto // GRID_SIZE_PER_PROTOCOL
        for p in range(n_protocols):
            obs_counts[i, p] = float(np.count_nonzero(protocols_observed == p))
        if has_posterior_mean and rec.mean_probe is not None and np.all(np.isfinite(rec.mean_probe)):
            for p in range(n_protocols):
                truth_p = rec.truth[p * GRID_SIZE_PER_PROTOCOL : (p + 1) * GRID_SIZE_PER_PROTOCOL]
                mean_p = rec.mean_probe[p * GRID_SIZE_PER_PROTOCOL : (p + 1) * GRID_SIZE_PER_PROTOCOL]
                rmses[i, p] = float(np.sqrt(np.mean((mean_p - truth_p) ** 2)))
    for p in range(n_protocols):
        valid = ~np.isnan(rmses[:, p])
        rows.append(
            {
                "family": ad.family,
                "arm": ad.arm,
                "probe_round": probe_round,
                "protocol": p,
                "n_replicates": n,
                "mean_observation_count": float(np.mean(obs_counts[:, p])),
                "mean_rmse": float(np.mean(rmses[valid, p])) if np.any(valid) else float("nan"),
                "rmse_n_valid": int(np.count_nonzero(valid)),
            }
        )
    return rows


TRANSFER_PROBE_FIELDS: list[str] = [
    "family", "arm", "probe_round", "protocol", "n_replicates",
    "mean_observation_count", "mean_rmse", "rmse_n_valid",
]

WALLCLOCK_FIELDS: list[str] = [
    "family", "arm", "particle_count", "round_index", "round_n",
    "n_replicates", "mean_cumulative_seconds", "mean_simple_regret",
]


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _ordered_arms(arms: dict[str, ArmData]) -> list[str]:
    return [a for a in ARM_ORDER if a in arms] + [a for a in sorted(arms) if a not in ARM_ORDER]


def figure_regret_checkpoints(
    family: str,
    arms: dict[str, ArmData],
    output_path: Path,
    dpi: int,
    checkpoints: Sequence[int] = CHECKPOINT_ROUNDS,
) -> None:
    arm_names = _ordered_arms(arms)
    fig, ax = plt.subplots(figsize=(9.6, 4.8), dpi=dpi)
    width = 0.8 / max(len(arm_names), 1)
    positions_base = np.arange(len(checkpoints), dtype=np.float64)
    colors = plt.get_cmap("tab10").colors
    for ai, arm_name in enumerate(arm_names):
        ad = arms[arm_name]
        replicate_indices = ad.replicate_indices
        data = []
        for checkpoint in checkpoints:
            matches = np.nonzero(ad.rounds == checkpoint)[0]
            if matches.size == 0:
                data.append(np.array([]))
                continue
            ridx = int(matches[0])
            data.append(
                np.array([ad.records[r].simple_regret[ridx] for r in replicate_indices])
            )
        offset = (ai - (len(arm_names) - 1) / 2.0) * width
        positions = positions_base + offset
        bp = ax.boxplot(
            data, positions=positions, widths=width * 0.9, patch_artist=True, showfliers=False,
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(colors[ai % len(colors)])
            patch.set_alpha(0.55)
        ax.plot([], [], color=colors[ai % len(colors)], linewidth=6, alpha=0.55, label=arm_name)
    ax.set_xticks(positions_base)
    ax.set_xticklabels([str(c) for c in checkpoints])
    ax.set_xlabel("observation count n")
    ax.set_ylabel("simple regret")
    ax.set_title(f"Simple regret by arm -- family {family}")
    ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def figure_paired_tests(
    family: str,
    arms: dict[str, ArmData],
    family_paired_rows: list[dict[str, Any]],
    checkpoint: int,
    output_path: Path,
    dpi: int,
) -> None:
    rows_here = [r for r in family_paired_rows if r["checkpoint_n"] == checkpoint]
    if not rows_here:
        return
    fig, axes = plt.subplots(1, len(rows_here), figsize=(5.6 * len(rows_here), 4.2), dpi=dpi)
    if len(rows_here) == 1:
        axes = [axes]
    challenger = arms[PRIMARY_CHALLENGER]
    for ax, row in zip(axes, rows_here):
        baseline = arms[row["arm_baseline"]]
        result = paired_diffs(challenger, baseline, checkpoint)
        assert result is not None  # already succeeded once in compute_paired_tests
        diffs, _ = result
        ax.hist(diffs, bins=20, color="tab:blue", alpha=0.75)
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0, label="no difference")
        ax.axvline(row["mean_diff"], color="tab:red", linewidth=1.5, label="mean diff")
        ax.axvspan(
            row["mean_ci_lo"], row["mean_ci_hi"], color="tab:red", alpha=0.15, label="mean 95% CI",
        )
        ax.set_title(
            f"{PRIMARY_CHALLENGER} - {row['arm_baseline']} (n={checkpoint})\n"
            f"winner(mean)={row['mean_winner']} win/tie/loss="
            f"{row['win_count']}/{row['tie_count']}/{row['loss_count']}",
            fontsize=9,
        )
        ax.set_xlabel("paired regret difference (challenger - baseline)")
    axes[0].set_ylabel("count (replicates)")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Primary paired tests at n={checkpoint} -- family {family}")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def figure_wallclock(family: str, arms: dict[str, ArmData], output_path: Path, dpi: int) -> None:
    arm_names = _ordered_arms(arms)
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=dpi)
    colors = plt.get_cmap("tab10").colors
    for ai, arm_name in enumerate(arm_names):
        ad = arms[arm_name]
        replicate_indices = ad.replicate_indices
        seconds_stack = np.stack([ad.records[r].seconds_by_round for r in replicate_indices])
        regret_stack = np.stack([ad.records[r].simple_regret for r in replicate_indices])
        mean_cumulative = np.cumsum(seconds_stack, axis=1).mean(axis=0)
        mean_regret = regret_stack.mean(axis=0)
        ax.plot(
            mean_cumulative, mean_regret, marker="o", markersize=3,
            color=colors[ai % len(colors)], label=arm_name,
        )
    ax.set_xscale("log")
    ax.set_xlabel("mean cumulative wall-clock seconds (log scale)")
    ax.set_ylabel("mean simple regret")
    ax.set_title(f"Regret vs. wall-clock -- family {family}")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


# ---------------------------------------------------------------------------
# summary.md
# ---------------------------------------------------------------------------


def write_summary(
    path: Path,
    args: argparse.Namespace,
    families: list[str],
    arms_by_family: dict[str, dict[str, ArmData]],
    regret_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    tail_rows: list[dict[str, Any]],
    best_protocol_rows: list[dict[str, Any]],
    transfer_rows: list[dict[str, Any]],
    wallclock_rows: list[dict[str, Any]],
    family_checkpoints: dict[str, tuple[int, ...]],
    family_primary_checkpoints: dict[str, tuple[int, ...]],
) -> None:
    lines: list[str] = []
    lines.append("# U15 comparison aggregate summary")
    lines.append("")
    lines.append(f"Run directory: `{args.run_dir}`")
    lines.append("")
    for family in families:
        arm_names = sorted(arms_by_family.get(family, {}))
        lines.append(f"- family `{family}`: arms = {', '.join(arm_names) or 'none'}")
        if family in FAMILY_EXPECTATION:
            lines.append(f"  - {FAMILY_EXPECTATION[family]}")
    lines.append("")

    lines.append(
        f"## 1. Regret checkpoints (mean/median simple regret, bootstrap "
        f"95% CI, {BOOTSTRAP_DRAWS:,} resamples)"
    )
    lines.append("")
    lines.append(
        "| family | arm | particles | n | mean regret [95% CI] | median regret [95% CI] | M |"
    )
    lines.append("|---|---|---:|---:|---|---|---:|")
    for family in families:
        arm_names = _ordered_arms(arms_by_family.get(family, {}))
        for arm in arm_names:
            for checkpoint in family_checkpoints.get(family, CHECKPOINT_ROUNDS):
                sub = [
                    r for r in regret_rows
                    if r["family"] == family and r["arm"] == arm and r["checkpoint_n"] == checkpoint
                ]
                if not sub:
                    continue
                r = sub[0]
                particles_str = f"{r['particle_count']:,}" if r["particle_count"] else "--"
                lines.append(
                    f"| {family} | {arm} | {particles_str} | {checkpoint} | "
                    f"{r['mean_regret']:.6f} [{r['mean_ci_lo']:.6f}, {r['mean_ci_hi']:.6f}] | "
                    f"{r['median_regret']:.6f} [{r['median_ci_lo']:.6f}, {r['median_ci_hi']:.6f}] | "
                    f"{r['n_replicates']} |"
                )
    lines.append("")

    # Distinct primary-checkpoint sets actually present in paired_rows --
    # family_primary_checkpoints differs between M8 (4-protocol, {16, 40})
    # and M9 (8-protocol, {12, 16}) families, so the header can no longer
    # cite one module-level PRIMARY_CHECKPOINTS tuple for every family.
    primary_checkpoints_seen = sorted({r["checkpoint_n"] for r in paired_rows}) or list(
        PRIMARY_CHECKPOINTS
    )
    lines.append(
        f"## 2. Primary paired tests (per family, at that family's own "
        f"primary checkpoints -- n in {primary_checkpoints_seen} across the "
        f"families present) ({PRIMARY_CHALLENGER} vs each baseline, "
        f"{BOOTSTRAP_DRAWS:,} paired bootstrap resamples)"
    )
    lines.append("")
    lines.append(
        "| family | n | baseline | M (paired) | mean diff [95% CI] | winner(mean) | "
        "win/tie/loss | median diff [95% CI] | winner(median) |"
    )
    lines.append("|---|---:|---|---:|---|---|---|---|---|")
    for family in families:
        for row in [r for r in paired_rows if r["family"] == family]:
            lines.append(
                f"| {family} | {row['checkpoint_n']} | {row['arm_baseline']} | "
                f"{row['n_paired']} | "
                f"{row['mean_diff']:.6f} [{row['mean_ci_lo']:.6f}, {row['mean_ci_hi']:.6f}] | "
                f"**{row['mean_winner']}** | "
                f"{row['win_count']}/{row['tie_count']}/{row['loss_count']} | "
                f"{row['median_diff']:.6f} [{row['median_ci_lo']:.6f}, {row['median_ci_hi']:.6f}] | "
                f"**{row['median_winner']}** |"
            )
    if not paired_rows:
        lines.append("| (no families had both the challenger and a baseline arm present) | | | | | | | | |")
    lines.append("")
    lines.append(
        "diff = challenger - baseline; negative favours "
        f"{PRIMARY_CHALLENGER}, positive favours the baseline; `tie` means the "
        "95% CI includes 0; win/tie/loss counts the raw per-replicate sign of "
        "the paired difference (not CI-based)."
    )
    lines.append("")

    lines.append(f"## 3. Tail-failure rate (simple regret > {TAIL_FAILURE_THRESHOLD})")
    lines.append("")
    lines.append("| family | arm | n | tail-failure rate | M |")
    lines.append("|---|---|---:|---:|---:|")
    for family in families:
        arm_names = _ordered_arms(arms_by_family.get(family, {}))
        for arm in arm_names:
            for checkpoint in family_primary_checkpoints.get(family, PRIMARY_CHECKPOINTS):
                sub = [
                    r for r in tail_rows
                    if r["family"] == family and r["arm"] == arm and r["checkpoint_n"] == checkpoint
                ]
                if not sub:
                    continue
                r = sub[0]
                lines.append(
                    f"| {family} | {arm} | {checkpoint} | {r['tail_failure_rate']:.4f} | "
                    f"{r['n_replicates']} |"
                )
    lines.append("")

    lines.append("## 4. Best-protocol identification rate")
    lines.append("")
    lines.append("| family | arm | n | rate | M |")
    lines.append("|---|---|---:|---:|---:|")
    for family in families:
        arm_names = _ordered_arms(arms_by_family.get(family, {}))
        for arm in arm_names:
            for checkpoint in family_primary_checkpoints.get(family, PRIMARY_CHECKPOINTS):
                sub = [
                    r for r in best_protocol_rows
                    if r["family"] == family and r["arm"] == arm and r["checkpoint_n"] == checkpoint
                ]
                if not sub:
                    continue
                r = sub[0]
                lines.append(
                    f"| {family} | {arm} | {checkpoint} | {r['best_protocol_id_rate']:.4f} | "
                    f"{r['n_replicates']} |"
                )
    lines.append("")

    lines.append(
        f"## 5. Per-protocol transfer probe at n={RMSE_PROBE_ROUND} "
        "(mean observation count, mean posterior RMSE vs truth)"
    )
    lines.append("")
    lines.append("| family | arm | protocol | mean obs. count | mean RMSE | RMSE M |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for family in families:
        family_arms = arms_by_family.get(family, {})
        arm_names = _ordered_arms(family_arms)
        # M9 additive: n_protocols read from the loaded data (any arm's
        # ArmData.n_protocols; all arms of one family share the same joint
        # space) rather than the M8-default module constant N_PROTOCOLS.
        n_protocols_family = (
            next(iter(family_arms.values())).n_protocols if family_arms else N_PROTOCOLS
        )
        for arm in arm_names:
            for protocol in range(n_protocols_family):
                sub = [
                    r for r in transfer_rows
                    if r["family"] == family and r["arm"] == arm and r["protocol"] == protocol
                ]
                if not sub:
                    continue
                r = sub[0]
                rmse_str = f"{r['mean_rmse']:.6f}" if not np.isnan(r["mean_rmse"]) else "n/a"
                lines.append(
                    f"| {family} | {arm} | P{protocol + 1} | "
                    f"{r['mean_observation_count']:.2f} | {rmse_str} | {r['rmse_n_valid']} |"
                )
    lines.append("")
    lines.append(
        "RMSE is `n/a` for arms with no posterior mean (`random`) or when no "
        "replicate reached the probe round with a finite snapshot."
    )
    lines.append("")

    lines.append(f"## 6. Wall-clock at the final recorded round, per arm")
    lines.append("")
    lines.append("| family | arm | particles | mean cumulative seconds | mean simple regret |")
    lines.append("|---|---|---:|---:|---:|")
    for family in families:
        arm_names = _ordered_arms(arms_by_family.get(family, {}))
        for arm in arm_names:
            sub = [r for r in wallclock_rows if r["family"] == family and r["arm"] == arm]
            if not sub:
                continue
            last = max(sub, key=lambda r: r["round_index"])
            particles_str = f"{last['particle_count']:,}" if last["particle_count"] else "--"
            lines.append(
                f"| {family} | {arm} | {particles_str} | "
                f"{last['mean_cumulative_seconds']:.3f} | {last['mean_simple_regret']:.6f} |"
            )
    lines.append("")
    lines.append(
        "Full regret-vs-wall-clock curves (every round) are in "
        "`wallclock_curves.csv` and the `wallclock_<family>.png` figures."
    )
    lines.append("")

    lines.append(f"## 7. Random-search anchor (`{RANDOM_ARM}` arm)")
    lines.append("")
    for family in families:
        random_rows = [r for r in regret_rows if r["family"] == family and r["arm"] == RANDOM_ARM]
        if not random_rows:
            lines.append(f"- family `{family}`: no `{RANDOM_ARM}` arm found.")
            continue
        # Final checkpoint is family-specific: 40 for M8's 4-protocol
        # families, 16 for M9's 8-protocol families (see
        # family_checkpoints, resolved in main()).
        final_checkpoint = family_checkpoints.get(family, CHECKPOINT_ROUNDS)[-1]
        n_final = [r for r in random_rows if r["checkpoint_n"] == final_checkpoint]
        if not n_final:
            continue
        random_regret = n_final[0]["mean_regret"]
        comparisons = []
        for arm in arms_by_family.get(family, {}):
            if arm == RANDOM_ARM:
                continue
            arm_n_final = [
                r for r in regret_rows
                if r["family"] == family and r["arm"] == arm
                and r["checkpoint_n"] == final_checkpoint
            ]
            if not arm_n_final:
                continue
            ratio = (
                arm_n_final[0]["mean_regret"] / random_regret if random_regret > 0 else float("nan")
            )
            comparisons.append(f"{arm}={ratio:.3f}x")
        lines.append(
            f"- family `{family}`: random mean regret at n={final_checkpoint} = "
            f"{random_regret:.6f}. Ratio (arm/random): {', '.join(comparisons) or 'n/a'}."
        )
    lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    started = time.time()

    families = find_families(args.run_dir, args.families)
    if not families:
        raise SystemExit(f"no families with arm data found under {args.run_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = args.output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    bootstrap_rng = np.random.default_rng(BOOTSTRAP_SEED)
    extension_bootstrap_rng = np.random.default_rng(BOOTSTRAP_EXTENSION_SEED)

    regret_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    tail_rows: list[dict[str, Any]] = []
    best_protocol_rows: list[dict[str, Any]] = []
    transfer_rows: list[dict[str, Any]] = []
    wallclock_rows: list[dict[str, Any]] = []
    arms_by_family: dict[str, dict[str, ArmData]] = {}
    # Per-family checkpoint sets (M8 4-protocol families vs M9 8-protocol
    # families -- see checkpoints_for_n_protocols), resolved from each
    # family's own loaded ArmData.n_protocols and reused below for the
    # figures and write_summary.
    family_checkpoints: dict[str, tuple[int, ...]] = {}
    family_primary_checkpoints: dict[str, tuple[int, ...]] = {}

    for family in families:
        family_dir = args.run_dir / family
        arm_names = find_arms(family_dir)
        if not arm_names:
            print(f"WARNING: family={family} has no arm subdirectories with rep_*.npz; skipping", flush=True)
            continue
        arms: dict[str, ArmData] = {}
        for arm in arm_names:
            print(f"loading family={family} arm={arm}", flush=True)
            ad = load_arm(family_dir, arm)
            arms[arm] = ad
            print(
                f"  replicates={ad.n_replicates} rounds={ad.rounds.tolist()} "
                f"particles={ad.particle_count}",
                flush=True,
            )
        arms_by_family[family] = arms

        n_protocols_family = next(iter(arms.values())).n_protocols
        checkpoint_rounds, primary_checkpoints = checkpoints_for_n_protocols(n_protocols_family)
        family_checkpoints[family] = checkpoint_rounds
        family_primary_checkpoints[family] = primary_checkpoints
        print(
            f"  family={family} n_protocols={n_protocols_family} "
            f"checkpoints={checkpoint_rounds} primary_checkpoints={primary_checkpoints}",
            flush=True,
        )

        # Preserve the bootstrap stream used by the original 16-protocol
        # analysis.  The subsequent n=40 extension uses an independent stream,
        # so adding it cannot change the archived intervals at n<=24.
        if n_protocols_family == 16:
            legacy_checkpoints = tuple(n for n in checkpoint_rounds if n <= 24)
            extension_checkpoints = tuple(n for n in checkpoint_rounds if n > 24)
            legacy_primary = tuple(n for n in primary_checkpoints if n <= 24)
            extension_primary = tuple(n for n in primary_checkpoints if n > 24)
        else:
            legacy_checkpoints = checkpoint_rounds
            extension_checkpoints = ()
            legacy_primary = primary_checkpoints
            extension_primary = ()

        for arm in sorted(arms):
            regret_rows.extend(compute_regret_checkpoints(arms[arm], legacy_checkpoints, bootstrap_rng))
            if extension_checkpoints:
                regret_rows.extend(compute_regret_checkpoints(
                    arms[arm], extension_checkpoints, extension_bootstrap_rng
                ))
            tail_rows.extend(compute_tail_failure(arms[arm], primary_checkpoints))
            best_protocol_rows.extend(compute_best_protocol_rate(arms[arm], primary_checkpoints))
            transfer_rows.extend(compute_transfer_probe(arms[arm], RMSE_PROBE_ROUND))
            wallclock_rows.extend(compute_wallclock_curve(arms[arm]))

        paired_rows.extend(compute_paired_tests(family, arms, legacy_primary, bootstrap_rng))
        if extension_primary:
            paired_rows.extend(compute_paired_tests(
                family, arms, extension_primary, extension_bootstrap_rng
            ))

    write_csv(args.output_dir / "regret_checkpoints.csv", regret_rows, REGRET_FIELDS)
    write_csv(args.output_dir / "paired_tests.csv", paired_rows, PAIRED_FIELDS)
    write_csv(args.output_dir / "tail_failure.csv", tail_rows, TAIL_FAILURE_FIELDS)
    write_csv(args.output_dir / "best_protocol_rate.csv", best_protocol_rows, BEST_PROTOCOL_FIELDS)
    write_csv(args.output_dir / "transfer_probe.csv", transfer_rows, TRANSFER_PROBE_FIELDS)
    write_csv(args.output_dir / "wallclock_curves.csv", wallclock_rows, WALLCLOCK_FIELDS)
    for name in (
        "regret_checkpoints.csv", "paired_tests.csv", "tail_failure.csv",
        "best_protocol_rate.csv", "transfer_probe.csv", "wallclock_curves.csv",
    ):
        print(f"wrote {args.output_dir / name}", flush=True)

    for family, arms in arms_by_family.items():
        regret_path = figures_dir / f"regret_checkpoints_{family}.png"
        figure_regret_checkpoints(
            family, arms, regret_path, args.dpi,
            checkpoints=family_checkpoints.get(family, CHECKPOINT_ROUNDS),
        )
        print(f"wrote {regret_path}", flush=True)

        wallclock_path = figures_dir / f"wallclock_{family}.png"
        figure_wallclock(family, arms, wallclock_path, args.dpi)
        print(f"wrote {wallclock_path}", flush=True)

        family_paired = [r for r in paired_rows if r["family"] == family]
        for checkpoint in family_primary_checkpoints.get(family, PRIMARY_CHECKPOINTS):
            if not [r for r in family_paired if r["checkpoint_n"] == checkpoint]:
                continue
            paired_path = figures_dir / f"paired_tests_{family}_n{checkpoint}.png"
            figure_paired_tests(family, arms, family_paired, checkpoint, paired_path, args.dpi)
            print(f"wrote {paired_path}", flush=True)

    summary_path = args.output_dir / "summary.md"
    write_summary(
        summary_path, args, families, arms_by_family, regret_rows, paired_rows,
        tail_rows, best_protocol_rows, transfer_rows, wallclock_rows,
        family_checkpoints, family_primary_checkpoints,
    )
    print(f"wrote {summary_path}", flush=True)
    print(f"aggregation complete in {time.time() - started:.2f}s", flush=True)


if __name__ == "__main__":
    main()
