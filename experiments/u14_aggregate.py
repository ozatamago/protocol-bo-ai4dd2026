#!/usr/bin/env python3
"""U14 aggregator: GPN-UCB vs exact single-GP-UCB comparison statistics.

Reads one U14 run directory of per-replicate ``.npz`` files -- layout
``<run-dir>/<family>/<arm>/rep_NNNN.npz`` (schema precommitted in
``U13_U14_PLAN.md`` "U14" section and the task shared context) -- and
produces exactly the preregistered analysis:

1. ``regret_checkpoints.csv`` -- per (family, arm): mean and median simple
   regret at n in {8, 14, 20}, replicate-bootstrap 95% CIs (10,000
   resamples, fixed seed).
2. ``paired_tests.csv`` -- the PRIMARY analysis, per family, at n=20:
   ``gpn_p262144`` vs ``single_fixed`` and ``gpn_p262144`` vs ``single_mle``.
   Paired per-replicate differences (matched by the replicate index parsed
   from each file's name -- both arms drew the SAME teacher/noise/initial-4
   at that index), bootstrap 95% CI of the mean and of the median
   difference (10,000 resamples, fixed seed); a win is declared when the CI
   excludes 0.
3. ``ladder.csv`` -- SECONDARY: particle-ladder monotonicity
   (``gpn_p4096`` -> ``gpn_p32768`` -> ``gpn_p262144``), same paired
   bootstrap machinery applied to consecutive rungs; flags any rung whose
   mean regret significantly *increases* with more particles.
4. ``wallclock_curves.csv`` -- per (family, arm): mean cumulative
   wall-clock seconds (per-replicate cumulative sum of ``seconds_by_round``,
   then averaged across replicates) paired with mean simple regret, at
   every recorded round.
5. Figures (150 dpi PNG, one set per family): regret-by-arm boxplots,
   primary paired-difference histograms, the particle-ladder curve, and the
   regret-vs-wall-clock curve.
6. ``summary.md`` tying all of the above together in concise English,
   including the random-search anchor and the precommitted per-family
   expectation (GPN wins on TA3, single GP wins-or-ties on TB) where the
   family name matches.

Pairing discipline (load-bearing): every replicate is identified by the
integer parsed from its OWN filename (``rep_NNNN.npz`` -> ``NNNN``), never
by its position in a directory listing. ``load_arm`` stores replicates in a
``dict[int, ReplicateRecord]`` keyed by that parsed index, and every paired
computation (primary tests, ladder) matches two arms by intersecting these
integer keys -- so pairing is correct regardless of what order the
filesystem returns files in, and correct even if the two arms' available
replicate sets differ (an incomplete run just narrows the intersection,
never silently misaligns two different teachers).

No GPU and no JAX are required -- this script only reads arrays and
computes statistics on the CPU (numpy/scipy/matplotlib only).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/cx-bayes-matplotlib")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


# ---------------------------------------------------------------------------
# Precommitted constants (U13_U14_PLAN.md "U14", task shared context)
# ---------------------------------------------------------------------------

CHECKPOINT_ROUNDS: tuple[int, ...] = (8, 14, 20)
BOOTSTRAP_DRAWS = 10_000
# Fixed seed for every bootstrap in this module (checkpoint CIs, primary
# paired tests, ladder). A single RNG is created once in main() and consumed
# sequentially in a deterministic (sorted family, sorted arm) iteration
# order, so re-running the aggregator on the same data reproduces identical
# CIs bit-for-bit.
BOOTSTRAP_SEED = 1_400_000

PRIMARY_CHECKPOINT = 20
PRIMARY_CHALLENGER = "gpn_p262144"
PRIMARY_BASELINES: tuple[str, ...] = ("single_fixed", "single_mle")

# Ladder order is small-to-large particle count -- NOT alphabetical (as
# strings, "gpn_p262144" < "gpn_p32768" < "gpn_p4096", which is backwards).
LADDER_ARMS: tuple[str, ...] = ("gpn_p4096", "gpn_p32768", "gpn_p262144")

RANDOM_ARM = "random"

# Display/plot order only (falls back to alphabetical for unrecognised arms).
ARM_ORDER: tuple[str, ...] = (
    "gpn_p4096", "gpn_p32768", "gpn_p262144", "single_fixed", "single_mle",
    RANDOM_ARM,
)

# Preregistered per-family expectations (U13_U14_PLAN.md / task shared
# context); used only to annotate summary.md, never to alter a computed
# number. Families outside this dict are reported with no expectation line.
FAMILY_EXPECTATION: dict[str, str] = {
    "TA3": (
        "depth-3 GPN teacher (outside the single GP's class) -- "
        f"preregistered expectation: {PRIMARY_CHALLENGER} beats both "
        "single-GP baselines"
    ),
    "TB": (
        "single-layer RBF GP teacher (single-GP-representable) -- "
        f"preregistered expectation: single-GP baselines beat or tie "
        f"{PRIMARY_CHALLENGER}"
    ),
    "TA5": (
        "depth-5 matched GPN teacher (outside the single GP's class) -- "
        f"preregistered expectation: {PRIMARY_CHALLENGER} beats both "
        "single-GP baselines"
    ),
    "TC": (
        "depth-5 matched GPN teacher with short inner lengthscale "
        "(typical draws have plateaus and cliffs) -- preregistered "
        f"expectation: strongest {PRIMARY_CHALLENGER} margin of the program"
    ),
}

REP_FILENAME_RE = re.compile(r"rep_(\d+)\.npz$")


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
    truth: np.ndarray  # (64,)
    rounds: np.ndarray  # (R,) int64, n from 4..20
    simple_regret: np.ndarray  # (R,)
    recommendation_index: np.ndarray  # (R,) int64
    observed_indices: np.ndarray  # (20,) int64
    seconds_by_round: np.ndarray  # (R,)
    particles: int | None
    config: dict[str, Any]
    path: Path


@dataclass
class ArmData:
    family: str
    arm: str
    # Keyed by the replicate index PARSED FROM THE FILENAME -- this is the
    # pairing key used everywhere below, never list/glob position.
    records: dict[int, ReplicateRecord]
    rounds: np.ndarray  # (R,) shared across every replicate in this arm
    particle_count: int | None

    @property
    def replicate_indices(self) -> list[int]:
        return sorted(self.records)

    @property
    def n_replicates(self) -> int:
        return len(self.records)


def find_families(run_dir: Path, families: Sequence[str] | None) -> list[str]:
    found = [
        p.name
        for p in sorted(run_dir.iterdir())
        if p.is_dir()
        and any(child.is_dir() and any(child.glob("rep_*.npz")) for child in p.iterdir())
    ]
    if not families:
        return found
    missing = [f for f in families if f not in found]
    if missing:
        raise FileNotFoundError(
            f"requested families {missing} not found under {run_dir} (found: {found})"
        )
    return [f for f in families if f in found]


def find_arms(family_dir: Path) -> list[str]:
    return sorted(
        p.name for p in family_dir.iterdir() if p.is_dir() and any(p.glob("rep_*.npz"))
    )


def parse_replicate_index(path: Path) -> int:
    match = REP_FILENAME_RE.search(path.name)
    if not match:
        raise ValueError(f"cannot parse replicate index from filename: {path}")
    return int(match.group(1))


def extract_particle_count(config: dict[str, Any]) -> int | None:
    """Best-effort particle count lookup; tolerant of where the driver put it.

    The task shared context specifies ``config_json`` carries "hypers/
    particles" without pinning an exact key path, and non-GPN arms
    (single_fixed/single_mle/random) simply have none. Tries, in order: a
    top-level "particles" key, then "hypers"/"particles", then
    "hypers"/"learner"/"particles" (matching U13's ``hypers: {teacher,
    learner}`` nesting convention).
    """
    if config.get("particles") is not None:
        return int(config["particles"])
    hypers = config.get("hypers")
    if isinstance(hypers, dict):
        if hypers.get("particles") is not None:
            return int(hypers["particles"])
        learner = hypers.get("learner")
        if isinstance(learner, dict) and learner.get("particles") is not None:
            return int(learner["particles"])
    return None


def particle_count_for_arm(arm_data: ArmData, arm_name: str) -> int | None:
    if arm_data.particle_count is not None:
        return arm_data.particle_count
    match = re.search(r"_p(\d+)$", arm_name)
    return int(match.group(1)) if match else None


def load_arm(
    family_dir: Path, arm: str, paths: list[Path] | None = None
) -> ArmData:
    """Load every ``rep_*.npz`` in ``family_dir/arm`` into an ``ArmData``.

    ``paths`` defaults to ``(family_dir/arm).glob("rep_*.npz")`` but can be
    passed explicitly (e.g. in a deliberately shuffled or reordered list) --
    the result is identical either way, because every replicate is keyed by
    the integer parsed from its own filename, not by its position in
    ``paths``. This parameter exists specifically so pairing-by-index can be
    unit-tested against pairing-by-file-order without depending on
    filesystem iteration order.
    """
    arm_dir = family_dir / arm
    if paths is None:
        paths = list(arm_dir.glob("rep_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no rep_*.npz files under {arm_dir}")

    records: dict[int, ReplicateRecord] = {}
    rounds_ref: np.ndarray | None = None
    particle_counts: list[int] = []

    for path in paths:
        replicate = parse_replicate_index(path)
        if replicate in records:
            raise ValueError(
                f"duplicate replicate index {replicate} under {arm_dir} "
                f"(already loaded from another file, also found at {path})"
            )
        with np.load(path, allow_pickle=False) as data:
            truth = np.asarray(data["truth"], dtype=np.float64)
            rounds = np.asarray(data["rounds"], dtype=np.int64)
            simple_regret = np.asarray(data["simple_regret"], dtype=np.float64)
            recommendation_index = np.asarray(data["recommendation_index"], dtype=np.int64)
            observed_indices = np.asarray(data["observed_indices"], dtype=np.int64)
            seconds_by_round = np.asarray(data["seconds_by_round"], dtype=np.float64)
            config = json.loads(str(data["config_json"].item()))

        if truth.shape != (64,):
            raise ValueError(f"{path}: truth has shape {truth.shape}, expected (64,)")
        # Per-file total_observations (schema: "observed_indices int64
        # (total_observations,)") is NOT a hardcoded 20 -- production runs
        # always pass --total-observations 20, but smoke tests and a possible
        # depth-5 extension to 30 (U13_U14_PLAN.md "U14" section) do not, so
        # the expected length is read off the file's own final round count.
        expected_total_observations = int(rounds[-1]) if rounds.size else 0
        if observed_indices.shape != (expected_total_observations,):
            raise ValueError(
                f"{path}: observed_indices has shape {observed_indices.shape}, "
                f"expected ({expected_total_observations},) from rounds[-1]"
            )
        r = rounds.shape[0]
        for name, arr in (
            ("simple_regret", simple_regret),
            ("recommendation_index", recommendation_index),
            ("seconds_by_round", seconds_by_round),
        ):
            if arr.shape != (r,):
                raise ValueError(
                    f"{path}: {name} has shape {arr.shape}, expected ({r},) to match rounds"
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
            rounds=rounds,
            simple_regret=simple_regret,
            recommendation_index=recommendation_index,
            observed_indices=observed_indices,
            seconds_by_round=seconds_by_round,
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
    return ArmData(
        family=family_dir.name,
        arm=arm,
        records=records,
        rounds=rounds_ref,
        particle_count=particle_count,
    )


# ---------------------------------------------------------------------------
# Bootstrap primitives
# ---------------------------------------------------------------------------


def bootstrap_mean_ci(
    values: np.ndarray, rng: np.random.Generator, draws: int = BOOTSTRAP_DRAWS
) -> tuple[float, float, float]:
    """Return (point mean, bootstrap 2.5%, bootstrap 97.5%) via iid resampling."""
    n = values.shape[0]
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(np.mean(values))
    idx = rng.integers(0, n, size=(draws, n))
    boot = values[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return point, float(lo), float(hi)


def bootstrap_median_ci(
    values: np.ndarray, rng: np.random.Generator, draws: int = BOOTSTRAP_DRAWS
) -> tuple[float, float, float]:
    """Return (point median, bootstrap 2.5%, bootstrap 97.5%) via iid resampling."""
    n = values.shape[0]
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(np.median(values))
    idx = rng.integers(0, n, size=(draws, n))
    boot = np.median(values[idx], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return point, float(lo), float(hi)


def paired_diffs(
    challenger: ArmData, baseline: ArmData, checkpoint: int
) -> tuple[np.ndarray, list[int]] | None:
    """Per-replicate ``challenger - baseline`` simple-regret difference at ``checkpoint``.

    Pairs strictly by the integer replicate index common to both arms'
    ``records`` dicts (see ``load_arm``'s docstring) -- never by list
    position. Returns ``None`` if either arm lacks the checkpoint round or
    the two arms share no replicate index. Whenever the two arms'
    replicate sets are not IDENTICAL (whether or not they overlap at all),
    a WARNING names the dropped replicate indices loudly -- silent
    narrowing of the paired set is never acceptable, per the preregistered
    analysis plan.
    """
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
            f"{challenger.arm} vs {baseline.arm}: mismatched replicate sets -- "
            f"dropping {len(challenger_only)} replicate(s) present only in "
            f"{challenger.arm} {challenger_only} and {len(baseline_only)} "
            f"replicate(s) present only in {baseline.arm} {baseline_only}; "
            f"{len(common)} replicate(s) remain paired",
            flush=True,
        )
    if not common:
        return None
    c_ridx = int(c_matches[0])
    b_ridx = int(b_matches[0])
    diffs = np.array(
        [
            challenger.records[r].simple_regret[c_ridx]
            - baseline.records[r].simple_regret[b_ridx]
            for r in common
        ],
        dtype=np.float64,
    )
    return diffs, common


# ---------------------------------------------------------------------------
# 1. Regret checkpoints
# ---------------------------------------------------------------------------


def compute_regret_checkpoints(
    ad: ArmData, rng: np.random.Generator
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    replicate_indices = ad.replicate_indices
    n = len(replicate_indices)
    for checkpoint in CHECKPOINT_ROUNDS:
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
            [ad.records[r].simple_regret[ridx] for r in replicate_indices],
            dtype=np.float64,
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
# 2. Primary paired tests (n=20)
# ---------------------------------------------------------------------------


def compute_paired_tests(
    family: str, arms: dict[str, ArmData], rng: np.random.Generator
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
    for baseline_name in PRIMARY_BASELINES:
        if baseline_name not in arms:
            print(
                f"WARNING: family={family} missing baseline arm "
                f"{baseline_name!r}; skipping paired test vs {baseline_name}",
                flush=True,
            )
            continue
        baseline = arms[baseline_name]
        result = paired_diffs(challenger, baseline, PRIMARY_CHECKPOINT)
        if result is None:
            print(
                f"WARNING: family={family} no common replicates or missing "
                f"checkpoint n={PRIMARY_CHECKPOINT} for {PRIMARY_CHALLENGER} "
                f"vs {baseline_name}; skipping",
                flush=True,
            )
            continue
        diffs, common = result
        mean_point, mean_lo, mean_hi = bootstrap_mean_ci(diffs, rng)
        median_point, median_lo, median_hi = bootstrap_median_ci(diffs, rng)
        # diff = challenger - baseline; a negative diff means the challenger
        # (gpn_p262144) has LOWER regret, i.e. the challenger wins.
        mean_win = bool(mean_lo > 0.0 or mean_hi < 0.0)
        mean_winner = ("baseline" if mean_point > 0.0 else "challenger") if mean_win else "tie"
        median_win = bool(median_lo > 0.0 or median_hi < 0.0)
        median_winner = (
            ("baseline" if median_point > 0.0 else "challenger") if median_win else "tie"
        )
        rows.append(
            {
                "family": family,
                "arm_challenger": PRIMARY_CHALLENGER,
                "arm_baseline": baseline_name,
                "checkpoint_n": PRIMARY_CHECKPOINT,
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
                "bootstrap_draws": BOOTSTRAP_DRAWS,
            }
        )
    return rows


PAIRED_FIELDS: list[str] = [
    "family", "arm_challenger", "arm_baseline", "checkpoint_n", "n_paired",
    "mean_diff", "mean_ci_lo", "mean_ci_hi", "mean_win", "mean_winner",
    "median_diff", "median_ci_lo", "median_ci_hi", "median_win",
    "median_winner", "bootstrap_draws",
]


# ---------------------------------------------------------------------------
# 3. Particle-ladder monotonicity (secondary)
# ---------------------------------------------------------------------------


def compute_ladder(
    family: str, arms: dict[str, ArmData], rng: np.random.Generator
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    present = [a for a in LADDER_ARMS if a in arms]
    if len(present) < 2:
        if present:
            print(
                f"WARNING: family={family} has only {len(present)} ladder "
                f"arm(s) present ({present}); need >=2 for monotonicity, "
                "skipping",
                flush=True,
            )
        return rows
    for lo_name, hi_name in zip(present[:-1], present[1:]):
        lo_arm, hi_arm = arms[lo_name], arms[hi_name]
        for checkpoint in CHECKPOINT_ROUNDS:
            result = paired_diffs(hi_arm, lo_arm, checkpoint)
            if result is None:
                print(
                    f"WARNING: family={family} no common replicates/"
                    f"checkpoint n={checkpoint} for ladder pair "
                    f"{lo_name}->{hi_name}; skipping",
                    flush=True,
                )
                continue
            diffs, common = result  # hi - lo; positive = regret got WORSE
            diff_point, diff_lo, diff_hi = bootstrap_mean_ci(diffs, rng)
            violation = bool(diff_lo > 0.0)  # significant increase w/ more particles
            lo_ridx = int(np.nonzero(lo_arm.rounds == checkpoint)[0][0])
            hi_ridx = int(np.nonzero(hi_arm.rounds == checkpoint)[0][0])
            mean_lo_regret = float(
                np.mean([lo_arm.records[r].simple_regret[lo_ridx] for r in common])
            )
            mean_hi_regret = float(
                np.mean([hi_arm.records[r].simple_regret[hi_ridx] for r in common])
            )
            rows.append(
                {
                    "family": family,
                    "checkpoint_n": checkpoint,
                    "arm_lo": lo_name,
                    "particles_lo": particle_count_for_arm(lo_arm, lo_name),
                    "arm_hi": hi_name,
                    "particles_hi": particle_count_for_arm(hi_arm, hi_name),
                    "n_paired": len(common),
                    "mean_regret_lo": mean_lo_regret,
                    "mean_regret_hi": mean_hi_regret,
                    "diff_mean": diff_point,
                    "diff_ci_lo": diff_lo,
                    "diff_ci_hi": diff_hi,
                    "violation": violation,
                    "bootstrap_draws": BOOTSTRAP_DRAWS,
                }
            )
    return rows


LADDER_FIELDS: list[str] = [
    "family", "checkpoint_n", "arm_lo", "particles_lo", "arm_hi",
    "particles_hi", "n_paired", "mean_regret_lo", "mean_regret_hi",
    "diff_mean", "diff_ci_lo", "diff_ci_hi", "violation", "bootstrap_draws",
]


# ---------------------------------------------------------------------------
# 4. Regret-vs-wall-clock curves
# ---------------------------------------------------------------------------


def compute_wallclock_curve(ad: ArmData) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    replicate_indices = ad.replicate_indices
    n = len(replicate_indices)
    seconds_stack = np.stack(
        [ad.records[r].seconds_by_round for r in replicate_indices]
    )  # (M, R)
    regret_stack = np.stack(
        [ad.records[r].simple_regret for r in replicate_indices]
    )  # (M, R)
    cumulative = np.cumsum(seconds_stack, axis=1)  # per-replicate cumulative, (M, R)
    mean_cumulative = cumulative.mean(axis=0)  # (R,)
    mean_regret = regret_stack.mean(axis=0)  # (R,)
    for i, round_n in enumerate(ad.rounds):
        rows.append(
            {
                "family": ad.family,
                "arm": ad.arm,
                "particle_count": ad.particle_count,
                "round_index": i,
                "round_n": int(round_n),
                "n_replicates": n,
                "mean_cumulative_seconds": float(mean_cumulative[i]),
                "mean_simple_regret": float(mean_regret[i]),
            }
        )
    return rows


WALLCLOCK_FIELDS: list[str] = [
    "family", "arm", "particle_count", "round_index", "round_n",
    "n_replicates", "mean_cumulative_seconds", "mean_simple_regret",
]


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _ordered_arms(arms: dict[str, ArmData]) -> list[str]:
    return [a for a in ARM_ORDER if a in arms] + [
        a for a in sorted(arms) if a not in ARM_ORDER
    ]


def figure_regret_checkpoints(
    family: str, arms: dict[str, ArmData], output_path: Path, dpi: int
) -> None:
    arm_names = _ordered_arms(arms)
    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=dpi)
    width = 0.8 / max(len(arm_names), 1)
    positions_base = np.arange(len(CHECKPOINT_ROUNDS), dtype=np.float64)
    colors = plt.get_cmap("tab10").colors
    for ai, arm_name in enumerate(arm_names):
        ad = arms[arm_name]
        replicate_indices = ad.replicate_indices
        data = []
        for checkpoint in CHECKPOINT_ROUNDS:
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
            data, positions=positions, widths=width * 0.9,
            patch_artist=True, showfliers=False,
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(colors[ai % len(colors)])
            patch.set_alpha(0.55)
        ax.plot(
            [], [], color=colors[ai % len(colors)], linewidth=6, alpha=0.55,
            label=arm_name,
        )
    ax.set_xticks(positions_base)
    ax.set_xticklabels([str(c) for c in CHECKPOINT_ROUNDS])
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
    output_path: Path,
    dpi: int,
) -> None:
    if not family_paired_rows:
        return
    fig, axes = plt.subplots(
        1, len(family_paired_rows), figsize=(5.6 * len(family_paired_rows), 4.2), dpi=dpi,
    )
    if len(family_paired_rows) == 1:
        axes = [axes]
    challenger = arms[PRIMARY_CHALLENGER]
    for ax, row in zip(axes, family_paired_rows):
        baseline = arms[row["arm_baseline"]]
        result = paired_diffs(challenger, baseline, PRIMARY_CHECKPOINT)
        assert result is not None  # already succeeded once in compute_paired_tests
        diffs, _ = result
        ax.hist(diffs, bins=20, color="tab:blue", alpha=0.75)
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0, label="no difference")
        ax.axvline(row["mean_diff"], color="tab:red", linewidth=1.5, label="mean diff")
        ax.axvspan(
            row["mean_ci_lo"], row["mean_ci_hi"], color="tab:red", alpha=0.15,
            label="mean 95% CI",
        )
        ax.set_title(
            f"{PRIMARY_CHALLENGER} - {row['arm_baseline']}\n"
            f"winner(mean)={row['mean_winner']}, winner(median)={row['median_winner']}",
            fontsize=9,
        )
        ax.set_xlabel("paired regret difference (challenger - baseline)")
    axes[0].set_ylabel("count (replicates)")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Primary paired tests at n={PRIMARY_CHECKPOINT} -- family {family}")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def figure_ladder(
    family: str, checkpoint_rows: list[dict[str, Any]], output_path: Path, dpi: int
) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=dpi)
    colors = plt.get_cmap("tab10").colors
    any_plotted = False
    for i, checkpoint in enumerate(CHECKPOINT_ROUNDS):
        sub = [
            r
            for r in checkpoint_rows
            if r["family"] == family
            and r["checkpoint_n"] == checkpoint
            and r["arm"] in LADDER_ARMS
        ]
        sub_sorted = sorted(sub, key=lambda r: LADDER_ARMS.index(r["arm"]))
        if not sub_sorted:
            continue
        xs = [r["particle_count"] for r in sub_sorted]
        ys = [r["mean_regret"] for r in sub_sorted]
        err_lo = [max(0.0, r["mean_regret"] - r["mean_ci_lo"]) for r in sub_sorted]
        err_hi = [max(0.0, r["mean_ci_hi"] - r["mean_regret"]) for r in sub_sorted]
        ax.errorbar(
            xs, ys, yerr=[err_lo, err_hi], marker="o", capsize=3,
            label=f"n={checkpoint}", color=colors[i % len(colors)],
        )
        any_plotted = True
    if not any_plotted:
        plt.close(fig)
        return
    ax.set_xscale("log")
    ax.set_xlabel("particles (log scale)")
    ax.set_ylabel("mean simple regret (bootstrap 95% CI)")
    ax.set_title(f"Particle-ladder monotonicity -- family {family}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def figure_wallclock(
    family: str, arms: dict[str, ArmData], output_path: Path, dpi: int
) -> None:
    arm_names = _ordered_arms(arms)
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=dpi)
    colors = plt.get_cmap("tab10").colors
    for ai, arm_name in enumerate(arm_names):
        ad = arms[arm_name]
        replicate_indices = ad.replicate_indices
        seconds_stack = np.stack(
            [ad.records[r].seconds_by_round for r in replicate_indices]
        )
        regret_stack = np.stack(
            [ad.records[r].simple_regret for r in replicate_indices]
        )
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
# CSV / summary writers
# ---------------------------------------------------------------------------


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(
    path: Path,
    args: argparse.Namespace,
    families: list[str],
    arms_by_family: dict[str, dict[str, ArmData]],
    regret_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    ladder_rows: list[dict[str, Any]],
    wallclock_rows: list[dict[str, Any]],
) -> None:
    lines: list[str] = []
    lines.append("# U14 aggregate summary")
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
            for checkpoint in CHECKPOINT_ROUNDS:
                sub = [
                    r
                    for r in regret_rows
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

    lines.append(
        f"## 2. Primary paired tests at n={PRIMARY_CHECKPOINT} "
        f"({PRIMARY_CHALLENGER} vs each single-GP baseline, {BOOTSTRAP_DRAWS:,} "
        "paired bootstrap resamples)"
    )
    lines.append("")
    lines.append(
        "| family | baseline | M (paired) | mean diff [95% CI] | winner(mean) | "
        "median diff [95% CI] | winner(median) |"
    )
    lines.append("|---|---|---:|---|---|---|---|")
    for family in families:
        for row in [r for r in paired_rows if r["family"] == family]:
            lines.append(
                f"| {family} | {row['arm_baseline']} | {row['n_paired']} | "
                f"{row['mean_diff']:.6f} [{row['mean_ci_lo']:.6f}, {row['mean_ci_hi']:.6f}] | "
                f"**{row['mean_winner']}** | "
                f"{row['median_diff']:.6f} [{row['median_ci_lo']:.6f}, {row['median_ci_hi']:.6f}] | "
                f"**{row['median_winner']}** |"
            )
    if not paired_rows:
        lines.append("| (no families had both the challenger and a baseline arm present) | | | | | | |")
    lines.append("")
    lines.append(
        "diff = challenger - baseline; negative favours "
        f"{PRIMARY_CHALLENGER}, positive favours the baseline; `tie` means the "
        "95% CI includes 0."
    )
    lines.append("")

    lines.append(
        "## 3. Particle-ladder monotonicity (secondary; regret should be "
        "non-increasing as particles increase)"
    )
    lines.append("")
    lines.append(
        "| family | n | arm_lo -> arm_hi | particles | mean regret lo -> hi | "
        "diff (hi-lo) [95% CI] | violation? |"
    )
    lines.append("|---|---:|---|---|---|---|---|")
    for family in families:
        family_ladder = [r for r in ladder_rows if r["family"] == family]
        for row in family_ladder:
            lines.append(
                f"| {family} | {row['checkpoint_n']} | "
                f"{row['arm_lo']} -> {row['arm_hi']} | "
                f"{row['particles_lo']:,} -> {row['particles_hi']:,} | "
                f"{row['mean_regret_lo']:.6f} -> {row['mean_regret_hi']:.6f} | "
                f"{row['diff_mean']:.6f} [{row['diff_ci_lo']:.6f}, {row['diff_ci_hi']:.6f}] | "
                f"{'**VIOLATION**' if row['violation'] else 'ok'} |"
            )
        if family_ladder:
            overall_ok = not any(r["violation"] for r in family_ladder)
            lines.append(
                f"| {family} | -- | **overall** | -- | -- | -- | "
                f"{'ok (monotonic within CIs)' if overall_ok else '**one or more VIOLATIONS**'} |"
            )
    if not ladder_rows:
        lines.append("| (no family had >=2 particle-ladder arms present) | | | | | | |")
    lines.append("")

    lines.append("## 4. Wall-clock at the final recorded round (n=20), per arm")
    lines.append("")
    lines.append("| family | arm | particles | mean cumulative seconds | mean simple regret |")
    lines.append("|---|---|---:|---:|---:|")
    for family in families:
        arm_names = _ordered_arms(arms_by_family.get(family, {}))
        for arm in arm_names:
            sub = [
                r for r in wallclock_rows if r["family"] == family and r["arm"] == arm
            ]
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
        "Full regret-vs-wall-clock curves (every round, not just the final "
        "one) are in `wallclock_curves.csv` and the `wallclock_<family>.png` "
        "figures."
    )
    lines.append("")

    lines.append(f"## 5. Random-search anchor (`{RANDOM_ARM}` arm)")
    lines.append("")
    for family in families:
        random_rows = [
            r for r in regret_rows if r["family"] == family and r["arm"] == RANDOM_ARM
        ]
        if not random_rows:
            lines.append(f"- family `{family}`: no `{RANDOM_ARM}` arm found.")
            continue
        n20 = [r for r in random_rows if r["checkpoint_n"] == PRIMARY_CHECKPOINT]
        if not n20:
            continue
        random_regret = n20[0]["mean_regret"]
        comparisons = []
        for arm in arms_by_family.get(family, {}):
            if arm == RANDOM_ARM:
                continue
            arm_n20 = [
                r
                for r in regret_rows
                if r["family"] == family and r["arm"] == arm and r["checkpoint_n"] == PRIMARY_CHECKPOINT
            ]
            if not arm_n20:
                continue
            ratio = (
                arm_n20[0]["mean_regret"] / random_regret if random_regret > 0 else float("nan")
            )
            comparisons.append(f"{arm}={ratio:.3f}x")
        lines.append(
            f"- family `{family}`: random mean regret at n={PRIMARY_CHECKPOINT} = "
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

    regret_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    ladder_rows: list[dict[str, Any]] = []
    wallclock_rows: list[dict[str, Any]] = []
    arms_by_family: dict[str, dict[str, ArmData]] = {}

    for family in families:
        family_dir = args.run_dir / family
        arm_names = find_arms(family_dir)
        if not arm_names:
            print(
                f"WARNING: family={family} has no arm subdirectories with "
                "rep_*.npz; skipping",
                flush=True,
            )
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

        for arm in sorted(arms):
            regret_rows.extend(compute_regret_checkpoints(arms[arm], bootstrap_rng))

        paired_rows.extend(compute_paired_tests(family, arms, bootstrap_rng))
        ladder_rows.extend(compute_ladder(family, arms, bootstrap_rng))

        for arm in sorted(arms):
            wallclock_rows.extend(compute_wallclock_curve(arms[arm]))

    write_csv(args.output_dir / "regret_checkpoints.csv", regret_rows, REGRET_FIELDS)
    write_csv(args.output_dir / "paired_tests.csv", paired_rows, PAIRED_FIELDS)
    write_csv(args.output_dir / "ladder.csv", ladder_rows, LADDER_FIELDS)
    write_csv(args.output_dir / "wallclock_curves.csv", wallclock_rows, WALLCLOCK_FIELDS)
    for name in (
        "regret_checkpoints.csv", "paired_tests.csv", "ladder.csv", "wallclock_curves.csv",
    ):
        print(f"wrote {args.output_dir / name}", flush=True)

    for family, arms in arms_by_family.items():
        regret_path = figures_dir / f"regret_checkpoints_{family}.png"
        figure_regret_checkpoints(family, arms, regret_path, args.dpi)
        print(f"wrote {regret_path}", flush=True)

        wallclock_path = figures_dir / f"wallclock_{family}.png"
        figure_wallclock(family, arms, wallclock_path, args.dpi)
        print(f"wrote {wallclock_path}", flush=True)

        family_paired = [r for r in paired_rows if r["family"] == family]
        if family_paired:
            paired_path = figures_dir / f"paired_tests_{family}.png"
            figure_paired_tests(family, arms, family_paired, paired_path, args.dpi)
            print(f"wrote {paired_path}", flush=True)

        ladder_present = [a for a in LADDER_ARMS if a in arms]
        if len(ladder_present) >= 2:
            ladder_path = figures_dir / f"ladder_{family}.png"
            figure_ladder(family, regret_rows, ladder_path, args.dpi)
            print(f"wrote {ladder_path}", flush=True)

    summary_path = args.output_dir / "summary.md"
    write_summary(
        summary_path, args, families, arms_by_family, regret_rows, paired_rows,
        ladder_rows, wallclock_rows,
    )
    print(f"wrote {summary_path}", flush=True)
    print(f"aggregation complete in {time.time() - started:.2f}s", flush=True)


if __name__ == "__main__":
    main()
