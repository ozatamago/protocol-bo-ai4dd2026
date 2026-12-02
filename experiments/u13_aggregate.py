#!/usr/bin/env python3
"""U13 aggregator: calibration and optimization-stability statistics.

Reads one or two run directories of per-replicate ``.npz`` files written by
the (not-yet-written) U13 replication driver -- one subdirectory per teacher
family, one ``rep_NNNN.npz`` per replicate, schema precommitted in
``U13_U14_PLAN.md`` -- and produces:

1. ``coverage_by_cell.csv`` + a 95% coverage heatmap figure per family/run.
2. ``pit_ks.csv`` (per-x KS test) + ``pit_pooled_bootstrap.csv`` (pooled-across-x
   PIT, replicate-level cluster bootstrap against Uniform(0,1) -- points
   within one teacher/replicate are correlated, so the pooled histogram is
   tested only via cluster resampling of whole replicates, never a per-point
   KS test) + pooled PIT histograms per family/run at n in {8,14,20}.
3. ``calibration_curve.csv`` + a nominal-vs-empirical figure per family, with
   a replicate-level cluster bootstrap.
4. ``regret_checkpoints.csv`` + a box/strip figure of simple regret per
   family at n in {8,14,20}.
5. ``diagnostics.csv`` covering ESS, pCN acceptance, CDF-inversion error, and
   a loud non-finite guard.
6. When exactly two run directories are given (a low/high particle-count
   pilot pair): ``gate_summary.json`` recording every number in the
   precommitted pilot gate, plus ``summary.md`` covering all of the above in
   concise English.

No GPU and no JAX are required -- this script only reads arrays and computes
statistics on the CPU.
"""

from __future__ import annotations

import argparse
import csv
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
from scipy import stats  # noqa: E402


# ---------------------------------------------------------------------------
# Precommitted constants (U13_U14_PLAN.md)
# ---------------------------------------------------------------------------

QUANTILE_LEVELS: tuple[float, ...] = (
    0.005, 0.025, 0.05, 0.10, 0.25, 0.75, 0.90, 0.95, 0.975, 0.995,
)
_LEVEL_TO_INDEX: dict[float, int] = {
    level: index for index, level in enumerate(QUANTILE_LEVELS)
}
BAND_LEVELS: dict[int, tuple[float, float]] = {
    50: (0.25, 0.75),
    80: (0.10, 0.90),
    90: (0.05, 0.95),
    95: (0.025, 0.975),
    99: (0.005, 0.995),
}
BAND_INDEX: dict[int, tuple[int, int]] = {
    level: (_LEVEL_TO_INDEX[lo], _LEVEL_TO_INDEX[hi])
    for level, (lo, hi) in BAND_LEVELS.items()
}
CALIBRATION_LEVELS: tuple[int, ...] = (50, 80, 90, 95, 99)
CHECKPOINT_ROUNDS: tuple[int, ...] = (8, 14, 20)
PIT_ROUNDS: tuple[int, ...] = (8, 14, 20)
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 1301400
BH_ALPHA = 0.05
CDF_ERROR_TOLERANCE = 1e-9
GATE_DELTA_PP_THRESHOLD = 1.0
PCN_ACCEPTANCE_HEALTHY = (0.10, 0.60)
FINITE_CHECK_FIELDS: tuple[str, ...] = (
    "truth", "mean", "sd", "quantiles", "pit", "rmse",
    "integrated_variance", "simple_regret", "ess", "max_cdf_error",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dirs",
        type=Path,
        nargs="+",
        required=True,
        help=(
            "One run directory, or two (first=low particle count, "
            "second=high) for the pilot gate."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--families",
        nargs="+",
        default=None,
        help="Restrict to these family subdirectory names (default: all found).",
    )
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args()
    if len(args.run_dirs) not in (1, 2):
        parser.error("--run-dirs accepts exactly one or two directories")
    args.run_dirs = [d.resolve() for d in args.run_dirs]
    for run_dir in args.run_dirs:
        if not run_dir.is_dir():
            parser.error(f"--run-dirs: {run_dir} is not a directory")
    args.output_dir = (
        args.run_dirs[0] / "aggregate"
        if args.output_dir is None
        else args.output_dir.resolve()
    )
    return args


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


@dataclass
class FamilyData:
    family: str
    run_label: str
    run_dir: Path
    particle_count: int | None
    x: np.ndarray  # (64,)
    rounds: np.ndarray  # (R,)
    truth: np.ndarray  # (M, 64)
    quantiles: np.ndarray  # (M, R, 10, 64)
    mean: np.ndarray  # (M, R, 64)
    sd: np.ndarray  # (M, R, 64)
    pit: np.ndarray  # (M, R, 64)
    rmse: np.ndarray  # (M, R)
    integrated_variance: np.ndarray  # (M, R)
    simple_regret: np.ndarray  # (M, R)
    ess: np.ndarray  # (M, R)
    resampling_count: np.ndarray  # (M, R)
    pcn_acceptance: np.ndarray  # (M, R)
    max_cdf_error: np.ndarray  # (M, R)
    recommendation_index: np.ndarray  # (M, R)
    true_maximizer_index: np.ndarray  # (M,)
    replicate_paths: list[Path]

    @property
    def n_replicates(self) -> int:
        return int(self.truth.shape[0])


def find_families(run_dir: Path, families: Sequence[str] | None) -> list[str]:
    found = sorted(
        p.name for p in run_dir.iterdir() if p.is_dir() and any(p.glob("rep_*.npz"))
    )
    if not families:
        return found
    missing = [f for f in families if f not in found]
    if missing:
        raise FileNotFoundError(
            f"requested families {missing} not found under {run_dir} "
            f"(found: {found})"
        )
    return [f for f in families if f in found]


_STACK_KEYS: tuple[str, ...] = (
    "truth", "quantiles", "mean", "sd", "pit", "rmse", "integrated_variance",
    "simple_regret", "ess", "resampling_count", "pcn_acceptance",
    "max_cdf_error", "recommendation_index", "true_maximizer_index",
)


def load_family(run_dir: Path, family: str, run_label: str) -> FamilyData:
    family_dir = run_dir / family
    paths = sorted(family_dir.glob("rep_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no rep_*.npz files under {family_dir}")
    stacked: dict[str, list[np.ndarray]] = {key: [] for key in _STACK_KEYS}
    x_ref: np.ndarray | None = None
    rounds_ref: np.ndarray | None = None
    particle_counts: list[int] = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            x = np.asarray(data["x"], dtype=np.float64)
            rounds = np.asarray(data["rounds"], dtype=np.int64)
            if x_ref is None:
                x_ref = x
            elif x.shape != x_ref.shape or not np.allclose(x, x_ref):
                raise ValueError(f"{path}: grid x mismatch within family {family}")
            if rounds_ref is None:
                rounds_ref = rounds
            elif not np.array_equal(rounds, rounds_ref):
                raise ValueError(f"{path}: rounds mismatch within family {family}")
            for key in _STACK_KEYS:
                stacked[key].append(np.asarray(data[key]))
            try:
                config = json.loads(str(data["config_json"].item()))
                particle_counts.append(int(config["particles"]))
            except Exception:  # noqa: BLE001 -- provenance only, never fatal
                pass
    assert x_ref is not None and rounds_ref is not None
    particle_count = particle_counts[0] if particle_counts else None
    if particle_counts and any(p != particle_count for p in particle_counts):
        print(
            f"WARNING: family={family} run={run_label} has replicates with "
            f"differing particle counts {sorted(set(particle_counts))}; "
            f"reporting the first ({particle_count})",
            flush=True,
        )
    return FamilyData(
        family=family,
        run_label=run_label,
        run_dir=run_dir,
        particle_count=particle_count,
        x=x_ref,
        rounds=rounds_ref,
        truth=np.stack(stacked["truth"]),
        quantiles=np.stack(stacked["quantiles"]),
        mean=np.stack(stacked["mean"]),
        sd=np.stack(stacked["sd"]),
        pit=np.stack(stacked["pit"]),
        rmse=np.stack(stacked["rmse"]),
        integrated_variance=np.stack(stacked["integrated_variance"]),
        simple_regret=np.stack(stacked["simple_regret"]),
        ess=np.stack(stacked["ess"]),
        resampling_count=np.stack(stacked["resampling_count"]),
        pcn_acceptance=np.stack(stacked["pcn_acceptance"]),
        max_cdf_error=np.stack(stacked["max_cdf_error"]),
        recommendation_index=np.stack(stacked["recommendation_index"]),
        true_maximizer_index=np.asarray(
            stacked["true_maximizer_index"], dtype=np.int64
        ).reshape(-1),
        replicate_paths=paths,
    )


# ---------------------------------------------------------------------------
# Statistics primitives
# ---------------------------------------------------------------------------


def wilson_interval(
    k: np.ndarray, n: int, confidence: float = 0.95
) -> tuple[np.ndarray, np.ndarray]:
    z = float(stats.norm.ppf(0.5 + confidence / 2.0))
    k = np.asarray(k, dtype=np.float64)
    phat = k / n
    denom = 1.0 + z * z / n
    center = phat + z * z / (2.0 * n)
    half = z * np.sqrt(phat * (1.0 - phat) / n + z * z / (4.0 * n * n))
    lo = np.clip((center - half) / denom, 0.0, 1.0)
    hi = np.clip((center + half) / denom, 0.0, 1.0)
    return lo, hi


def benjamini_hochberg(p_values: np.ndarray, alpha: float) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    m = p.shape[0]
    order = np.argsort(p)
    ranked = p[order]
    thresholds = (np.arange(1, m + 1) / m) * alpha
    below = ranked <= thresholds
    reject = np.zeros(m, dtype=bool)
    if np.any(below):
        cutoff = int(np.max(np.flatnonzero(below)))
        reject[order[: cutoff + 1]] = True
    return reject


# ---------------------------------------------------------------------------
# 1. Per-cell coverage
# ---------------------------------------------------------------------------


def compute_coverage(fd: FamilyData) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    n = fd.n_replicates
    grid_size = fd.x.shape[0]
    for level, (lo_idx, hi_idx) in BAND_INDEX.items():
        nominal = level / 100.0
        lower = fd.quantiles[:, :, lo_idx, :]
        upper = fd.quantiles[:, :, hi_idx, :]
        truth_b = fd.truth[:, None, :]
        covered = (truth_b >= lower) & (truth_b <= upper)
        covered_count = covered.sum(axis=0)  # (R, 64)
        coverage_frac = covered_count / n
        wilson_lo, wilson_hi = wilson_interval(covered_count, n)
        flat_counts = covered_count.ravel()
        flat_p = np.empty(flat_counts.shape[0], dtype=np.float64)
        for i, k in enumerate(flat_counts):
            flat_p[i] = stats.binomtest(
                int(k), n, p=nominal, alternative="two-sided"
            ).pvalue
        p_values = flat_p.reshape(covered_count.shape)
        reject = benjamini_hochberg(flat_p, BH_ALPHA).reshape(covered_count.shape)
        for ridx, round_n in enumerate(fd.rounds):
            for xi in range(grid_size):
                rows.append(
                    {
                        "family": fd.family,
                        "run_label": fd.run_label,
                        "run_dir": str(fd.run_dir),
                        "particle_count": fd.particle_count,
                        "level_pct": level,
                        "round_n": int(round_n),
                        "x_index": xi,
                        "x_value": float(fd.x[xi]),
                        "n_replicates": n,
                        "covered_count": int(covered_count[ridx, xi]),
                        "coverage_frac": float(coverage_frac[ridx, xi]),
                        "wilson_lo": float(wilson_lo[ridx, xi]),
                        "wilson_hi": float(wilson_hi[ridx, xi]),
                        "p_value": float(p_values[ridx, xi]),
                        "bh_reject": bool(reject[ridx, xi]),
                        "effect_pp": float(
                            coverage_frac[ridx, xi] * 100.0 - level
                        ),
                    }
                )
    return rows


COVERAGE_FIELDS: list[str] = [
    "family", "run_label", "run_dir", "particle_count", "level_pct",
    "round_n", "x_index", "x_value", "n_replicates", "covered_count",
    "coverage_frac", "wilson_lo", "wilson_hi", "p_value", "bh_reject",
    "effect_pp",
]


# ---------------------------------------------------------------------------
# 2. PIT
# ---------------------------------------------------------------------------


def compute_pit(fd: FamilyData) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    n = fd.n_replicates
    grid_size = fd.x.shape[0]
    for checkpoint in PIT_ROUNDS:
        matches = np.nonzero(fd.rounds == checkpoint)[0]
        if matches.size == 0:
            print(
                f"WARNING: family={fd.family} run={fd.run_label} missing "
                f"round n={checkpoint} for PIT KS test",
                flush=True,
            )
            continue
        ridx = int(matches[0])
        for xi in range(grid_size):
            samples = fd.pit[:, ridx, xi]
            result = stats.kstest(samples, "uniform")
            rows.append(
                {
                    "family": fd.family,
                    "run_label": fd.run_label,
                    "run_dir": str(fd.run_dir),
                    "particle_count": fd.particle_count,
                    "round_n": checkpoint,
                    "x_index": xi,
                    "x_value": float(fd.x[xi]),
                    "n_replicates": n,
                    "ks_statistic": float(result.statistic),
                    "ks_pvalue": float(result.pvalue),
                }
            )
    return rows


PIT_FIELDS: list[str] = [
    "family", "run_label", "run_dir", "particle_count", "round_n",
    "x_index", "x_value", "n_replicates", "ks_statistic", "ks_pvalue",
]


def _ks_statistic_uniform(sorted_samples: np.ndarray) -> np.ndarray:
    """Vectorized one-sample KS D-statistic against Uniform(0,1).

    ``sorted_samples`` must already be sorted ascending along the last axis.
    Reduces over the last axis, matching
    ``scipy.stats.kstest(x, "uniform").statistic`` computed row-by-row (the
    classic D+ = max_i(i/n - x_(i)), D- = max_i(x_(i) - (i-1)/n), D =
    max(D+, D-) formula, with CDF(x) = x for Uniform(0,1)).
    """
    n = sorted_samples.shape[-1]
    ranks = np.arange(1, n + 1, dtype=np.float64)
    upper = ranks / n - sorted_samples
    lower = sorted_samples - (ranks - 1.0) / n
    return np.maximum(upper.max(axis=-1), lower.max(axis=-1))


def compute_pit_pooled_bootstrap(
    fd: FamilyData, rng: np.random.Generator
) -> list[dict[str, Any]]:
    """Replicate-level cluster bootstrap for the pooled-across-x PIT ECDF.

    Per U13_U14_PLAN.md Sec. "Endpoints and statistics": pooling PIT values
    across grid points x is shown in the histogram, but the 64 PIT values
    within one replicate share the same teacher/noise/inference draw and are
    therefore strongly correlated (the U12 75%-coverage lesson) -- a plain
    one-sample KS test on the pooled (replicate, x) array would treat all
    ``n_replicates * 64`` values as independent and understate the true
    sampling variability. This resamples whole replicates (clusters) with
    replacement -- never splitting a replicate's 64 x-values apart -- and
    recomputes the pooled KS statistic against Uniform(0,1) on each
    bootstrap draw, giving a cluster-robust confidence interval for the
    pooled deviation instead of the unadjusted per-x KS test in
    ``compute_pit``.
    """
    rows: list[dict[str, Any]] = []
    n = fd.n_replicates
    grid_size = fd.x.shape[0]
    for checkpoint in PIT_ROUNDS:
        matches = np.nonzero(fd.rounds == checkpoint)[0]
        if matches.size == 0:
            continue
        ridx = int(matches[0])
        per_replicate_pit = fd.pit[:, ridx, :]  # (M, 64); rows are clusters
        observed_stat = float(
            _ks_statistic_uniform(np.sort(per_replicate_pit.ravel()))
        )
        cluster_idx = rng.integers(0, n, size=(BOOTSTRAP_DRAWS, n))
        resampled = per_replicate_pit[cluster_idx]  # (B, M, 64) whole clusters
        pooled_sorted = np.sort(resampled.reshape(BOOTSTRAP_DRAWS, -1), axis=-1)
        boot_stats = _ks_statistic_uniform(pooled_sorted)
        boot_lo, boot_hi = np.percentile(boot_stats, [2.5, 97.5])
        rows.append(
            {
                "family": fd.family,
                "run_label": fd.run_label,
                "run_dir": str(fd.run_dir),
                "particle_count": fd.particle_count,
                "round_n": checkpoint,
                "n_replicates": n,
                "n_grid_points": grid_size,
                "pooled_ks_statistic": observed_stat,
                "bootstrap_lo": float(boot_lo),
                "bootstrap_hi": float(boot_hi),
                "bootstrap_mean": float(np.mean(boot_stats)),
                "bootstrap_draws": BOOTSTRAP_DRAWS,
            }
        )
    return rows


PIT_POOLED_BOOTSTRAP_FIELDS: list[str] = [
    "family", "run_label", "run_dir", "particle_count", "round_n",
    "n_replicates", "n_grid_points", "pooled_ks_statistic", "bootstrap_lo",
    "bootstrap_hi", "bootstrap_mean", "bootstrap_draws",
]


# ---------------------------------------------------------------------------
# 3. Calibration curve
# ---------------------------------------------------------------------------


def compute_calibration(
    fd: FamilyData, rng: np.random.Generator
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    n = fd.n_replicates
    for level in CALIBRATION_LEVELS:
        lo_idx, hi_idx = BAND_INDEX[level]
        lower = fd.quantiles[:, :, lo_idx, :]
        upper = fd.quantiles[:, :, hi_idx, :]
        truth_b = fd.truth[:, None, :]
        covered = (truth_b >= lower) & (truth_b <= upper)  # (M, R, 64)
        per_replicate = covered.mean(axis=(1, 2))  # (M,)
        empirical = float(per_replicate.mean())
        idx_matrix = rng.integers(0, n, size=(BOOTSTRAP_DRAWS, n))
        boot_means = per_replicate[idx_matrix].mean(axis=1)
        boot_lo, boot_hi = np.percentile(boot_means, [2.5, 97.5])
        rows.append(
            {
                "family": fd.family,
                "run_label": fd.run_label,
                "run_dir": str(fd.run_dir),
                "particle_count": fd.particle_count,
                "nominal_level": level / 100.0,
                "empirical_coverage": empirical,
                "bootstrap_lo": float(boot_lo),
                "bootstrap_hi": float(boot_hi),
                "n_replicates": n,
                "bootstrap_draws": BOOTSTRAP_DRAWS,
            }
        )
    return rows


CALIBRATION_FIELDS: list[str] = [
    "family", "run_label", "run_dir", "particle_count", "nominal_level",
    "empirical_coverage", "bootstrap_lo", "bootstrap_hi", "n_replicates",
    "bootstrap_draws",
]


# ---------------------------------------------------------------------------
# 4. Optimization / regret checkpoints
# ---------------------------------------------------------------------------


def compute_regret(fd: FamilyData) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    n = fd.n_replicates
    lo95, hi95 = BAND_INDEX[95]
    replicate_range = np.arange(n)
    for checkpoint in CHECKPOINT_ROUNDS:
        matches = np.nonzero(fd.rounds == checkpoint)[0]
        if matches.size == 0:
            print(
                f"WARNING: family={fd.family} run={fd.run_label} missing "
                f"round n={checkpoint} for regret checkpoint",
                flush=True,
            )
            continue
        ridx = int(matches[0])
        regret_vals = fd.simple_regret[:, ridx]
        recommendation = fd.recommendation_index[:, ridx]
        frac_correct = float(
            np.mean(recommendation == fd.true_maximizer_index)
        )
        lower_peak = fd.quantiles[:, ridx, lo95, :][
            replicate_range, fd.true_maximizer_index
        ]
        upper_peak = fd.quantiles[:, ridx, hi95, :][
            replicate_range, fd.true_maximizer_index
        ]
        truth_peak = fd.truth[replicate_range, fd.true_maximizer_index]
        covers_peak = (truth_peak >= lower_peak) & (truth_peak <= upper_peak)
        q25, median, q75 = np.percentile(regret_vals, [25, 50, 75])
        rows.append(
            {
                "family": fd.family,
                "run_label": fd.run_label,
                "run_dir": str(fd.run_dir),
                "particle_count": fd.particle_count,
                "checkpoint_n": checkpoint,
                "n_replicates": n,
                "mean_regret": float(np.mean(regret_vals)),
                "median_regret": float(median),
                "q25_regret": float(q25),
                "q75_regret": float(q75),
                "min_regret": float(np.min(regret_vals)),
                "max_regret": float(np.max(regret_vals)),
                "frac_recommendation_correct": frac_correct,
                "frac_band95_covers_true_peak": float(np.mean(covers_peak)),
            }
        )
    return rows


REGRET_FIELDS: list[str] = [
    "family", "run_label", "run_dir", "particle_count", "checkpoint_n",
    "n_replicates", "mean_regret", "median_regret", "q25_regret",
    "q75_regret", "min_regret", "max_regret", "frac_recommendation_correct",
    "frac_band95_covers_true_peak",
]


# ---------------------------------------------------------------------------
# 5. Diagnostics
# ---------------------------------------------------------------------------


def compute_diagnostics(fd: FamilyData) -> dict[str, Any]:
    nonfinite_fields = [
        name
        for name in FINITE_CHECK_FIELDS
        if not np.all(np.isfinite(getattr(fd, name)))
    ]
    valid_pcn = fd.pcn_acceptance[np.isfinite(fd.pcn_acceptance)]
    if valid_pcn.size:
        pcn_min = float(np.min(valid_pcn))
        pcn_max = float(np.max(valid_pcn))
        pcn_out_of_range_frac = float(
            np.mean(
                (valid_pcn < PCN_ACCEPTANCE_HEALTHY[0])
                | (valid_pcn > PCN_ACCEPTANCE_HEALTHY[1])
            )
        )
    else:
        pcn_min = pcn_max = float("nan")
        pcn_out_of_range_frac = float("nan")
    max_cdf_error = float(np.max(fd.max_cdf_error))
    diag = {
        "family": fd.family,
        "run_label": fd.run_label,
        "run_dir": str(fd.run_dir),
        "particle_count": fd.particle_count,
        "n_replicates": fd.n_replicates,
        "ess_min": float(np.min(fd.ess)),
        "ess_median": float(np.median(fd.ess)),
        "ess_max": float(np.max(fd.ess)),
        "resampling_count_min": int(np.min(fd.resampling_count)),
        "resampling_count_median": float(np.median(fd.resampling_count)),
        "resampling_count_max": int(np.max(fd.resampling_count)),
        "pcn_acceptance_min": pcn_min,
        "pcn_acceptance_max": pcn_max,
        "pcn_acceptance_out_of_healthy_range_frac": pcn_out_of_range_frac,
        "max_cdf_error": max_cdf_error,
        "max_cdf_error_flag": bool(max_cdf_error > CDF_ERROR_TOLERANCE),
        "nonfinite_fields": ",".join(nonfinite_fields),
        "any_nonfinite": bool(nonfinite_fields),
    }
    if diag["any_nonfinite"]:
        print(
            f"NON-FINITE VALUES: family={fd.family} run={fd.run_label} "
            f"fields={nonfinite_fields}",
            flush=True,
        )
    if diag["max_cdf_error_flag"]:
        print(
            f"CDF ERROR FLAG: family={fd.family} run={fd.run_label} "
            f"max_cdf_error={max_cdf_error:.3e} > {CDF_ERROR_TOLERANCE:.1e}",
            flush=True,
        )
    return diag


DIAGNOSTICS_FIELDS: list[str] = [
    "family", "run_label", "run_dir", "particle_count", "n_replicates",
    "ess_min", "ess_median", "ess_max", "resampling_count_min",
    "resampling_count_median", "resampling_count_max", "pcn_acceptance_min",
    "pcn_acceptance_max", "pcn_acceptance_out_of_healthy_range_frac",
    "max_cdf_error", "max_cdf_error_flag", "nonfinite_fields",
    "any_nonfinite",
]


# ---------------------------------------------------------------------------
# 6. Pilot gate
# ---------------------------------------------------------------------------


def compute_gate(
    run_labels: list[str],
    coverage_rows: list[dict[str, Any]],
    diagnostics_rows: list[dict[str, Any]],
    common_families: list[str],
) -> dict[str, Any]:
    assert len(run_labels) == 2
    low_label, high_label = run_labels

    def mean_coverage_95(label: str, family: str | None = None) -> float:
        sub = [
            r
            for r in coverage_rows
            if r["run_label"] == label
            and r["level_pct"] == 95
            and (family is None or r["family"] == family)
            and r["family"] in common_families
        ]
        return float(np.mean([r["coverage_frac"] for r in sub])) if sub else float("nan")

    mean_cov = {label: mean_coverage_95(label) for label in run_labels}
    per_family_cov: dict[str, dict[str, float]] = {}
    for family in common_families:
        low_val = mean_coverage_95(low_label, family)
        high_val = mean_coverage_95(high_label, family)
        per_family_cov[family] = {
            low_label: low_val,
            high_label: high_val,
            "delta_pp": 100.0 * abs(low_val - high_val),
        }
    delta_pp = 100.0 * abs(mean_cov[low_label] - mean_cov[high_label])

    nonfinite: dict[str, bool] = {}
    max_cdf_error: dict[str, float] = {}
    for label in run_labels:
        sub = [d for d in diagnostics_rows if d["run_label"] == label]
        nonfinite[label] = any(d["any_nonfinite"] for d in sub)
        max_cdf_error[label] = (
            max(d["max_cdf_error"] for d in sub) if sub else float("nan")
        )

    gate_pass = (
        delta_pp < GATE_DELTA_PP_THRESHOLD
        and not nonfinite[low_label]
        and not nonfinite[high_label]
        and max_cdf_error[low_label] <= CDF_ERROR_TOLERANCE
        and max_cdf_error[high_label] <= CDF_ERROR_TOLERANCE
    )
    return {
        "run_labels": {"low": low_label, "high": high_label},
        "common_families": common_families,
        "mean_coverage_95": {"low": mean_cov[low_label], "high": mean_cov[high_label]},
        "per_family_coverage_95": per_family_cov,
        "delta_pp": delta_pp,
        "delta_pp_threshold": GATE_DELTA_PP_THRESHOLD,
        "nonfinite": {"low": nonfinite[low_label], "high": nonfinite[high_label]},
        "max_cdf_error": {
            "low": max_cdf_error[low_label],
            "high": max_cdf_error[high_label],
        },
        "max_cdf_error_threshold": CDF_ERROR_TOLERANCE,
        "gate_pass": gate_pass,
    }


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON serializable: {type(obj)!r}")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def figure_coverage_heatmap(
    fd: FamilyData,
    coverage_rows: list[dict[str, Any]],
    output_path: Path,
    dpi: int,
) -> None:
    sub = [
        r
        for r in coverage_rows
        if r["family"] == fd.family
        and r["run_label"] == fd.run_label
        and r["level_pct"] == 95
    ]
    rounds = sorted({r["round_n"] for r in sub})
    round_index = {n: i for i, n in enumerate(rounds)}
    grid_size = fd.x.shape[0]
    grid = np.full((len(rounds), grid_size), np.nan)
    for row in sub:
        grid[round_index[row["round_n"]], row["x_index"]] = row["coverage_frac"]
    fig, ax = plt.subplots(figsize=(9.6, 4.2), dpi=dpi)
    extent = (-0.5, grid_size - 0.5, rounds[0] - 0.5, rounds[-1] + 0.5)
    im = ax.imshow(
        grid, aspect="auto", origin="lower", vmin=0.0, vmax=1.0,
        cmap="RdBu_r", extent=extent,
    )
    ax.set_xlabel("grid index x")
    ax.set_ylabel("observation count n")
    title_extra = (
        f" | P={fd.particle_count:,}" if fd.particle_count is not None else ""
    )
    ax.set_title(
        f"95% coverage -- family {fd.family} ({fd.run_label}{title_extra})"
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("coverage fraction (nominal 0.95)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def figure_pit_histogram(fd: FamilyData, output_path: Path, dpi: int) -> None:
    fig, axes = plt.subplots(
        1, len(PIT_ROUNDS), figsize=(12.6, 3.6), dpi=dpi, sharey=True
    )
    if len(PIT_ROUNDS) == 1:
        axes = [axes]
    for ax, checkpoint in zip(axes, PIT_ROUNDS):
        matches = np.nonzero(fd.rounds == checkpoint)[0]
        if matches.size == 0:
            ax.set_visible(False)
            continue
        ridx = int(matches[0])
        pooled = fd.pit[:, ridx, :].ravel()
        ax.hist(
            pooled, bins=20, range=(0.0, 1.0), density=True,
            color="tab:blue", alpha=0.75,
        )
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
        ax.set_title(f"n={checkpoint}")
        ax.set_xlabel("PIT value")
        ax.set_xlim(0.0, 1.0)
    axes[0].set_ylabel("density")
    fig.suptitle(
        f"Pooled PIT histograms -- family {fd.family} ({fd.run_label})"
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def figure_calibration_curve(
    family: str,
    calibration_rows: list[dict[str, Any]],
    output_path: Path,
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 5.2), dpi=dpi)
    ax.plot(
        [0.45, 1.0], [0.45, 1.0], linestyle="--", color="0.5",
        linewidth=1.0, label="perfect calibration",
    )
    labels = sorted(
        {r["run_label"] for r in calibration_rows if r["family"] == family}
    )
    colors = plt.get_cmap("tab10").colors
    for i, label in enumerate(labels):
        sub = sorted(
            (
                r
                for r in calibration_rows
                if r["family"] == family and r["run_label"] == label
            ),
            key=lambda r: r["nominal_level"],
        )
        nominal = [r["nominal_level"] for r in sub]
        empirical = [r["empirical_coverage"] for r in sub]
        err_lo = [
            max(0.0, r["empirical_coverage"] - r["bootstrap_lo"]) for r in sub
        ]
        err_hi = [
            max(0.0, r["bootstrap_hi"] - r["empirical_coverage"]) for r in sub
        ]
        ax.errorbar(
            nominal, empirical, yerr=[err_lo, err_hi], marker="o",
            capsize=3, label=label, color=colors[i % len(colors)],
        )
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("empirical coverage (bootstrap 95% band)")
    ax.set_title(f"Calibration curve -- family {family}")
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def figure_regret_checkpoints(
    family: str,
    fd_by_label: dict[str, FamilyData],
    output_path: Path,
    dpi: int,
) -> None:
    labels = sorted(fd_by_label.keys())
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=dpi)
    width = 0.8 / max(len(labels), 1)
    positions_base = np.arange(len(CHECKPOINT_ROUNDS), dtype=np.float64)
    colors = plt.get_cmap("tab10").colors
    for li, label in enumerate(labels):
        fd = fd_by_label[label]
        data = []
        for checkpoint in CHECKPOINT_ROUNDS:
            matches = np.nonzero(fd.rounds == checkpoint)[0]
            if matches.size == 0:
                data.append(np.array([]))
                continue
            ridx = int(matches[0])
            data.append(fd.simple_regret[:, ridx])
        offset = (li - (len(labels) - 1) / 2.0) * width
        positions = positions_base + offset
        bp = ax.boxplot(
            data, positions=positions, widths=width * 0.9,
            patch_artist=True, showfliers=False,
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(colors[li % len(colors)])
            patch.set_alpha(0.55)
        jitter_rng = np.random.default_rng(BOOTSTRAP_SEED + li)
        for pos, values in zip(positions, data):
            if values.size == 0:
                continue
            jitter = jitter_rng.uniform(
                -width * 0.3, width * 0.3, size=values.shape[0]
            )
            ax.scatter(
                pos + jitter, values, s=6, color=colors[li % len(colors)],
                alpha=0.35, zorder=3,
            )
        ax.plot([], [], color=colors[li % len(colors)], label=label, linewidth=6, alpha=0.55)
    ax.set_xticks(positions_base)
    ax.set_xticklabels([str(c) for c in CHECKPOINT_ROUNDS])
    ax.set_xlabel("observation count n")
    ax.set_ylabel("simple regret")
    ax.set_title(f"Simple regret distribution -- family {family}")
    ax.legend(loc="upper right", fontsize=8)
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


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def write_summary(
    path: Path,
    args: argparse.Namespace,
    run_labels: list[str],
    families_by_run: list[list[str]],
    common_families: list[str],
    coverage_rows: list[dict[str, Any]],
    pit_rows: list[dict[str, Any]],
    pit_pooled_bootstrap_rows: list[dict[str, Any]],
    calibration_rows: list[dict[str, Any]],
    regret_rows: list[dict[str, Any]],
    diagnostics_rows: list[dict[str, Any]],
    gate: dict[str, Any] | None,
) -> None:
    lines: list[str] = []
    lines.append("# U13 aggregate summary")
    lines.append("")
    lines.append("Run directories:")
    for run_dir, label, families in zip(args.run_dirs, run_labels, families_by_run):
        lines.append(f"- `{label}`: `{run_dir}` (families: {', '.join(families) or 'none'})")
    lines.append("")

    lines.append("## 1. Per-cell coverage (Wilson 95% CI, BH-5% per family/run/level)")
    lines.append("")
    lines.append(
        "| family | run | level | mean coverage | max |effect pp| | BH-rejected / total cells |"
    )
    lines.append("|---|---|---:|---:|---:|---:|")
    for label in run_labels:
        for family in sorted({r["family"] for r in coverage_rows if r["run_label"] == label}):
            for level in BAND_LEVELS:
                sub = [
                    r
                    for r in coverage_rows
                    if r["family"] == family and r["run_label"] == label and r["level_pct"] == level
                ]
                if not sub:
                    continue
                mean_cov = _mean([r["coverage_frac"] for r in sub])
                max_effect = max(abs(r["effect_pp"]) for r in sub)
                n_reject = sum(1 for r in sub if r["bh_reject"])
                lines.append(
                    f"| {family} | {label} | {level}% | {mean_cov:.4f} | "
                    f"{max_effect:.2f} | {n_reject} / {len(sub)} |"
                )
    lines.append("")

    lines.append("## 2. PIT one-sample KS tests against Uniform(0,1)")
    lines.append("")
    lines.append("| family | run | n | min p-value (uncorrected, over x) | # x with p<0.05 / 64 |")
    lines.append("|---|---|---:|---:|---:|")
    for label in run_labels:
        for family in sorted({r["family"] for r in pit_rows if r["run_label"] == label}):
            for checkpoint in PIT_ROUNDS:
                sub = [
                    r
                    for r in pit_rows
                    if r["family"] == family and r["run_label"] == label and r["round_n"] == checkpoint
                ]
                if not sub:
                    continue
                min_p = min(r["ks_pvalue"] for r in sub)
                n_sig = sum(1 for r in sub if r["ks_pvalue"] < 0.05)
                lines.append(
                    f"| {family} | {label} | {checkpoint} | {min_p:.4f} | {n_sig} / {len(sub)} |"
                )
    lines.append("")

    lines.append(
        "## 2b. Pooled-across-x PIT, replicate-level cluster bootstrap "
        "(U12 75%-coverage correlation lesson)"
    )
    lines.append("")
    lines.append(
        "| family | run | n | pooled KS D (observed) | bootstrap 95% band | "
        "n_replicates |"
    )
    lines.append("|---|---|---:|---:|---:|---:|")
    for label in run_labels:
        for family in sorted(
            {r["family"] for r in pit_pooled_bootstrap_rows if r["run_label"] == label}
        ):
            for checkpoint in PIT_ROUNDS:
                sub = [
                    r
                    for r in pit_pooled_bootstrap_rows
                    if r["family"] == family
                    and r["run_label"] == label
                    and r["round_n"] == checkpoint
                ]
                if not sub:
                    continue
                r = sub[0]
                lines.append(
                    f"| {family} | {label} | {checkpoint} | "
                    f"{r['pooled_ks_statistic']:.4f} | "
                    f"[{r['bootstrap_lo']:.4f}, {r['bootstrap_hi']:.4f}] | "
                    f"{r['n_replicates']} |"
                )
    lines.append("")

    lines.append("## 3. Calibration curve (nominal vs. empirical, replicate cluster bootstrap)")
    lines.append("")
    lines.append("| family | run | nominal | empirical | bootstrap 95% band |")
    lines.append("|---|---|---:|---:|---:|")
    for label in run_labels:
        for family in sorted({r["family"] for r in calibration_rows if r["run_label"] == label}):
            sub = sorted(
                (
                    r
                    for r in calibration_rows
                    if r["family"] == family and r["run_label"] == label
                ),
                key=lambda r: r["nominal_level"],
            )
            for r in sub:
                lines.append(
                    f"| {family} | {label} | {r['nominal_level']:.2f} | "
                    f"{r['empirical_coverage']:.4f} | "
                    f"[{r['bootstrap_lo']:.4f}, {r['bootstrap_hi']:.4f}] |"
                )
    lines.append("")

    lines.append("## 4. Optimization: simple regret and recommendation quality")
    lines.append("")
    lines.append(
        "| family | run | n | mean (Bayes) regret | median [Q1,Q3] | rec.=argmax | 95% band covers peak |"
    )
    lines.append("|---|---|---:|---:|---|---:|---:|")
    for label in run_labels:
        for family in sorted({r["family"] for r in regret_rows if r["run_label"] == label}):
            for checkpoint in CHECKPOINT_ROUNDS:
                sub = [
                    r
                    for r in regret_rows
                    if r["family"] == family and r["run_label"] == label and r["checkpoint_n"] == checkpoint
                ]
                if not sub:
                    continue
                r = sub[0]
                lines.append(
                    f"| {family} | {label} | {checkpoint} | {r['mean_regret']:.6f} | "
                    f"{r['median_regret']:.4f} [{r['q25_regret']:.4f}, {r['q75_regret']:.4f}] | "
                    f"{r['frac_recommendation_correct']:.1%} | "
                    f"{r['frac_band95_covers_true_peak']:.1%} |"
                )
    lines.append("")

    lines.append("## 5. Diagnostics")
    lines.append("")
    lines.append(
        "| family | run | ESS [min,med,max] | pCN accept [min,max] | out-of-[0.10,0.60] frac | max CDF error | flags |"
    )
    lines.append("|---|---|---|---|---:|---:|---|")
    any_flag = False
    for d in diagnostics_rows:
        flags = []
        if d["any_nonfinite"]:
            flags.append(f"NON-FINITE({d['nonfinite_fields']})")
        if d["max_cdf_error_flag"]:
            flags.append("CDF-ERROR>1e-9")
        if flags:
            any_flag = True
        lines.append(
            f"| {d['family']} | {d['run_label']} | "
            f"[{d['ess_min']:.1f}, {d['ess_median']:.1f}, {d['ess_max']:.1f}] | "
            f"[{d['pcn_acceptance_min']:.3f}, {d['pcn_acceptance_max']:.3f}] | "
            f"{d['pcn_acceptance_out_of_healthy_range_frac']:.1%} | "
            f"{d['max_cdf_error']:.3e} | {', '.join(flags) if flags else 'none'} |"
        )
    lines.append("")
    lines.append(
        "No non-finite values or CDF-inversion errors above tolerance were found."
        if not any_flag
        else "**Flags were raised above -- see the table.**"
    )
    lines.append("")

    if gate is not None:
        lines.append("## 6. Pilot gate (low vs. high particle count)")
        lines.append("")
        lines.append(
            f"- common families compared: {', '.join(gate['common_families']) or 'none'}"
        )
        lines.append(
            f"- mean 95% coverage: low={gate['mean_coverage_95']['low']:.4f}, "
            f"high={gate['mean_coverage_95']['high']:.4f}"
        )
        lines.append(
            f"- delta_pp = {gate['delta_pp']:.4f} "
            f"(threshold < {gate['delta_pp_threshold']:.2f})"
        )
        lines.append(
            f"- non-finite: low={gate['nonfinite']['low']}, high={gate['nonfinite']['high']}"
        )
        lines.append(
            f"- max CDF error: low={gate['max_cdf_error']['low']:.3e}, "
            f"high={gate['max_cdf_error']['high']:.3e} "
            f"(threshold <= {gate['max_cdf_error_threshold']:.1e})"
        )
        lines.append(f"- **gate_pass = {gate['gate_pass']}**")
        lines.append("")
        lines.append("Per-family 95% coverage delta (percentage points):")
        lines.append("")
        lines.append(f"| family | {gate['run_labels']['low']} | {gate['run_labels']['high']} | delta_pp |")
        lines.append("|---|---:|---:|---:|")
        for family, vals in gate["per_family_coverage_95"].items():
            lines.append(
                f"| {family} | {vals[gate['run_labels']['low']]:.4f} | "
                f"{vals[gate['run_labels']['high']]:.4f} | {vals['delta_pp']:.4f} |"
            )
        lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    started = time.time()
    is_pair = len(args.run_dirs) == 2
    run_labels = ["low", "high"] if is_pair else [args.run_dirs[0].name]

    families_by_run = [
        find_families(run_dir, args.families) for run_dir in args.run_dirs
    ]
    all_families = sorted(set().union(*(set(f) for f in families_by_run)))
    if is_pair:
        common_families = sorted(
            set(families_by_run[0]).intersection(families_by_run[1])
        )
    else:
        common_families = list(families_by_run[0])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = args.output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    coverage_rows: list[dict[str, Any]] = []
    pit_rows: list[dict[str, Any]] = []
    pit_pooled_bootstrap_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    regret_rows: list[dict[str, Any]] = []
    diagnostics_rows: list[dict[str, Any]] = []
    fd_registry: dict[tuple[str, str], FamilyData] = {}

    bootstrap_rng = np.random.default_rng(BOOTSTRAP_SEED)

    for run_dir, label, families in zip(args.run_dirs, run_labels, families_by_run):
        for family in families:
            print(f"loading family={family} run={label} dir={run_dir}", flush=True)
            fd = load_family(run_dir, family, label)
            fd_registry[(family, label)] = fd
            print(
                f"  replicates={fd.n_replicates} rounds={fd.rounds.tolist()} "
                f"particles={fd.particle_count}",
                flush=True,
            )
            coverage_rows.extend(compute_coverage(fd))
            pit_rows.extend(compute_pit(fd))
            pit_pooled_bootstrap_rows.extend(
                compute_pit_pooled_bootstrap(fd, bootstrap_rng)
            )
            calibration_rows.extend(compute_calibration(fd, bootstrap_rng))
            regret_rows.extend(compute_regret(fd))
            diagnostics_rows.append(compute_diagnostics(fd))

    write_csv(args.output_dir / "coverage_by_cell.csv", coverage_rows, COVERAGE_FIELDS)
    write_csv(args.output_dir / "pit_ks.csv", pit_rows, PIT_FIELDS)
    write_csv(
        args.output_dir / "pit_pooled_bootstrap.csv",
        pit_pooled_bootstrap_rows,
        PIT_POOLED_BOOTSTRAP_FIELDS,
    )
    write_csv(
        args.output_dir / "calibration_curve.csv", calibration_rows, CALIBRATION_FIELDS
    )
    write_csv(args.output_dir / "regret_checkpoints.csv", regret_rows, REGRET_FIELDS)
    write_csv(args.output_dir / "diagnostics.csv", diagnostics_rows, DIAGNOSTICS_FIELDS)
    for name in (
        "coverage_by_cell.csv", "pit_ks.csv", "pit_pooled_bootstrap.csv",
        "calibration_curve.csv", "regret_checkpoints.csv", "diagnostics.csv",
    ):
        print(f"wrote {args.output_dir / name}", flush=True)

    for (family, label), fd in fd_registry.items():
        heatmap_path = figures_dir / f"coverage_heatmap_95_{family}_{label}.png"
        figure_coverage_heatmap(fd, coverage_rows, heatmap_path, args.dpi)
        pit_path = figures_dir / f"pit_histogram_{family}_{label}.png"
        figure_pit_histogram(fd, pit_path, args.dpi)
        print(f"wrote {heatmap_path}", flush=True)
        print(f"wrote {pit_path}", flush=True)

    for family in all_families:
        if any(r["family"] == family for r in calibration_rows):
            calib_path = figures_dir / f"calibration_curve_{family}.png"
            figure_calibration_curve(family, calibration_rows, calib_path, args.dpi)
            print(f"wrote {calib_path}", flush=True)
        fd_by_label = {
            label: fd
            for (fam, label), fd in fd_registry.items()
            if fam == family
        }
        if fd_by_label:
            regret_path = figures_dir / f"regret_checkpoints_{family}.png"
            figure_regret_checkpoints(family, fd_by_label, regret_path, args.dpi)
            print(f"wrote {regret_path}", flush=True)

    gate: dict[str, Any] | None = None
    if is_pair:
        gate = compute_gate(run_labels, coverage_rows, diagnostics_rows, common_families)
        gate_path = args.output_dir / "gate_summary.json"
        gate_path.write_text(
            json.dumps(gate, indent=2, default=_json_default) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {gate_path}", flush=True)
        print(
            f"GATE: delta_pp={gate['delta_pp']:.4f} gate_pass={gate['gate_pass']}",
            flush=True,
        )

    summary_path = args.output_dir / "summary.md"
    write_summary(
        summary_path, args, run_labels, families_by_run, common_families,
        coverage_rows, pit_rows, pit_pooled_bootstrap_rows, calibration_rows,
        regret_rows, diagnostics_rows, gate,
    )
    print(f"wrote {summary_path}", flush=True)
    print(f"aggregation complete in {time.time() - started:.2f}s", flush=True)


if __name__ == "__main__":
    main()
