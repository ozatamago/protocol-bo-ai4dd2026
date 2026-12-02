#!/usr/bin/env python3
"""Plot the M10-E mean protocol-wise regret trajectories used in the paper.

The input files are the paired M10-E trajectories for the shared-library
generator (PB-W16).  Each file stores per-protocol regret for t=8,...,40.
The figure reports the replicate mean and a pointwise 95% bootstrap confidence
interval.  The companion CSV contains the values drawn in the figure.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/cx-bayes-matplotlib")

import matplotlib.pyplot as plt
import numpy as np


PAPER_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = (
    PAPER_DIR.parent
    / "noisy_ucb_experiments"
    / "results"
    / "u15_comparison"
    / "m10e_combined"
    / "PB-W16"
)
DEFAULT_OUTPUT = PAPER_DIR / "figures" / "m10_profiling_regret.pdf"

ARMS = (
    ("shared_gpn", "ProtocolUCB", "#1F77B4", "-"),
    ("indep_gpn", "Independent GPN-UCB", "#D62728", "-"),
    ("indep_single", "Independent GP-UCB", "#FF7F0E", "--"),
    ("random", "Random search", "#7F7F7F", ":"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap-draws", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260828)
    return parser.parse_args()


def load_arm(arm_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    paths = sorted(arm_dir.glob("rep_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no rep_*.npz files under {arm_dir}")

    rounds_ref: np.ndarray | None = None
    profiles: list[np.ndarray] = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            rounds = np.asarray(data["rounds"], dtype=np.int64)
            per_protocol = np.asarray(data["per_protocol_regret"], dtype=np.float64)
        if per_protocol.ndim != 2 or per_protocol.shape[0] != rounds.size:
            raise ValueError(
                f"{path}: per_protocol_regret has shape {per_protocol.shape}; "
                f"expected ({rounds.size}, K)"
            )
        if rounds_ref is None:
            rounds_ref = rounds
        elif not np.array_equal(rounds, rounds_ref):
            raise ValueError(f"{path}: inconsistent rounds")
        profiles.append(np.mean(per_protocol, axis=1))

    assert rounds_ref is not None
    return rounds_ref, np.stack(profiles, axis=0)


def bootstrap_curve(
    values: np.ndarray,
    draws: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_replicates = values.shape[0]
    weights = rng.multinomial(
        n_replicates,
        np.full(n_replicates, 1.0 / n_replicates),
        size=draws,
    )
    bootstrap_means = weights @ values / n_replicates
    return (
        np.mean(values, axis=0),
        np.percentile(bootstrap_means, 2.5, axis=0),
        np.percentile(bootstrap_means, 97.5, axis=0),
    )


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    rounds_ref: np.ndarray | None = None
    curves: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    csv_rows: list[dict[str, object]] = []
    replicate_values: dict[str, np.ndarray] = {}

    for arm, label, _, _ in ARMS:
        rounds, values = load_arm(args.run_dir / arm)
        if rounds_ref is None:
            rounds_ref = rounds
        elif not np.array_equal(rounds, rounds_ref):
            raise ValueError(f"arm {arm}: inconsistent rounds")
        mean, lower, upper = bootstrap_curve(values, args.bootstrap_draws, rng)
        curves[arm] = (mean, lower, upper)
        replicate_values[arm] = values
        for t, m, lo, hi in zip(rounds, mean, lower, upper):
            csv_rows.append(
                {
                    "arm": arm,
                    "label": label,
                    "t": int(t),
                    "mean_profiling_regret": float(m),
                    "ci_lower": float(lo),
                    "ci_upper": float(hi),
                    "n_replicates": int(values.shape[0]),
                    "bootstrap_draws": int(args.bootstrap_draws),
                }
            )

    assert rounds_ref is not None
    if rounds_ref[0] != 8 or rounds_ref[-1] != 40:
        raise ValueError(
            f"expected M10-E rounds 8,...,40; found {rounds_ref[0]},...,{rounds_ref[-1]}"
        )

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(5.5, 3.25))
    for arm, label, color, linestyle in ARMS:
        mean, lower, upper = curves[arm]
        ax.fill_between(rounds_ref, lower, upper, color=color, alpha=0.12, linewidth=0)
        ax.plot(
            rounds_ref,
            mean,
            color=color,
            linestyle=linestyle,
            linewidth=2.0,
            label=label,
        )

    ax.set_xlim(float(rounds_ref[0]), float(rounds_ref[-1]))
    ax.set_ylim(0.2, 0.47)
    ax.set_xticks([8, 16, 24, 32, 40])
    ax.set_yticks([0.20, 0.25, 0.30, 0.35, 0.40, 0.45])
    ax.set_xlabel("Number of observations $t$")
    ax.set_ylabel("Mean protocol regret")
    ax.grid(True, color="#D9D9D9", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=False,
        ncol=2,
        columnspacing=1.2,
        handlelength=2.6,
    )
    fig.tight_layout(pad=0.4)
    fig.savefig(args.output, bbox_inches="tight")
    plt.close(fig)

    csv_path = args.output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    final_index = int(np.nonzero(rounds_ref == 40)[0][0])
    shared_final = replicate_values["shared_gpn"][:, final_index]
    for baseline in ("indep_gpn", "indep_single", "random"):
        difference = shared_final - replicate_values[baseline][:, final_index]
        weights = rng.multinomial(
            difference.size,
            np.full(difference.size, 1.0 / difference.size),
            size=args.bootstrap_draws,
        )
        bootstrap_means = weights @ difference / difference.size
        lower, upper = np.percentile(bootstrap_means, [2.5, 97.5])
        print(
            f"T=40 ProtocolUCB - {baseline}: "
            f"{np.mean(difference):.6f} [{lower:.6f}, {upper:.6f}]"
        )
    print(f"wrote {args.output}")
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
