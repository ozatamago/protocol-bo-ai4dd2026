#!/usr/bin/env python3
"""Create the three-panel experimental summary used as Figure 2.

Panel (a) summarizes the M5--M6 composition experiment as paired regret
reductions.  Panels (b) and (c) show the M10-E joint recommendation and mean
protocol-wise regret trajectories.  A companion appendix figure reports the
instantaneous and average cumulative regret of the executed queries.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "outputs" / ".matplotlib"))

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
OUTPUT_DIR = Path(os.environ.get("PROTOCOLBO_OUT_FIGURES", REPO_ROOT / "outputs" / "figures"))
M5_PAIRED = RESULTS_DIR / "u14_comparison" / "m5_combined" / "aggregate" / "paired_tests.csv"
M6_PAIRED = RESULTS_DIR / "u14_comparison" / "m6_combined" / "aggregate" / "paired_tests.csv"
M10_RUN_DIR = RESULTS_DIR / "u15_comparison" / "m10e_combined" / "PB-W16"
DEFAULT_OUTPUT = OUTPUT_DIR / "experimental_summary.pdf"
DEFAULT_EXECUTION_OUTPUT = OUTPUT_DIR / "m10_execution_regret.pdf"

COLORS = {
    "shared_gpn": "#1F77B4",
    "indep_gpn": "#D62728",
    "indep_single": "#FF7F0E",
    "random": "#7F7F7F",
}
ARMS = (
    ("shared_gpn", "ProtocolUCB", "-"),
    ("indep_gpn", "Independent GPN-UCB", "-"),
    ("indep_single", "Independent GP-UCB", "--"),
    ("random", "Random search", ":"),
)
FAMILY_ORDER = ("TA3", "TA5", "TC", "TB")
FAMILY_LABELS = {
    "TA3": "Smooth d=3",
    "TA5": "Smooth d=5",
    "TC": "Rough d=5",
    "TB": "Single GP",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--execution-output", type=Path, default=DEFAULT_EXECUTION_OUTPUT)
    parser.add_argument(
        "--panel-b-metric",
        choices=("joint", "cumulative"),
        default="joint",
        help="metric shown in panel (b); the default reproduces Figure 2",
    )
    parser.add_argument("--bootstrap-draws", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260828)
    return parser.parse_args()


def load_composition() -> list[dict[str, float | str]]:
    selected: dict[str, dict[str, float | str]] = {}
    for path in (M5_PAIRED, M6_PAIRED):
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["arm_baseline"] != "single_fixed" or int(row["checkpoint_n"]) != 20:
                    continue
                family = row["family"]
                selected[family] = {
                    "family": family,
                    "reduction": -float(row["mean_diff"]),
                    "lower": -float(row["mean_ci_hi"]),
                    "upper": -float(row["mean_ci_lo"]),
                }
    missing = set(FAMILY_ORDER) - set(selected)
    if missing:
        raise ValueError(f"missing composition families: {sorted(missing)}")
    return [selected[family] for family in FAMILY_ORDER]


def load_arm(
    arm_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    paths = sorted(arm_dir.glob("rep_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no rep_*.npz files under {arm_dir}")
    rounds_ref: np.ndarray | None = None
    joint: list[np.ndarray] = []
    profiles: list[np.ndarray] = []
    query_regret: list[np.ndarray] = []
    average_cumulative_regret: list[np.ndarray] = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            rounds = np.asarray(data["rounds"], dtype=np.int64)
            simple_regret = np.asarray(data["simple_regret"], dtype=np.float64)
            per_protocol = np.asarray(data["per_protocol_regret"], dtype=np.float64)
            truth = np.asarray(data["truth"], dtype=np.float64)
            observed = np.asarray(data["observed_flat"], dtype=np.int64)
        if rounds_ref is None:
            rounds_ref = rounds
        elif not np.array_equal(rounds, rounds_ref):
            raise ValueError(f"{path}: inconsistent rounds")
        joint.append(simple_regret)
        profiles.append(np.mean(per_protocol, axis=1))
        executed = np.max(truth) - truth[observed]
        query_regret.append(executed[rounds - 1])
        average_cumulative_regret.append(np.cumsum(executed)[rounds - 1] / rounds)
    assert rounds_ref is not None
    return (
        rounds_ref,
        np.stack(joint, axis=0),
        np.stack(profiles, axis=0),
        np.stack(query_regret, axis=0),
        np.stack(average_cumulative_regret, axis=0),
    )


def bootstrap_curve(
    values: np.ndarray,
    draws: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = values.shape[0]
    weights = rng.multinomial(n, np.full(n, 1.0 / n), size=draws)
    means = weights @ values / n
    return (
        np.mean(values, axis=0),
        np.percentile(means, 2.5, axis=0),
        np.percentile(means, 97.5, axis=0),
    )


def load_regret_curves(
    draws: int,
    rng: np.random.Generator,
) -> tuple[
    np.ndarray,
    dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
]:
    rounds_ref: np.ndarray | None = None
    joint_curves: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    profile_curves: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    query_curves: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    cumulative_curves: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for arm, _, _ in ARMS:
        rounds, joint, profile, query, cumulative = load_arm(M10_RUN_DIR / arm)
        if rounds_ref is None:
            rounds_ref = rounds
        elif not np.array_equal(rounds, rounds_ref):
            raise ValueError(f"arm {arm}: inconsistent rounds")
        joint_curves[arm] = bootstrap_curve(joint, draws, rng)
        profile_curves[arm] = bootstrap_curve(profile, draws, rng)
        query_curves[arm] = bootstrap_curve(query, draws, rng)
        cumulative_curves[arm] = bootstrap_curve(cumulative, draws, rng)
    assert rounds_ref is not None
    return rounds_ref, joint_curves, profile_curves, query_curves, cumulative_curves


def style_axis(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.grid(True, axis=grid_axis, color="#D9D9D9", linewidth=0.45, alpha=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    composition = load_composition()
    rounds, joint_curves, profile_curves, query_curves, cumulative_curves = (
        load_regret_curves(args.bootstrap_draws, rng)
    )

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 7.2,
            "axes.labelsize": 7.2,
            "axes.titlesize": 7.8,
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 6.6,
            "legend.fontsize": 6.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(5.5, 1.95),
        gridspec_kw={"width_ratios": [1.05, 1.35, 1.0]},
    )

    ax = axes[0]
    y = np.arange(len(composition))[::-1]
    reductions = np.asarray([float(row["reduction"]) for row in composition])
    lower = np.asarray([float(row["lower"]) for row in composition])
    upper = np.asarray([float(row["upper"]) for row in composition])
    ax.errorbar(
        reductions,
        y,
        xerr=np.vstack((reductions - lower, upper - reductions)),
        fmt="o",
        color=COLORS["shared_gpn"],
        markersize=3.5,
        elinewidth=1.0,
        capsize=2.0,
    )
    ax.axvline(0.0, color="#555555", linewidth=0.75, linestyle=":")
    ax.set_yticks(y, [FAMILY_LABELS[str(row["family"])] for row in composition])
    ax.set_xlim(-0.015, 0.135)
    ax.set_xticks([0.00, 0.05, 0.10])
    ax.set_xlabel("Regret reduction")
    ax.set_title("(a) Composition")
    style_axis(ax, "x")

    ax = axes[1]
    if args.panel_b_metric == "cumulative":
        panel_b_curves = {
            arm: tuple(series * rounds for series in cumulative_curves[arm])
            for arm, _, _ in ARMS
        }
        panel_b_ylabel = "Cumulative regret $R(t)$"
        panel_b_title = "(b) Cumulative regret"
        panel_b_ylim = (5.0, 35.0)
        panel_b_yticks = [10.0, 20.0, 30.0]
    else:
        panel_b_curves = joint_curves
        panel_b_ylabel = "Joint simple regret"
        panel_b_title = "(b) Joint recommendation"
        panel_b_ylim = (0.04, 0.34)
        panel_b_yticks = [0.10, 0.20, 0.30]
    for arm, _, linestyle in ARMS:
        mean, lo, hi = panel_b_curves[arm]
        ax.fill_between(rounds, lo, hi, color=COLORS[arm], alpha=0.10, linewidth=0)
        ax.plot(rounds, mean, color=COLORS[arm], linestyle=linestyle, linewidth=1.3)
    ax.set_xlim(float(rounds[0]), float(rounds[-1]))
    ax.set_ylim(*panel_b_ylim)
    ax.set_xticks([8, 24, 40])
    ax.set_yticks(panel_b_yticks)
    ax.set_xlabel("Observations $t$")
    ax.set_ylabel(panel_b_ylabel)
    ax.set_title(panel_b_title)
    style_axis(ax)

    ax = axes[2]
    for arm, _, linestyle in ARMS:
        mean, lo, hi = profile_curves[arm]
        ax.fill_between(rounds, lo, hi, color=COLORS[arm], alpha=0.10, linewidth=0)
        ax.plot(rounds, mean, color=COLORS[arm], linestyle=linestyle, linewidth=1.3)
    ax.set_xlim(float(rounds[0]), float(rounds[-1]))
    ax.set_ylim(0.20, 0.47)
    ax.set_xticks([8, 24, 40])
    ax.set_yticks([0.20, 0.30, 0.40])
    ax.set_xlabel("Observations $t$")
    ax.set_ylabel("Mean protocol regret")
    ax.set_title("(c) Protocol-wise transfer")
    style_axis(ax)

    handles = [
        Line2D(
            [0],
            [0],
            color=COLORS[arm],
            linestyle=linestyle,
            marker="o" if arm == "shared_gpn" else ("s" if arm == "indep_gpn" else None),
            markersize=3.2,
            linewidth=1.3,
            label=label.replace("Independent ", "Indep. "),
        )
        for arm, label, linestyle in ARMS
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.015),
        ncol=4,
        frameon=False,
        handlelength=1.8,
        columnspacing=0.9,
    )
    fig.subplots_adjust(left=0.105, right=0.995, bottom=0.235, top=0.79, wspace=0.55)
    fig.savefig(args.output, bbox_inches="tight", pad_inches=0.015)
    preview_path = args.output.with_suffix(".png")
    fig.savefig(preview_path, dpi=240, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)

    csv_path = args.output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["panel", "setting", "method", "estimate", "ci_lower", "ci_upper", "n"])
        for row in composition:
            writer.writerow(
                ["a", row["family"], "fixed GP minus GPN", row["reduction"], row["lower"], row["upper"], 128]
            )
        for arm, label, _ in ARMS:
            mean, lo, hi = panel_b_curves[arm]
            for t, estimate, lower_t, upper_t in zip(rounds, mean, lo, hi):
                writer.writerow(["b", int(t), label, estimate, lower_t, upper_t, 128])
        for arm, label, _ in ARMS:
            mean, lo, hi = profile_curves[arm]
            for t, estimate, lower_t, upper_t in zip(rounds, mean, lo, hi):
                writer.writerow(["c", int(t), label, estimate, lower_t, upper_t, 128])

    args.execution_output.parent.mkdir(parents=True, exist_ok=True)
    execution_fig, execution_axes = plt.subplots(1, 2, figsize=(5.5, 2.25))
    for ax, curves_for_panel, title, ylabel, ylim in (
        (
            execution_axes[0],
            query_curves,
            "(a) Executed query",
            "Instantaneous regret $r_t$",
            (0.30, 1.00),
        ),
        (
            execution_axes[1],
            cumulative_curves,
            "(b) Executed sequence",
            "Average cumulative regret $R(t)/t$",
            (0.48, 0.86),
        ),
    ):
        for arm, _, linestyle in ARMS:
            mean, lo, hi = curves_for_panel[arm]
            ax.fill_between(rounds, lo, hi, color=COLORS[arm], alpha=0.10, linewidth=0)
            ax.plot(rounds, mean, color=COLORS[arm], linestyle=linestyle, linewidth=1.3)
        ax.set_xlim(float(rounds[0]), float(rounds[-1]))
        ax.set_ylim(*ylim)
        ax.set_xticks([8, 24, 40])
        ax.set_xlabel("Observations $t$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        style_axis(ax)
    execution_fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.02),
        ncol=4,
        frameon=False,
        handlelength=1.8,
        columnspacing=0.9,
    )
    execution_fig.subplots_adjust(left=0.105, right=0.995, bottom=0.22, top=0.78, wspace=0.34)
    execution_fig.savefig(args.execution_output, bbox_inches="tight", pad_inches=0.015)
    execution_preview = args.execution_output.with_suffix(".png")
    execution_fig.savefig(execution_preview, dpi=240, bbox_inches="tight", pad_inches=0.015)
    plt.close(execution_fig)

    execution_csv = args.execution_output.with_suffix(".csv")
    with execution_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "t", "method", "estimate", "ci_lower", "ci_upper", "n"])
        for metric, curves_for_metric in (
            ("instantaneous_regret", query_curves),
            ("average_cumulative_regret", cumulative_curves),
        ):
            for arm, label, _ in ARMS:
                mean, lo, hi = curves_for_metric[arm]
                for t, estimate, lower_t, upper_t in zip(rounds, mean, lo, hi):
                    writer.writerow([metric, int(t), label, estimate, lower_t, upper_t, 128])

    print(f"wrote {args.output}")
    print(f"wrote {preview_path}")
    print(f"wrote {csv_path}")
    print(f"wrote {args.execution_output}")
    print(f"wrote {execution_preview}")
    print(f"wrote {execution_csv}")


if __name__ == "__main__":
    main()
