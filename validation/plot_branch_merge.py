"""Figure of the branching-and-merging check: (a) the two protocols, (b) simple regret of ProtocolUCB and random search.

usage: python validation/plot_branch_merge.py   (reads results/api_validation/branch_merge.npz written by
       validation/branch_merge.py; writes outputs/figures/branch_merge.{pdf,png})
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
BLUE, RED, INK, MUTED = "#0F4D92", "#B64342", "#1d1d1f", "#6b6b70"
TYPE_COLOR = {"Prep": "#42949E", "Heat": "#E9A6A1", "Wash": "#AADCA9", "Combine": "#9A4D8E", "Measure": "#FFD700"}
TYPE_TEXT = {"Combine": "white", "Prep": "white"}

plt.rcParams.update({"font.family": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"], "font.size": 13,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.8,
                     "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none"})


def node(ax, x, y, typ, cond=None):
    w, h = 1.25, 0.62
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=TYPE_COLOR[typ], ec=INK, lw=1.4, zorder=3))
    ax.text(x, y + (0.08 if cond else 0), typ, ha="center", va="center", fontsize=12, fontweight="bold",
            color=TYPE_TEXT.get(typ, INK), zorder=4)
    if cond:
        ax.text(x, y - 0.17, cond, ha="center", va="center", fontsize=10.5, style="italic",
                color=TYPE_TEXT.get(typ, INK), zorder=4)
    return (x, y, w, h)


def arrow(ax, a, b):
    (x0, y0, w0, _), (x1, y1, w1, _) = a, b
    ax.add_patch(FancyArrowPatch((x0 + w0 / 2, y0), (x1 - w1 / 2, y1), arrowstyle="-|>", mutation_scale=14,
                                 lw=1.6, color=INK, shrinkA=2, shrinkB=2, zorder=2,
                                 connectionstyle="arc3,rad=0"))


def protocols(ax):
    ax.set_xlim(-0.3, 8.6)
    ax.set_ylim(-0.75, 4.2)
    ax.axis("off")
    # diamond: Prep -> {Heat, Wash} -> Combine -> Measure
    ax.text(-0.25, 3.95, "diamond", fontsize=13, fontweight="bold", color=INK, va="top")
    p = node(ax, 0.75, 2.75, "Prep", "x")
    h = node(ax, 2.95, 3.4, "Heat", "t")
    w = node(ax, 2.95, 2.1, "Wash")
    c = node(ax, 5.15, 2.75, "Combine")
    m = node(ax, 7.35, 2.75, "Measure")
    for a, b in ((p, h), (p, w), (h, c), (w, c), (c, m)):
        arrow(ax, a, b)
    ax.text(1.85, 3.72, "branch", fontsize=10.5, color=MUTED, ha="center")
    ax.text(4.05, 3.72, "merge", fontsize=10.5, color=MUTED, ha="center")
    # chain: Prep -> Heat -> Measure
    ax.text(-0.25, 1.0, "chain", fontsize=13, fontweight="bold", color=INK, va="top")
    p2 = node(ax, 0.75, -0.05, "Prep", "x")
    h2 = node(ax, 2.95, -0.05, "Heat", "t")
    m2 = node(ax, 7.35, -0.05, "Measure")
    arrow(ax, p2, h2)
    arrow(ax, h2, m2)
    ax.text(4.3, 0.55, "Prep and Heat share one model across both protocols", fontsize=10.5, color=MUTED, ha="center")
    ax.set_title("(a) Protocols (x: 5 values, t: 3 values per protocol)", loc="left", fontsize=13)


def boot_ci(v, rng):
    means = v[rng.integers(0, v.shape[0], size=(10000, v.shape[0]))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5], axis=0)


def regret(ax, data):
    obs, ucb, rnd = data["observations"], data["ucb"], data["random"]
    rng = np.random.default_rng(0)
    for y, color, label, ls in ((ucb, BLUE, "ProtocolUCB", "-"), (rnd, RED, "Random search", "--")):
        lo, hi = boot_ci(y, rng)
        ax.fill_between(obs, lo, hi, color=color, alpha=0.15, lw=0)
        ax.plot(obs, y.mean(axis=0), color=color, lw=2.4, ls=ls, label=label)
        ax.text(obs[-1] + 0.25, y.mean(axis=0)[-1], label, color=INK, fontsize=11, va="center")
    ax.set_xlabel("Observations")
    ax.set_ylabel("Simple regret")
    ax.set_xlim(obs[0], obs[-1] + 3.6)
    ax.set_ylim(bottom=0)
    ax.set_xticks(obs[::3])
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.legend(loc="upper right", fontsize=11)
    ax.set_title(f"(b) Simple regret ({ucb.shape[0]} objectives from the prior)", loc="left", fontsize=13)


def main():
    data = np.load(ROOT / "results" / "api_validation" / "branch_merge.npz")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
    protocols(axes[0])
    regret(axes[1], data)
    fig.tight_layout()
    out = ROOT / "outputs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"branch_merge.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.05)
    print(out / "branch_merge.png")


if __name__ == "__main__":
    main()
