"""Recompute every experimental number of the paper and compare it with the value printed in the paper.

The numbers come from three kinds of source (column "source" of the printed report):

  aggregate   the aggregate CSV files written by experiments/u14_aggregate.py and
              experiments/u15_compare_aggregate.py into outputs/aggregate/ (scripts/reproduce_paper.sh
              runs them first); exact agreement to the printed digits is required.
  figure      the CSV files written by analysis/plot_experimental_summary.py into outputs/figures/
              (Figure 2 and the executed-query figure of the appendix); exact agreement is required.
  recomputed  paired reductions that the paper computed outside the two aggregators (t = 40, the
              executed-query reductions, and the sharing-specific difference-in-differences). The
              point estimate must agree exactly. The 95% interval is recomputed here with 10,000
              bootstrap resamples (seed 20260828); the random stream used for the paper's intervals
              was not recorded, so each bound must agree within 0.0025 (the Monte Carlo error of a
              10,000-draw percentile interval is about 0.001 for these values).

usage: python analysis/paper_numbers.py        (exit status 0 when every number agrees)
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AGG = ROOT / "outputs" / "aggregate"
FIG = ROOT / "outputs" / "figures"
M10E = ROOT / "results" / "u15_comparison" / "m10e_combined"
SEED = 20260828
DRAWS = 10_000
CI_TOL = 0.0025

COMPOSITION_FAMILY = {"TA3": "m5", "TB": "m5", "TA5": "m6", "TC": "m6"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def one(rows: list[dict[str, str]], **match: str) -> dict[str, str]:
    hits = [r for r in rows if all(r.get(k) == v for k, v in match.items())]
    if len(hits) != 1:
        raise LookupError(f"{len(hits)} rows match {match}")
    return hits[0]


# --------------------------------------------------------------------------- sources
def composition_mean(family: str, arm: str) -> tuple[float, float, float]:
    rows = read_csv(AGG / COMPOSITION_FAMILY[family] / "regret_checkpoints.csv")
    r = one(rows, family=family, arm=arm, checkpoint_n="20")
    return float(r["mean_regret"]), float(r["mean_ci_lo"]), float(r["mean_ci_hi"])


def composition_reduction(family: str, baseline: str) -> tuple[float, float, float]:
    rows = read_csv(AGG / COMPOSITION_FAMILY[family] / "paired_tests.csv")
    r = one(rows, family=family, arm_challenger="gpn_p262144", arm_baseline=baseline, checkpoint_n="20")
    return -float(r["mean_diff"]), -float(r["mean_ci_hi"]), -float(r["mean_ci_lo"])


def transfer_reduction(family: str, endpoint: str, baseline: str, t: int) -> tuple[float, float, float]:
    rows = read_csv(AGG / "m10e" / "paired_tests.csv")
    r = one(rows, family=family, endpoint=endpoint, arm_challenger="shared_gpn", arm_baseline=baseline,
            checkpoint_n=str(t))
    return -float(r["mean_diff"]), -float(r["mean_ci_hi"]), -float(r["mean_ci_lo"])


def transfer_mean(family: str, arm: str, t: int) -> tuple[float, float, float]:
    rows = read_csv(AGG / "m10e" / "regret_checkpoints.csv")
    r = one(rows, family=family, arm=arm, checkpoint_n=str(t))
    return float(r["mean_regret"]), float(r["mean_ci_lo"]), float(r["mean_ci_hi"])


def figure_value(panel: str, t: int, method: str) -> tuple[float, float, float]:
    r = one(read_csv(FIG / "experimental_summary.csv"), panel=panel, setting=str(t), method=method)
    return float(r["estimate"]), float(r["ci_lower"]), float(r["ci_upper"])


def execution_value(metric: str, t: int, method: str) -> tuple[float, float, float]:
    r = one(read_csv(FIG / "m10_execution_regret.csv"), metric=metric, t=str(t), method=method)
    return float(r["estimate"]), float(r["ci_lower"]), float(r["ci_upper"])


_cache: dict[tuple[str, str], dict[str, np.ndarray]] = {}


def per_replicate(family: str, arm: str) -> dict[str, np.ndarray]:
    """Per-replicate curves of one arm: joint and mean protocol-wise simple regret, executed-query regret."""
    key = (family, arm)
    if key not in _cache:
        joint, prof, inst, avg = [], [], [], []
        paths = sorted((M10E / family / arm).glob("rep_*.npz"))
        for path in paths:
            with np.load(path, allow_pickle=False) as d:
                rounds = np.asarray(d["rounds"], dtype=np.int64)
                truth = np.asarray(d["truth"], dtype=np.float64)
                executed = truth.max() - truth[np.asarray(d["observed_flat"], dtype=np.int64)]
                joint.append(np.asarray(d["simple_regret"], dtype=np.float64))
                prof.append(np.asarray(d["per_protocol_regret"], dtype=np.float64).mean(axis=1))
                inst.append(executed[rounds - 1])
                avg.append(np.cumsum(executed)[rounds - 1] / rounds)
        _cache[key] = {"rounds": rounds, "replicates": [p.stem for p in paths], "joint": np.array(joint),
                       "profiling": np.array(prof), "instantaneous": np.array(inst), "average_cumulative": np.array(avg)}
    return _cache[key]


def paired_values(family: str, endpoint: str, baseline: str, t: int) -> np.ndarray:
    """Per-replicate baseline minus ProtocolUCB (paired by replicate index)."""
    a, b = per_replicate(family, "shared_gpn"), per_replicate(family, baseline)
    if a["replicates"] != b["replicates"]:
        raise ValueError(f"{family}: replicate sets of shared_gpn and {baseline} differ")
    k = int(np.nonzero(a["rounds"] == t)[0][0])
    return b[endpoint][:, k] - a[endpoint][:, k]


def bootstrap(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    idx = rng.integers(0, values.shape[0], size=(DRAWS, values.shape[0]))
    return values[idx].mean(axis=1)


def recomputed_reduction(family: str, endpoint: str, baseline: str, t: int) -> tuple[float, float, float]:
    v = paired_values(family, endpoint, baseline, t)
    lo, hi = np.percentile(bootstrap(v, np.random.default_rng(SEED)), [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def recomputed_did(t: int) -> tuple[float, float, float]:
    """Sharing-specific reduction: (Indep. GPN-UCB - ProtocolUCB) under shared maps minus the same under
    independent maps, mean protocol-wise regret. The two generators use different draws, so the two
    families are resampled independently."""
    a = paired_values("PB-W16", "profiling", "indep_gpn", t)
    b = paired_values("PB-WIND16", "profiling", "indep_gpn", t)
    rng = np.random.default_rng(SEED)
    boot = bootstrap(a, rng) - bootstrap(b, rng)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(a.mean() - b.mean()), float(lo), float(hi)


# --------------------------------------------------------------------------- the numbers of the paper
FIG_METHOD = {"shared_gpn": "ProtocolUCB", "indep_gpn": "Independent GPN-UCB",
              "indep_single": "Independent GP-UCB", "random": "Random search"}
CHECKS: list[tuple[str, str, object, str]] = []  # (paper item, source kind, thunk, printed value)


def add(item: str, kind: str, thunk, printed: str) -> None:
    CHECKS.append((item, kind, thunk, printed))


# tab:composition-all-results (mean simple regret at T = 20)
COMP_ARMS = [("gpn_p4096", "GPN-UCB 4,096"), ("gpn_p32768", "GPN-UCB 32,768"), ("gpn_p262144", "GPN-UCB 262,144"),
             ("single_fixed", "Fixed GP-UCB"), ("single_mle", "Refit GP-UCB"), ("random", "Random search")]
COMP_TABLE = {
    "gpn_p4096": ["0.0188 [0.0132,0.0252]", "0.0219 [0.0164,0.0279]", "0.0580 [0.0426,0.0749]", "0.0206 [0.0119,0.0312]"],
    "gpn_p32768": ["0.0234 [0.0143,0.0362]", "0.0231 [0.0171,0.0297]", "0.0638 [0.0457,0.0842]", "0.0138 [0.0085,0.0197]"],
    "gpn_p262144": ["0.0182 [0.0129,0.0243]", "0.0230 [0.0166,0.0303]", "0.0668 [0.0468,0.0892]", "0.0136 [0.0083,0.0198]"],
    "single_fixed": ["0.0353 [0.0206,0.0558]", "0.0439 [0.0315,0.0582]", "0.1350 [0.0875,0.1932]", "0.0133 [0.0082,0.0191]"],
    "single_mle": ["0.1042 [0.0695,0.1433]", "0.0729 [0.0510,0.0990]", "0.1407 [0.1019,0.1847]", "0.0792 [0.0413,0.1262]"],
    "random": ["0.0889 [0.0659,0.1149]", "0.0561 [0.0383,0.0781]", "0.1331 [0.0983,0.1701]", "0.1893 [0.1471,0.2359]"],
}
FAMILIES = ["TA3", "TA5", "TC", "TB"]
for arm, label in COMP_ARMS:
    for fam, printed in zip(FAMILIES, COMP_TABLE[arm]):
        add(f"tab:composition-all-results {label} {fam}", "aggregate", lambda f=fam, a=arm: composition_mean(f, a), printed)

# tab:composition-paired and Figure 2(a)
COMP_PAIRED = {"single_fixed": ["0.0171 [0.0027,0.0381]", "0.0208 [0.0102,0.0337]", "0.0682 [0.0209,0.1242]", "-0.0003 [-0.0051,0.0041]"],
               "single_mle": ["0.0860 [0.0529,0.1257]", "0.0498 [0.0273,0.0761]", "0.0739 [0.0338,0.1183]", "0.0655 [0.0286,0.1117]"]}
for base, values in COMP_PAIRED.items():
    for fam, printed in zip(FAMILIES, values):
        add(f"tab:composition-paired {base} minus GPN {fam}", "aggregate", lambda f=fam, b=base: composition_reduction(f, b), printed)

# Section 4.2 text and tab:transfer-paired-full (t = 24)
for fam, gen in (("PB-W16", "shared maps"), ("PB-WIND16", "independent-map control")):
    for base, values in {"indep_gpn": {"PB-W16": ("0.0062 [-0.0207,0.0311]", "0.0480 [0.0268,0.0700]"),
                                      "PB-WIND16": ("-0.0624 [-0.1111,-0.0173]", "0.0103 [-0.0104,0.0305]")},
                         "indep_single": {"PB-W16": ("0.0448 [0.0041,0.0898]", "0.0648 [0.0433,0.0868]"),
                                          "PB-WIND16": ("0.0306 [-0.0113,0.0740]", "0.0193 [-0.0005,0.0395]")}}.items():
        joint, prof = values[fam]
        add(f"tab:transfer-paired-full {gen} {FIG_METHOD[base]} joint, t=24", "aggregate",
            lambda f=fam, b=base: transfer_reduction(f, "joint", b, 24), joint)
        add(f"tab:transfer-paired-full {gen} {FIG_METHOD[base]} protocol-wise, t=24", "aggregate",
            lambda f=fam, b=base: transfer_reduction(f, "profiling", b, 24), prof)

# tab:transfer-joint-means (t = 24)
T24 = {"shared_gpn": ("0.0980 [0.0705,0.1289]", "0.2882 [0.2616,0.3165]", "0.2824 [0.2294,0.3391]"),
       "indep_gpn": ("0.1042 [0.0732,0.1396]", "0.3362 [0.3052,0.3674]", "0.2200 [0.1781,0.2636]"),
       "indep_single": ("0.1428 [0.1015,0.1896]", "0.3530 [0.3221,0.3853]", "0.3129 [0.2593,0.3701]"),
       "random": ("0.1355 [0.1027,0.1730]", "0.3520 [0.3226,0.3826]", "0.2795 [0.2361,0.3255]")}
for arm, (j, p, c) in T24.items():
    m = FIG_METHOD[arm]
    add(f"tab:transfer-joint-means {m} joint shared, t=24", "figure", lambda m=m: figure_value("b", 24, m), j)
    add(f"tab:transfer-joint-means {m} protocol-wise shared, t=24", "figure", lambda m=m: figure_value("c", 24, m), p)
    add(f"tab:transfer-joint-means {m} joint independent control, t=24", "aggregate",
        lambda a=arm: transfer_mean("PB-WIND16", a, 24), c)

# tab:transfer-t40-results and the text of Section 4.2 (t = 40)
T40 = {"shared_gpn": ("0.0674 [0.0476,0.0903]", "0.2313 [0.2071,0.2566]", None, None),
       "indep_gpn": ("0.0761 [0.0507,0.1063]", "0.2980 [0.2681,0.3284]", "0.0088 [-0.0189,0.0390]", "0.0667 [0.0453,0.0891]"),
       "indep_single": ("0.1101 [0.0771,0.1483]", "0.3104 [0.2811,0.3407]", "0.0427 [0.0109,0.0781]", "0.0791 [0.0570,0.1017]"),
       "random": ("0.1040 [0.0769,0.1352]", "0.2748 [0.2511,0.2989]", "0.0366 [0.0123,0.0648]", "0.0434 [0.0237,0.0643]")}
for arm, (j, p, jr, pr) in T40.items():
    m = FIG_METHOD[arm]
    add(f"tab:transfer-t40-results {m} joint, t=40", "figure", lambda m=m: figure_value("b", 40, m), j)
    add(f"tab:transfer-t40-results {m} protocol-wise, t=40", "figure", lambda m=m: figure_value("c", 40, m), p)
    if jr:
        add(f"tab:transfer-t40-results {m} joint reduction, t=40", "recomputed",
            lambda a=arm: recomputed_reduction("PB-W16", "joint", a, 40), jr)
        add(f"tab:transfer-t40-results {m} protocol-wise reduction, t=40", "recomputed",
            lambda a=arm: recomputed_reduction("PB-W16", "profiling", a, 40), pr)
add("Section 4.2 / app. sharing-specific reduction, t=24", "recomputed", lambda: recomputed_did(24), "0.0377 [0.0085,0.0680]")

# tab:m10-execution-regret and its text (t = 40, three decimals)
EXEC = {"shared_gpn": ("0.543 [0.441,0.650]", "0.557 [0.514,0.602]"), "indep_gpn": ("0.460 [0.379,0.545]", "0.591 [0.542,0.642]"),
        "indep_single": ("0.556 [0.465,0.654]", "0.550 [0.495,0.606]"), "random": ("0.807 [0.698,0.919]", "0.798 [0.726,0.869]")}
for arm, (inst, avg) in EXEC.items():
    m = FIG_METHOD[arm]
    add(f"tab:m10-execution-regret {m} r_40", "figure", lambda m=m: execution_value("instantaneous_regret", 40, m), inst)
    add(f"tab:m10-execution-regret {m} R(40)/40", "figure", lambda m=m: execution_value("average_cumulative_regret", 40, m), avg)
add("Section 4.2 executed-query reduction r_40 vs Indep. GPN-UCB", "recomputed",
    lambda: recomputed_reduction("PB-W16", "instantaneous", "indep_gpn", 40), "-0.084 [-0.200,0.033]")
add("Section 4.2 executed-query reduction R(40)/40 vs Indep. GPN-UCB", "recomputed",
    lambda: recomputed_reduction("PB-W16", "average_cumulative", "indep_gpn", 40), "0.034 [0.010,0.059]")


def percent(numerator, denominator) -> tuple[float, float, float]:
    v = 100.0 * numerator() / denominator()
    return v, v, v


add("Section 4.2 relative reduction at t=24 (14.3%)", "aggregate",
    lambda: percent(lambda: transfer_reduction("PB-W16", "profiling", "indep_gpn", 24)[0],
                    lambda: figure_value("c", 24, "Independent GPN-UCB")[0]), "14.3")
add("Abstract relative reduction at T=40 (22%)", "figure",
    lambda: percent(lambda: figure_value("c", 40, "Independent GPN-UCB")[0] - figure_value("c", 40, "ProtocolUCB")[0],
                    lambda: figure_value("c", 40, "Independent GPN-UCB")[0]), "22")


# --------------------------------------------------------------------------- comparison
def parse(printed: str) -> tuple[list[float], int]:
    parts = printed.replace("[", " ").replace("]", " ").replace(",", " ").split()
    decimals = len(parts[0].split(".")[1]) if "." in parts[0] else 0
    return [float(p) for p in parts], decimals


def fmt(x: float, d: int) -> str:
    s = f"{x:.{d}f}"
    return "0" + s[2:] if s.startswith("-0") and float(s) == 0 else s


def main() -> int:
    n_ok = 0
    print(f"{'result':8} {'source':10} {'paper':26} {'recomputed':26} item")
    for item, kind, thunk, printed in CHECKS:
        expected, d = parse(printed)
        got = list(thunk())[: len(expected)]
        got_str = " ".join(fmt(g, d) for g in got)
        exp_str = " ".join(fmt(e, d) for e in expected)
        if kind == "recomputed":
            ok = fmt(got[0], d) == fmt(expected[0], d) and all(abs(g - e) <= CI_TOL for g, e in zip(got[1:], expected[1:]))
        else:
            ok = got_str == exp_str
        n_ok += ok
        print(f"{'ok' if ok else 'DIFFERS':8} {kind:10} {exp_str:26} {got_str:26} {item}")
    print(f"{n_ok}/{len(CHECKS)} numbers agree with the paper")
    return 0 if n_ok == len(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
