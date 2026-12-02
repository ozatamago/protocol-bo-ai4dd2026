"""Compare the protocolucb API with the paper's ProtocolUCB on the same PB-W16 replicates.

For every replicate run by validation/run_pbw16.py, the paper's records of ProtocolUCB (shared_gpn) and of
independent GPN-UCB (indep_gpn) use the same objective, noise and initial design. The two implementations use
different random numbers inside the particle approximation, so their trajectories differ replicate by replicate;
the comparison is statistical: mean regrets with paired 95% bootstrap intervals (10,000 resamples, seed 20260828).

usage: python validation/compare_pbw16.py [--api results/api_validation/PB-W16]
"""
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "results" / "u15_comparison"


def load(d: Path, reps):
    out = {}
    for r in reps:
        z = np.load(d / f"rep_{r:04d}.npz")
        rounds = list(z["rounds"])
        out[r] = {t: (float(z["simple_regret"][rounds.index(t)]), float(np.mean(z["per_protocol_regret"][rounds.index(t)])))
                  for t in (16, 24, 32, 40)}
    return out


def ci(v, rng):
    idx = rng.integers(0, len(v), size=(10_000, len(v)))
    lo, hi = np.percentile(v[idx].mean(1), [2.5, 97.5])
    return f"{v.mean():.4f} [{lo:.4f}, {hi:.4f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", type=Path, default=ROOT / "results" / "api_validation" / "PB-W16")
    a = ap.parse_args()
    reps = sorted(int(p.stem.split("_")[1]) for p in a.api.glob("rep_*.npz"))
    api = load(a.api, reps)
    paper = load(PAPER / "m10e_shared_gpn" / "PB-W16" / "shared_gpn", reps)
    indep = load(PAPER / "m10e_indep_gpn" / "PB-W16" / "indep_gpn", reps)
    print(f"{len(reps)} replicates: {reps}")
    for e, name in ((0, "joint simple regret"), (1, "mean protocol-wise simple regret")):
        print(f"\n{name}")
        print(f"{'t':>3}  {'API ProtocolUCB':26} {'paper ProtocolUCB':26} {'API - paper (paired)':28} {'indep. GPN-UCB - API':26} {'indep. GPN-UCB - paper':26}")
        for t in (16, 24, 32, 40):
            x = np.array([api[r][t][e] for r in reps])
            y = np.array([paper[r][t][e] for r in reps])
            z = np.array([indep[r][t][e] for r in reps])
            rng = np.random.default_rng(20260828)
            print(f"{t:>3}  {ci(x, rng):26} {ci(y, rng):26} {ci(x - y, rng):28} {ci(z - x, rng):26} {ci(z - y, rng):26}")


if __name__ == "__main__":
    main()
