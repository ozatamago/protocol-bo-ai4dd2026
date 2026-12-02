"""Two objectives on the branching-and-merging library: random scalarization UCB (RS-UCB; Paria, Kandasamy and
Poczos, UAI 2019) and expected hypervolume improvement (EHVI) on ProtocolUCB, against random search.

Each protocol ends in two measurements of the same material: Measure (objective "yield") and Assay (objective
"purity"), two unknown operations (GPs) shared by both protocols:

    diamond:  Prep(x) --> Heat(t) --+                  +--> Measure   (yield)
                    \\               +--> Mix ---------+
                     +-> Wash ------+                  +--> Assay     (purity)
    chain:    Prep(x) --> Heat(t) ---------------------+--> Measure / Assay

Objectives are drawn from the model's prior. Metric: hypervolume regret HV(true Pareto front) - HV(true values of
the recommended set), where the recommended set is the posterior Pareto set (random search: the observed pairs
whose noisy values are not dominated); reference point: the worst true value of each objective over all pairs.
Every method starts from the same 2 observations (the middle candidate of each protocol).

usage: python validation/multiobjective.py [--reps 20] [--rounds 12] [--particles 512]
"""
import argparse
import os
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np

from protocolucb import Node, OperationType, Protocol, ProtocolLibrary, ProtocolUCB, grid
from protocolucb.gpn import GPNetwork
from protocolucb.optimizer import hypervolume, non_dominated

METHODS = ("rs-ucb", "ehvi", "random")


def library() -> ProtocolLibrary:
    cand = grid(x=np.linspace(-1, 1, 5), t=[-1.0, 0.0, 1.0])
    out = {"yield": "measure", "purity": "assay"}
    diamond = Protocol("diamond", [
        Node("prep", "Prep", conditions=("x",)),
        Node("heat", "Heat", parents=("prep",), conditions=("t",)),
        Node("wash", "Wash", parents=("prep",)),
        Node("mix", "Mix", parents=("heat", "wash")),
        Node("measure", "Measure", parents=("mix",)),
        Node("assay", "Assay", parents=("mix",)),
    ], out, cand)
    chain = Protocol("chain", [
        Node("prep", "Prep", conditions=("x",)),
        Node("heat", "Heat", parents=("prep",), conditions=("t",)),
        Node("measure", "Measure", parents=("heat",)),
        Node("assay", "Assay", parents=("heat",)),
    ], out, cand)
    types = [OperationType("Prep", 0.7, 1.0), OperationType("Heat", 0.7, (0.5, 1.0)), OperationType("Wash"),
             OperationType("Mix"), OperationType("Measure"), OperationType("Assay")]
    return ProtocolLibrary([diamond, chain], types)


def run(lib, reps, rounds, particles):
    names = [p.name for p in lib.protocols]
    row_of = lib.compiled.row_of
    regret = {m: np.zeros((reps, rounds + 1)) for m in METHODS}
    for r in range(reps):
        rng = np.random.default_rng(2000 + r)
        _, truth_rows = GPNetwork(lib.compiled, noise_std=0.1).sample_prior(rng)
        noisy_rows = truth_rows + 0.1 * rng.normal(size=truth_rows.size)
        truth, noisy = truth_rows[row_of], noisy_rows[row_of]  # (n_pairs, 2)
        ref = truth.min(0)
        best = hypervolume(truth, ref)
        start = [lib.flat_index(n, 7) for n in names]

        def hv_regret(pairs):
            return best - hypervolume(truth[np.asarray(pairs, dtype=int)], ref)

        for m in METHODS:
            opt = ProtocolUCB(lib, noise_std=0.1, n_particles=particles, pcn_steps=24, seed=r)
            opt.observe_many([(*lib.unflatten(k), noisy[k]) for k in start])
            seen = list(start)
            order = np.random.default_rng(3000 + r).permutation([k for k in range(lib.n_candidates) if k not in start])
            for k in range(rounds + 1):
                if m == "random":
                    obs = np.asarray(seen)
                    rec = obs[non_dominated(noisy[obs])]
                else:
                    rec = [lib.flat_index(s.protocol, s.index) for s in opt.pareto_set()]
                regret[m][r, k] = hv_regret(rec)
                if k == rounds:
                    break
                if m == "random":
                    seen.append(int(order[k]))
                else:
                    s = opt.suggest(acquisition=m)
                    q = lib.flat_index(s.protocol, s.index)
                    opt.observe(s.protocol, s.index, noisy[q])
        print(f"   replicate {r}: " + "  ".join(f"{m} {regret[m][r, -1]:.3f}" for m in METHODS), flush=True)
    return regret


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--particles", type=int, default=512)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "api_validation", "multiobjective.npz"))
    a = ap.parse_args()
    lib = library()
    print(lib.summary())
    t0 = time.time()
    reg = run(lib, a.reps, a.rounds, a.particles)
    np.savez(a.out, observations=np.arange(a.rounds + 1) + 2, **{m.replace("-", "_"): v for m, v in reg.items()})
    boot = lambda v: np.percentile(np.random.default_rng(0).choice(v, (10000, len(v))).mean(1), [2.5, 97.5])
    print(f"\nhypervolume regret over {a.reps} objectives drawn from the prior [{time.time() - t0:.0f} s]")
    print("   observations  RS-UCB   EHVI     random   random-RS-UCB          random-EHVI            RS-UCB-EHVI")
    for k in (0, 3, 6, 9, a.rounds):
        cols = [reg[m][:, k].mean() for m in METHODS]
        diffs = []
        for x, y in (("random", "rs-ucb"), ("random", "ehvi"), ("rs-ucb", "ehvi")):
            d = reg[x][:, k] - reg[y][:, k]
            lo, hi = boot(d)
            diffs.append(f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print(f"   {k + 2:12d}  " + "  ".join(f"{c:.3f}  " for c in cols) + " " + "  ".join(diffs))


if __name__ == "__main__":
    main()
