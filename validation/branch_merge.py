"""A small check that ProtocolUCB works on protocols with branching (one result used by two operations) and merging
(one operation taking two results).

Library (operation types shared across protocols; conditions x in [-1, 1] and t in {-1, 0, 1}):

    diamond:  Prep(x) --> Heat(t) --+
                    \\               +--> Mix --> Measure
                     +-> Wash ------+
    chain:    Prep(x) --> Heat(t) --> Measure

1. Posterior: after 6 observations, the particle approximation (resampling and pCN moves) is compared with
   self-normalised importance sampling from the prior with 2**17 particles.
2. Optimisation: on objectives drawn from the model's prior (the setting of the paper), ProtocolUCB is compared
   with random search: mean simple regret of the recommendation over replicates, starting from one observation per
   protocol.

usage: python validation/branch_merge.py [--reps 20] [--rounds 12] [--particles 512]
"""
import argparse
import os
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np

from protocolucb import Node, OperationType, Protocol, ProtocolLibrary, ProtocolUCB, grid
from protocolucb.gpn import GPNetwork


def library() -> ProtocolLibrary:
    cand = grid(x=np.linspace(-1, 1, 5), t=[-1.0, 0.0, 1.0])
    diamond = Protocol("diamond", [
        Node("prep", "Prep", conditions=("x",)),
        Node("heat", "Heat", parents=("prep",), conditions=("t",)),
        Node("wash", "Wash", parents=("prep",)),                       # branch: prep feeds heat and wash
        Node("mix", "Mix", parents=("heat", "wash")),                  # merge: mixes the two materials
        Node("measure", "Measure", parents=("mix",)),
    ], "measure", cand)
    chain = Protocol("chain", [
        Node("prep", "Prep", conditions=("x",)),
        Node("heat", "Heat", parents=("prep",), conditions=("t",)),
        Node("measure", "Measure", parents=("heat",)),
    ], "measure", cand)
    types = [OperationType("Prep", 0.7, 1.0), OperationType("Heat", 0.7, (0.5, 1.0)), OperationType("Wash"),
             OperationType("Mix"), OperationType("Measure")]
    return ProtocolLibrary([diamond, chain], types)


def posterior_check(lib, particles, seed=0):
    rng = np.random.default_rng(seed)
    _, truth = GPNetwork(lib.compiled, noise_std=0.1).sample_prior(rng)
    pairs = [("diamond", 1), ("diamond", 9), ("diamond", 13), ("chain", 4), ("chain", 7), ("diamond", 6)]
    data = [(p, i, truth[lib.flat_index(p, i)] + 0.1 * rng.normal()) for p, i in pairs]
    opt = ProtocolUCB(lib, noise_std=0.1, n_particles=particles * 8, seed=1)
    for d in data:
        opt.observe(*d)
    ref = ProtocolUCB(lib, noise_std=0.1, n_particles=2**17, chunk_size=4096, ess_fraction=0.0, seed=2)
    ref.observe_many(data)
    (m, s), (rm, rs) = opt.posterior(), ref.posterior()
    ess = 1.0 / np.sum(ref._weights() ** 2)
    return float(np.max(np.abs(m - rm))), float(np.max(np.abs(s - rs))), float(ess), opt.n_resample


def optimisation(lib, reps, rounds, particles, intermediate=()):
    """Simple regret per replicate and round. ``intermediate``: node ids whose outputs are also measured (noise
    s.d. 0.1) in every experiment that runs them (the default measures only the final output)."""
    names = [p.name for p in lib.protocols]
    ucb, rnd = np.zeros((reps, rounds + 1)), np.zeros((reps, rounds + 1))
    for r in range(reps):
        rng = np.random.default_rng(1000 + r)
        net = GPNetwork(lib.compiled, noise_std=0.1)
        xi, truth = net.sample_prior(rng)
        noisy = truth + 0.1 * rng.normal(size=truth.size)
        hidden = np.asarray(net.hidden_vector(net.hidden_values(xi))) if lib.compiled.latent_dim else np.zeros(0)
        hidden_noisy = hidden + 0.1 * np.random.default_rng(5000 + r).normal(size=hidden.size)
        start = [(n, 7) for n in names]  # middle candidate of each protocol

        def data(n, i):
            out = [(n, i, noisy[lib.flat_index(n, i)])]
            for node in intermediate:
                if any(nd.id == node for nd in lib.protocol(n).nodes):
                    out.append((n, i, hidden_noisy[lib.hidden_point(n, i, node)], node))
            return out
        opt = ProtocolUCB(lib, noise_std=0.1, n_particles=particles, pcn_steps=24, seed=r)
        opt.observe_many([d for n, i in start for d in data(n, i)])
        seen = {lib.flat_index(n, i) for n, i in start}
        order = rng.permutation([k for k in range(lib.n_candidates) if k not in seen])
        rnd_seen = list(seen)
        for k in range(rounds + 1):
            best = opt.recommend()
            ucb[r, k] = truth.max() - truth[lib.flat_index(best.protocol, best.index)]
            j = max(rnd_seen, key=lambda q: noisy[q])  # random search recommends the best observed
            rnd[r, k] = truth.max() - truth[j]
            if k < rounds:
                s = opt.suggest()
                opt.observe_many(data(s.protocol, s.index))
                rnd_seen.append(int(order[k]))
    return ucb, rnd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--particles", type=int, default=512)
    ap.add_argument("--intermediate", nargs="*", default=[], help="node ids also measured, e.g. heat")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "api_validation", "branch_merge.npz"))
    a = ap.parse_args()
    lib = library()
    print(lib.summary())
    t0 = time.time()
    dm, ds, ess, nres = posterior_check(lib, a.particles)
    print(f"\n1. posterior after 6 observations: max |mean - reference| = {dm:.3f}, max |sd - reference| = {ds:.3f} "
          f"(reference ESS {ess:.0f}; {nres} resamplings) [{time.time() - t0:.0f} s]")
    t0 = time.time()
    ucb, rnd = optimisation(lib, a.reps, a.rounds, a.particles, a.intermediate)
    np.savez(a.out, ucb=ucb, random=rnd, observations=np.arange(a.rounds + 1) + 2, posterior_max_mean_error=dm,
             posterior_max_sd_error=ds)
    boot = lambda v: np.percentile(np.random.default_rng(0).choice(v, (10000, len(v))).mean(1), [2.5, 97.5])
    print(f"\n2. simple regret over {a.reps} objectives drawn from the prior (after 2 initial observations) "
          f"[{time.time() - t0:.0f} s]")
    print("   observations  ProtocolUCB              random search            random - ProtocolUCB (paired)")
    for k in (0, 3, 6, 9, a.rounds):
        d = rnd[:, k] - ucb[:, k]
        lo, hi = boot(d)
        print(f"   {k + 2:12d}  {ucb[:, k].mean():.3f}                    {rnd[:, k].mean():.3f}                    "
              f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
