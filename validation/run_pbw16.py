"""Run the protocolucb API on replicates of the paper's Section 4.2 experiment (PB-W16, shared maps).

Each replicate uses exactly the paper's objective draw, noise and initial design (regenerated with the paper's code
from the seeds in run_config.json, and checked against the published record), the paper's settings (16,384
particles, 48 pCN steps in segments of 8, ESS fraction 0.65, c_n = sqrt(log(n + 2))), and runs to t = 40. The
records are written in the format of results/u15_comparison/m10e_*/PB-W16/<arm>/rep_NNNN.npz (keys rounds,
simple_regret, per_protocol_regret, recommendation_flat, observed_flat, truth). validation/compare_pbw16.py compares
them with the paper's ProtocolUCB records.

usage: python validation/run_pbw16.py --reps 0 1 2 ... [--particles 16384] [--out results/api_validation/PB-W16]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "validation"), str(ROOT / "experiments")]

from pbw16 import pbw16_library, warped_grid  # noqa: E402
from protocolucb import ProtocolUCB  # noqa: E402

PAPER = ROOT / "results" / "u15_comparison" / "m10e_shared_gpn" / "PB-W16" / "shared_gpn"
FAMILY_INDEX, G, N_PROTOCOLS, TOTAL = 106, 64, 16, 40


def paper_problem(rep: int, x: np.ndarray):
    import u11_exact_gpn_ucb_initial_design as base
    import u15_protocol_backend as backend
    import u15_protocol_bandits as bandits

    teacher_seed = 41000000 + 100000 * FAMILY_INDEX + 10 * rep
    truth, noise, _, _ = bandits.draw_pbw16_teacher(base, x, backend.ProtocolLibrarySpec(), 1e-8, teacher_seed,
                                                    teacher_seed + 1, 0.1)
    record = np.load(PAPER / f"rep_{rep:04d}.npz")
    if not np.array_equal(truth, record["truth"]):
        raise RuntimeError(f"replicate {rep}: regenerated objective differs from the published record")
    initial = [int(i) for i in record["observed_flat"][:8]]  # one pair of protocols 0..7 at grid index 32
    return truth, truth + noise, initial, teacher_seed + 2


def per_protocol_regret(mean: np.ndarray, truth: np.ndarray) -> np.ndarray:
    m, f = mean.reshape(N_PROTOCOLS, G), truth.reshape(N_PROTOCOLS, G)
    return f.max(axis=1) - f[np.arange(N_PROTOCOLS), np.argmax(m, axis=1)]


def run(rep: int, particles: int, out: Path, chunk: int) -> None:
    x = warped_grid()
    lib = pbw16_library(x)
    truth, noisy, initial, inference_seed = paper_problem(rep, x)
    opt = ProtocolUCB(lib, noise_std=0.1, n_particles=particles, pcn_steps=48, pcn_segment_length=8,
                      ess_fraction=0.65, initial_beta=0.3, chunk_size=chunk, seed=inference_seed)
    names = [p.name for p in lib.protocols]
    unflat = lambda k: (names[k // G], k % G)
    opt.observe_many([(*unflat(k), noisy[k]) for k in initial])
    rounds, joint, prof, rec, seconds = [], [], [], [], []
    t0 = time.time()
    while True:
        mean, _ = opt.posterior()
        r = int(np.argmax(mean))
        rounds.append(opt.n_observations)
        rec.append(r)
        joint.append(truth.max() - truth[r])
        prof.append(per_protocol_regret(mean, truth))
        seconds.append(time.time() - t0)
        if opt.n_observations >= TOTAL:
            break
        s = opt.suggest()
        k = lib.flat_index(s.protocol, s.index)
        opt.observe(s.protocol, s.index, noisy[k])
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"rep_{rep:04d}.npz", rounds=np.array(rounds), simple_regret=np.array(joint),
             per_protocol_regret=np.array(prof), recommendation_flat=np.array(rec),
             observed_flat=np.array(opt.obs_idx), truth=truth, seconds_by_round=np.diff(np.r_[0.0, seconds]),
             n_particles=particles, n_resample=opt.n_resample)
    print(f"rep {rep}: joint regret t=24 {joint[rounds.index(24)]:.4f} t=40 {joint[-1]:.4f}; protocol-wise t=40 "
          f"{prof[-1].mean():.4f}; resamplings {opt.n_resample}; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, nargs="+", required=True)
    ap.add_argument("--particles", type=int, default=16384)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "api_validation" / "PB-W16")
    a = ap.parse_args()
    claims = a.out / "claims"
    claims.mkdir(parents=True, exist_ok=True)
    for rep in a.reps:
        try:  # several jobs may share the list of replicates; each replicate is run by the first job to claim it
            (claims / f"rep_{rep:04d}").mkdir()
        except FileExistsError:
            print(f"rep {rep}: claimed by another job, skipped")
            continue
        run(rep, a.particles, a.out, a.chunk)
