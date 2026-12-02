# experiments/: code of the experiments

To run whole experiments with the paper's settings, use `../scripts/run_section41.sh` and
`../scripts/run_section42.sh` (root README, "Running the experiments").

The scripts import each other from this directory and write their run records to `../results/` (the directory
`results/` next to `experiments/`). Run them from this directory. Where each file came from is recorded in
[PROVENANCE.md](PROVENANCE.md).

```
experiments/
├── u14_compare.py                      Section 4.1: one run = several replicates of several arms on a composition family
├── u14_aggregate.py                    Section 4.1: aggregates (regret checkpoints, paired bootstrap tests, wall clock)
├── u14_fit_single_gp_hypers.py         Section 4.1: moment-matching fit of the fixed GP-UCB hyperparameters
├── gpn_deep_backend.py                 GPN posterior (SMC with pCN moves) for the depth-3 and depth-5 compositions
├── u13_matched_calibration.py          objective families of Section 4.1 (draw_deep_teacher) and calibration helpers
├── u13_rff_backend.py, u13_aggregate.py     helpers imported by u13_matched_calibration.py
├── u11_exact_gpn_ucb_initial_design.py      common GP and SMC primitives, grid and initial design
├── u15_compare.py                      Section 4.2: one run = several replicates of several arms on a protocol library
├── u15_protocol_bandits.py             Section 4.2: protocol libraries (PB-W16, PB-WIND16), objective draws, UCB over pairs
├── u15_protocol_backend.py             Section 4.2: shared-map GPN posterior over a protocol library (ProtocolUCB)
├── u15_compare_aggregate.py            Section 4.2: aggregates (regret checkpoints, paired tests, best-protocol rate, ...)
├── u15_fit_single_gp_hypers.py         Section 4.2: fit of the fixed GP-UCB hyperparameters
├── u15_posterior_screen.py, u15_aggregate.py   helpers imported by u15_compare.py and u15_protocol_bandits.py
```

## Arms

| Arm | Paper | Script |
|---|---|---|
| `gpn_p4096`, `gpn_p32768`, `gpn_p262144` | GPN-UCB with 4,096 / 32,768 / 262,144 particles | `u14_compare.py` (GPU) |
| `single_fixed`, `single_mle` | fixed exact GP-UCB, refit exact GP-UCB | `u14_compare.py` (CPU) |
| `shared_gpn` | ProtocolUCB | `u15_compare.py` (GPU) |
| `indep_gpn` | independent GPN-UCB | `u15_compare.py` (GPU) |
| `indep_single` | independent GP-UCB | `u15_compare.py` (CPU) |
| `random` | random search | both (CPU) |

## Seeds

Every arm of a replicate uses the same objective draw, noise sequence and initial design. In Section 4.2,
`teacher_seed = 41000000 + 100000 * family_index + 10 * replicate`, `noise_seed = teacher_seed + 1`, and
`inference_seed = teacher_seed + 2` (recorded in each `run_config.json` as `seed_protocol`). Re-runs on the same
software and the same kind of GPU reproduce the published records bit for bit (see the root README).
