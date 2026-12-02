# results/: run records

The directory layout is the one the scripts in `experiments/` write and read (`results/<experiment>/<run>/...`).
Each run directory has a `run_config.json` (command-line arguments, host, creation time, family registry, seeds) and
the logs of its workers (`driver_log_worker*.txt`). The logs and configurations record absolute paths of the authors'
machine. The `*_combined/` directories pool the arms of several runs with relative symbolic links, as the aggregators
expect; their `aggregate/` subdirectories are the published aggregates (written on 2026-08-19/20 and 2026-08-24).

## Section 4.1: compositional modeling (`u14_comparison/`)

| Directory | Contents |
|---|---|
| `m5_cpu_arms/`, `m6_cpu_arms/` | `single_fixed`, `single_mle`, `random` on TA3 and TB (M5), TA5 and TC (M6); 128 replicates each |
| `m5_gpn_p4096/`, `m5_gpn_p32768/`, `m5_gpn_p262144/`, and the same for `m6` | GPN-UCB with 4,096 / 32,768 / 262,144 particles |
| `m5_combined/`, `m6_combined/` | links to all arms, and `aggregate/` (`regret_checkpoints.csv`, `paired_tests.csv`, `ladder.csv`, `wallclock_curves.csv`, `summary.md`, figures) |
| `single_fixed_hypers_{TA3,TB,TA5,TC}.json` | fixed hyperparameters of `single_fixed` (output of `u14_fit_single_gp_hypers.py`) |

`m6_gpn_p32768/_original_logs_ta5_tc/` keeps the logs of a first attempt of that run.

Each `rep_NNNN.npz` contains `truth` (objective on the 64-point grid), `rounds` (checkpoints t), `simple_regret`
(at each checkpoint), `recommendation_index`, `observed_indices` (the 20 queried grid points in order),
`seconds_by_round`, `config_json`, and for `single_mle` the refitted `mle_amplitude` and `mle_lengthscale`.

## Section 4.2: optimization and transfer across protocols (`u15_comparison/`)

| Directory | Contents |
|---|---|
| `m10e_cpu_arms/` | `indep_single`, `random` on PB-W16 (shared maps) and PB-WIND16 (independent-map control); 128 replicates each |
| `m10e_indep_gpn/` | independent GPN-UCB |
| `m10e_shared_gpn/` | ProtocolUCB |
| `m10e_determinism/` | two ProtocolUCB replicates run before the main runs to check that runs are deterministic |
| `m10e_combined/` | links to the four arms, and `aggregate/` (`regret_checkpoints.csv`, `paired_tests.csv`, `best_protocol_rate.csv`, `tail_failure.csv`, `transfer_probe.csv`, `wallclock_curves.csv`, `summary.md`, figures) |
| `m10e_run.log`, `m10e_STATUS.txt` | log of `workflows/m10e_run_all.sh` |
| `single_fixed_hypers_PB-W16.json`, `single_fixed_hypers_PB-WIND16.json` | fixed hyperparameters of `indep_single` (output of `u15_fit_single_gp_hypers.py`) |

The log mentions a calibration check (`u15_protocol_bandits/m10e_cal_n40`); it gated the main runs, is not reported in
the paper, and is not included.

Each `rep_NNNN.npz` contains `truth` and `protocol_index` (objective and protocol of each of the 1,024
protocol-condition pairs), `rounds` (checkpoints t = 8, ..., 40), `simple_regret` (joint recommendation regret),
`per_protocol_regret` (regret of the recommendation within each of the 16 protocols), `recommendation_flat`,
`observed_flat` (the 40 executed pairs in order), `mean_snapshot` and `checkpoint_rounds` (posterior mean at six
checkpoints), `mean_probe_n16`, `pcn_acceptance`, `pcn_beta`, `seconds_by_round`, and `config_json`.

## Shared input

`u10_gpn_ucb_initial_design/u10_gpn_ucb_initial_design.json` defines the 64-point grid and the initial designs used
by both experiments (`--grid-source-json`).

## Verification (`verification/`)

Logs of the re-runs of 2026-12-02 and the array-by-array comparison with the records above (root README).
