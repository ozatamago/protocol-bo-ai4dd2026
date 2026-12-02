# experiments/: provenance

The files are copies of the authors' unpublished experiment directory (`cx_bayes/ucb/noisy_ucb_experiments/`),
taken on 2026-12-02. The run records of Section 4.1 were produced on 2026-08-19 and those of Section 4.2 on
2026-08-23 (`results/*/run_config.json`, field `created_utc`).

The Section 4.1 files and the helpers have not changed since before the Section 4.1 runs, except that
`u14_compare.py` was last edited at 2026-08-19 22:20 JST, between the M5 runs (21:10-21:40 JST) and the M6 runs
(22:41 JST and later). `u15_compare.py`, `u15_protocol_bandits.py`, `u15_compare_aggregate.py` and
`u15_protocol_backend.py` were extended for later experiments; no copy taken exactly at the time of the Section 4.2
runs survives, and the files below are the earliest surviving copies (`.bak` files made before later changes).
`u15_posterior_screen.py` was last edited on 2026-08-28. Re-runs with these files reproduce the published records
bit for bit (root README, section "Verification of the code against the run records").

| File | Source file | Date of the source file (JST) | md5 |
|---|---|---|---|
| gpn_deep_backend.py | `gpn_deep_backend.py` | 2026-08-19 20:43 | c40a7513b84d4b00df7a09a3faad30b1 |
| u11_exact_gpn_ucb_initial_design.py | `u11_exact_gpn_ucb_initial_design.py` | 2026-08-19 15:36 | ef36a98e436c6af29f7e7d1e0be98ad4 |
| u13_aggregate.py | `u13_aggregate.py` | 2026-08-19 15:17 | 4304cfed40197603614fdf8e74e01763 |
| u13_matched_calibration.py | `u13_matched_calibration.py` | 2026-08-19 19:28 | 79ea89234544a328b98e96a0a9df0f05 |
| u13_rff_backend.py | `u13_rff_backend.py` | 2026-08-19 18:26 | 1c835da0f1424243140174ae0dd0cbd8 |
| u14_aggregate.py | `u14_aggregate.py` | 2026-08-19 22:35 | 05f884e185e93fb9e350afcb6fe32a4b |
| u14_compare.py | `u14_compare.py` | 2026-08-19 22:20 | e4baa8bf039d21da6b3b5eac84d04637 |
| u14_fit_single_gp_hypers.py | `u14_fit_single_gp_hypers.py` | 2026-08-19 20:22 | 0d4ccb102e75350d3f2c449765e8cf56 |
| u15_aggregate.py | `u15_aggregate.py` | 2026-08-22 10:57 | eb4e07111ceadf9b2357e12b184bb7d3 |
| u15_compare.py | `u15_compare.py.pre_m10f_2026-09-19.bak` | 2026-09-19 22:19 | 167e67f5280887138fa4268fe4a816ce |
| u15_compare_aggregate.py | `u15_compare_aggregate.py.pre_m10f_2026-09-19.bak` | 2026-09-19 22:19 | 81290532ffe5df18de5eeb103345315b |
| u15_fit_single_gp_hypers.py | `u15_fit_single_gp_hypers.py` | 2026-08-24 18:28 | e2e347ef844ec1b0f2e07ba624ecb783 |
| u15_posterior_screen.py | `u15_posterior_screen.py` | 2026-08-28 09:21 | 4abab9d4464d74d81249cb14efe02090 |
| u15_protocol_backend.py | `u15_protocol_backend_pre_k2a_2026-09-02.py.bak` | 2026-09-02 16:02 | 9386d2525bee333dfc3cdd3f26f03fa8 |
| u15_protocol_bandits.py | `u15_protocol_bandits.py.pre_m10f_2026-09-19.bak` | 2026-09-19 22:19 | e24d6bf019f1e8d257001f8f7f029dc3 |
