# U15 comparison aggregate summary

Run directory: `/home/ozatamago/program/cx_bayes/ucb/noisy_ucb_experiments/results/u15_comparison/m10e_combined`

- family `PB-W16`: arms = indep_gpn, indep_single, random, shared_gpn
  - M10 shared library teacher (one draw of f_A,f_B,f_C1..f_C8,f_R composed into all sixteen protocols, 8 of which receive no initial observation) -- preregistered expectation (S1): shared_gpn beats indep_gpn in Primary-B, largest margin on the 8 protocols with zero initial observations
- family `PB-WIND16`: arms = indep_gpn, indep_single, random, shared_gpn
  - M10 no-sharing control: every one of the 16 protocols gets independent type draws -- preregistered expectation: indep_gpn wins or ties vs shared_gpn (control for the sharing claim)

## 1. Regret checkpoints (mean/median simple regret, bootstrap 95% CI, 10,000 resamples)

| family | arm | particles | n | mean regret [95% CI] | median regret [95% CI] | M |
|---|---|---:|---:|---|---|---:|
| PB-W16 | shared_gpn | 16,384 | 16 | 0.149444 [0.109543, 0.193122] | 0.054791 [0.036499, 0.071621] | 128 |
| PB-W16 | shared_gpn | 16,384 | 20 | 0.129841 [0.094197, 0.169630] | 0.045948 [0.033217, 0.066454] | 128 |
| PB-W16 | shared_gpn | 16,384 | 24 | 0.098000 [0.070845, 0.129643] | 0.038784 [0.028268, 0.053068] | 128 |
| PB-W16 | indep_gpn | 16,384 | 16 | 0.196009 [0.145779, 0.252086] | 0.060265 [0.042030, 0.098595] | 128 |
| PB-W16 | indep_gpn | 16,384 | 20 | 0.131171 [0.096641, 0.168994] | 0.050476 [0.039329, 0.073213] | 128 |
| PB-W16 | indep_gpn | 16,384 | 24 | 0.104205 [0.074134, 0.140641] | 0.045888 [0.036314, 0.059551] | 128 |
| PB-W16 | indep_single | -- | 16 | 0.188637 [0.134192, 0.251485] | 0.052891 [0.035280, 0.072431] | 128 |
| PB-W16 | indep_single | -- | 20 | 0.156967 [0.113421, 0.206505] | 0.041043 [0.026775, 0.062434] | 128 |
| PB-W16 | indep_single | -- | 24 | 0.142809 [0.101044, 0.189230] | 0.036420 [0.027466, 0.061854] | 128 |
| PB-W16 | random | -- | 16 | 0.162858 [0.124635, 0.205257] | 0.063006 [0.046353, 0.098663] | 128 |
| PB-W16 | random | -- | 20 | 0.143985 [0.109747, 0.183092] | 0.062700 [0.038725, 0.086329] | 128 |
| PB-W16 | random | -- | 24 | 0.135548 [0.102371, 0.173556] | 0.061122 [0.039820, 0.081455] | 128 |
| PB-WIND16 | shared_gpn | 16,384 | 16 | 0.351938 [0.291749, 0.414349] | 0.236818 [0.179028, 0.285855] | 128 |
| PB-WIND16 | shared_gpn | 16,384 | 20 | 0.319009 [0.262381, 0.377097] | 0.197264 [0.160884, 0.243872] | 128 |
| PB-WIND16 | shared_gpn | 16,384 | 24 | 0.282375 [0.229427, 0.339137] | 0.165141 [0.120096, 0.224308] | 128 |
| PB-WIND16 | indep_gpn | 16,384 | 16 | 0.324088 [0.266021, 0.384917] | 0.224776 [0.165357, 0.273394] | 128 |
| PB-WIND16 | indep_gpn | 16,384 | 20 | 0.254373 [0.205583, 0.305897] | 0.153567 [0.117430, 0.208313] | 128 |
| PB-WIND16 | indep_gpn | 16,384 | 24 | 0.219967 [0.178071, 0.263615] | 0.133653 [0.077519, 0.176569] | 128 |
| PB-WIND16 | indep_single | -- | 16 | 0.383479 [0.322355, 0.450303] | 0.248005 [0.208421, 0.358541] | 128 |
| PB-WIND16 | indep_single | -- | 20 | 0.340699 [0.284859, 0.396539] | 0.241900 [0.179025, 0.310217] | 128 |
| PB-WIND16 | indep_single | -- | 24 | 0.312934 [0.259280, 0.370119] | 0.216162 [0.143333, 0.249918] | 128 |
| PB-WIND16 | random | -- | 16 | 0.355568 [0.300838, 0.412511] | 0.264463 [0.208002, 0.337702] | 128 |
| PB-WIND16 | random | -- | 20 | 0.304093 [0.256979, 0.353195] | 0.225298 [0.192465, 0.293808] | 128 |
| PB-WIND16 | random | -- | 24 | 0.279456 [0.236124, 0.325501] | 0.208967 [0.160795, 0.267833] | 128 |

## 2. Primary paired tests (per family, at that family's own primary checkpoints -- n in [20, 24] across the families present) (shared_gpn vs each baseline, 10,000 paired bootstrap resamples)

| family | n | baseline | M (paired) | mean diff [95% CI] | winner(mean) | win/tie/loss | median diff [95% CI] | winner(median) |
|---|---:|---|---:|---|---|---|---|---|
| PB-W16 | 20 | indep_single | 128 | -0.027125 [-0.073793, 0.017191] | **tie** | 55/22/51 | 0.000000 [-0.001523, 0.000000] | **tie** |
| PB-W16 | 20 | indep_gpn | 128 | -0.001330 [-0.030889, 0.029596] | **tie** | 57/19/52 | 0.000000 [-0.001840, 0.000000] | **tie** |
| PB-W16 | 24 | indep_single | 128 | -0.044809 [-0.089824, -0.004051] | **challenger** | 55/21/52 | 0.000000 [-0.001065, 0.000000] | **tie** |
| PB-W16 | 24 | indep_gpn | 128 | -0.006205 [-0.031134, 0.020687] | **tie** | 48/24/56 | 0.000000 [0.000000, 0.001068] | **tie** |
| PB-W16 | 20 | indep_single | 128 | -0.045103 [-0.063730, -0.026744] | **challenger** | 90/0/38 | -0.032264 [-0.048941, -0.017701] | **challenger** |
| PB-W16 | 20 | indep_gpn | 128 | -0.032000 [-0.050978, -0.013672] | **challenger** | 80/0/48 | -0.017699 [-0.035543, -0.004329] | **challenger** |
| PB-W16 | 24 | indep_single | 128 | -0.064779 [-0.086768, -0.043326] | **challenger** | 88/0/40 | -0.042512 [-0.068921, -0.027000] | **challenger** |
| PB-W16 | 24 | indep_gpn | 128 | -0.047993 [-0.069960, -0.026778] | **challenger** | 79/0/49 | -0.030229 [-0.048869, -0.012556] | **challenger** |
| PB-WIND16 | 20 | indep_single | 128 | -0.021690 [-0.058490, 0.014672] | **tie** | 59/39/30 | 0.000000 [-0.001359, 0.000000] | **tie** |
| PB-WIND16 | 20 | indep_gpn | 128 | 0.064636 [0.016084, 0.114140] | **baseline** | 47/33/48 | 0.000000 [0.000000, 0.000000] | **tie** |
| PB-WIND16 | 24 | indep_single | 128 | -0.030558 [-0.073954, 0.011299] | **tie** | 55/35/38 | 0.000000 [-0.000535, 0.000000] | **tie** |
| PB-WIND16 | 24 | indep_gpn | 128 | 0.062408 [0.017303, 0.111136] | **baseline** | 46/28/54 | 0.000000 [0.000000, 0.002373] | **tie** |
| PB-WIND16 | 20 | indep_single | 128 | -0.007253 [-0.026020, 0.011342] | **tie** | 68/0/60 | -0.004399 [-0.027122, 0.013204] | **tie** |
| PB-WIND16 | 20 | indep_gpn | 128 | 0.003640 [-0.015576, 0.022381] | **tie** | 60/0/68 | 0.007160 [-0.014260, 0.023455] | **tie** |
| PB-WIND16 | 24 | indep_single | 128 | -0.019280 [-0.039533, 0.000458] | **tie** | 73/0/55 | -0.016354 [-0.034901, 0.001461] | **tie** |
| PB-WIND16 | 24 | indep_gpn | 128 | -0.010315 [-0.030546, 0.010374] | **tie** | 69/0/59 | -0.011401 [-0.031016, 0.012165] | **tie** |

diff = challenger - baseline; negative favours shared_gpn, positive favours the baseline; `tie` means the 95% CI includes 0; win/tie/loss counts the raw per-replicate sign of the paired difference (not CI-based).

## 3. Tail-failure rate (simple regret > 0.1)

| family | arm | n | tail-failure rate | M |
|---|---|---:|---:|---:|
| PB-W16 | shared_gpn | 20 | 0.2812 | 128 |
| PB-W16 | shared_gpn | 24 | 0.2188 | 128 |
| PB-W16 | indep_gpn | 20 | 0.3438 | 128 |
| PB-W16 | indep_gpn | 24 | 0.2578 | 128 |
| PB-W16 | indep_single | 20 | 0.3516 | 128 |
| PB-W16 | indep_single | 24 | 0.3203 | 128 |
| PB-W16 | random | 20 | 0.3984 | 128 |
| PB-W16 | random | 24 | 0.3828 | 128 |
| PB-WIND16 | shared_gpn | 20 | 0.6797 | 128 |
| PB-WIND16 | shared_gpn | 24 | 0.6328 | 128 |
| PB-WIND16 | indep_gpn | 20 | 0.6016 | 128 |
| PB-WIND16 | indep_gpn | 24 | 0.5625 | 128 |
| PB-WIND16 | indep_single | 20 | 0.7188 | 128 |
| PB-WIND16 | indep_single | 24 | 0.6719 | 128 |
| PB-WIND16 | random | 20 | 0.7422 | 128 |
| PB-WIND16 | random | 24 | 0.7266 | 128 |

## 4. Best-protocol identification rate

| family | arm | n | rate | M |
|---|---|---:|---:|---:|
| PB-W16 | shared_gpn | 20 | 0.2109 | 128 |
| PB-W16 | shared_gpn | 24 | 0.2266 | 128 |
| PB-W16 | indep_gpn | 20 | 0.1953 | 128 |
| PB-W16 | indep_gpn | 24 | 0.2422 | 128 |
| PB-W16 | indep_single | 20 | 0.1562 | 128 |
| PB-W16 | indep_single | 24 | 0.1562 | 128 |
| PB-W16 | random | 20 | 0.2656 | 128 |
| PB-W16 | random | 24 | 0.2891 | 128 |
| PB-WIND16 | shared_gpn | 20 | 0.3438 | 128 |
| PB-WIND16 | shared_gpn | 24 | 0.3750 | 128 |
| PB-WIND16 | indep_gpn | 20 | 0.4531 | 128 |
| PB-WIND16 | indep_gpn | 24 | 0.4297 | 128 |
| PB-WIND16 | indep_single | 20 | 0.3203 | 128 |
| PB-WIND16 | indep_single | 24 | 0.3672 | 128 |
| PB-WIND16 | random | 20 | 0.4219 | 128 |
| PB-WIND16 | random | 24 | 0.4609 | 128 |

## 5. Per-protocol transfer probe at n=16 (mean observation count, mean posterior RMSE vs truth)

| family | arm | protocol | mean obs. count | mean RMSE | RMSE M |
|---|---|---:|---:|---:|---:|
| PB-W16 | shared_gpn | P1 | 1.71 | 0.322461 | 128 |
| PB-W16 | shared_gpn | P2 | 0.20 | 0.400391 | 128 |
| PB-W16 | shared_gpn | P3 | 1.91 | 0.314010 | 128 |
| PB-W16 | shared_gpn | P4 | 0.28 | 0.397452 | 128 |
| PB-W16 | shared_gpn | P5 | 1.70 | 0.335940 | 128 |
| PB-W16 | shared_gpn | P6 | 0.38 | 0.450788 | 128 |
| PB-W16 | shared_gpn | P7 | 1.62 | 0.316548 | 128 |
| PB-W16 | shared_gpn | P8 | 0.25 | 0.397217 | 128 |
| PB-W16 | shared_gpn | P9 | 1.60 | 0.330960 | 128 |
| PB-W16 | shared_gpn | P10 | 0.32 | 0.428708 | 128 |
| PB-W16 | shared_gpn | P11 | 1.84 | 0.344437 | 128 |
| PB-W16 | shared_gpn | P12 | 0.30 | 0.424498 | 128 |
| PB-W16 | shared_gpn | P13 | 1.66 | 0.351544 | 128 |
| PB-W16 | shared_gpn | P14 | 0.19 | 0.414514 | 128 |
| PB-W16 | shared_gpn | P15 | 1.80 | 0.310636 | 128 |
| PB-W16 | shared_gpn | P16 | 0.27 | 0.398207 | 128 |
| PB-W16 | indep_gpn | P1 | 1.50 | 0.362392 | 128 |
| PB-W16 | indep_gpn | P2 | 0.64 | 0.446735 | 128 |
| PB-W16 | indep_gpn | P3 | 1.79 | 0.350712 | 128 |
| PB-W16 | indep_gpn | P4 | 0.62 | 0.424638 | 128 |
| PB-W16 | indep_gpn | P5 | 1.54 | 0.363134 | 128 |
| PB-W16 | indep_gpn | P6 | 0.62 | 0.460930 | 128 |
| PB-W16 | indep_gpn | P7 | 1.27 | 0.351566 | 128 |
| PB-W16 | indep_gpn | P8 | 0.50 | 0.441777 | 128 |
| PB-W16 | indep_gpn | P9 | 1.38 | 0.385425 | 128 |
| PB-W16 | indep_gpn | P10 | 0.40 | 0.505691 | 128 |
| PB-W16 | indep_gpn | P11 | 1.57 | 0.412964 | 128 |
| PB-W16 | indep_gpn | P12 | 0.40 | 0.474130 | 128 |
| PB-W16 | indep_gpn | P13 | 1.62 | 0.381915 | 128 |
| PB-W16 | indep_gpn | P14 | 0.32 | 0.495590 | 128 |
| PB-W16 | indep_gpn | P15 | 1.60 | 0.353474 | 128 |
| PB-W16 | indep_gpn | P16 | 0.22 | 0.483369 | 128 |
| PB-W16 | indep_single | P1 | 1.83 | 0.514653 | 128 |
| PB-W16 | indep_single | P2 | 0.30 | 0.519695 | 128 |
| PB-W16 | indep_single | P3 | 1.95 | 0.532196 | 128 |
| PB-W16 | indep_single | P4 | 0.23 | 0.490953 | 128 |
| PB-W16 | indep_single | P5 | 1.79 | 0.538204 | 128 |
| PB-W16 | indep_single | P6 | 0.22 | 0.558849 | 128 |
| PB-W16 | indep_single | P7 | 1.70 | 0.501040 | 128 |
| PB-W16 | indep_single | P8 | 0.20 | 0.514858 | 128 |
| PB-W16 | indep_single | P9 | 1.89 | 0.515568 | 128 |
| PB-W16 | indep_single | P10 | 0.12 | 0.564436 | 128 |
| PB-W16 | indep_single | P11 | 1.87 | 0.546809 | 128 |
| PB-W16 | indep_single | P12 | 0.12 | 0.527717 | 128 |
| PB-W16 | indep_single | P13 | 1.80 | 0.568237 | 128 |
| PB-W16 | indep_single | P14 | 0.09 | 0.551482 | 128 |
| PB-W16 | indep_single | P15 | 1.84 | 0.504801 | 128 |
| PB-W16 | indep_single | P16 | 0.05 | 0.534092 | 128 |
| PB-W16 | random | P1 | 1.42 | n/a | 0 |
| PB-W16 | random | P2 | 0.54 | n/a | 0 |
| PB-W16 | random | P3 | 1.48 | n/a | 0 |
| PB-W16 | random | P4 | 0.45 | n/a | 0 |
| PB-W16 | random | P5 | 1.46 | n/a | 0 |
| PB-W16 | random | P6 | 0.54 | n/a | 0 |
| PB-W16 | random | P7 | 1.42 | n/a | 0 |
| PB-W16 | random | P8 | 0.43 | n/a | 0 |
| PB-W16 | random | P9 | 1.53 | n/a | 0 |
| PB-W16 | random | P10 | 0.57 | n/a | 0 |
| PB-W16 | random | P11 | 1.51 | n/a | 0 |
| PB-W16 | random | P12 | 0.55 | n/a | 0 |
| PB-W16 | random | P13 | 1.59 | n/a | 0 |
| PB-W16 | random | P14 | 0.49 | n/a | 0 |
| PB-W16 | random | P15 | 1.43 | n/a | 0 |
| PB-W16 | random | P16 | 0.59 | n/a | 0 |
| PB-WIND16 | shared_gpn | P1 | 2.30 | 0.391973 | 128 |
| PB-WIND16 | shared_gpn | P2 | 0.02 | 0.614172 | 128 |
| PB-WIND16 | shared_gpn | P3 | 1.93 | 0.405625 | 128 |
| PB-WIND16 | shared_gpn | P4 | 0.02 | 0.596517 | 128 |
| PB-WIND16 | shared_gpn | P5 | 1.91 | 0.422534 | 128 |
| PB-WIND16 | shared_gpn | P6 | 0.03 | 0.619362 | 128 |
| PB-WIND16 | shared_gpn | P7 | 1.77 | 0.429133 | 128 |
| PB-WIND16 | shared_gpn | P8 | 0.05 | 0.608165 | 128 |
| PB-WIND16 | shared_gpn | P9 | 1.98 | 0.448036 | 128 |
| PB-WIND16 | shared_gpn | P10 | 0.03 | 0.585234 | 128 |
| PB-WIND16 | shared_gpn | P11 | 2.05 | 0.421634 | 128 |
| PB-WIND16 | shared_gpn | P12 | 0.04 | 0.627507 | 128 |
| PB-WIND16 | shared_gpn | P13 | 1.86 | 0.470149 | 128 |
| PB-WIND16 | shared_gpn | P14 | 0.02 | 0.607944 | 128 |
| PB-WIND16 | shared_gpn | P15 | 1.96 | 0.405563 | 128 |
| PB-WIND16 | shared_gpn | P16 | 0.02 | 0.628467 | 128 |
| PB-WIND16 | indep_gpn | P1 | 2.05 | 0.340500 | 128 |
| PB-WIND16 | indep_gpn | P2 | 0.70 | 0.508641 | 128 |
| PB-WIND16 | indep_gpn | P3 | 1.59 | 0.367607 | 128 |
| PB-WIND16 | indep_gpn | P4 | 0.53 | 0.485001 | 128 |
| PB-WIND16 | indep_gpn | P5 | 1.60 | 0.392574 | 128 |
| PB-WIND16 | indep_gpn | P6 | 0.30 | 0.523083 | 128 |
| PB-WIND16 | indep_gpn | P7 | 1.58 | 0.403563 | 128 |
| PB-WIND16 | indep_gpn | P8 | 0.20 | 0.561177 | 128 |
| PB-WIND16 | indep_gpn | P9 | 1.96 | 0.408781 | 128 |
| PB-WIND16 | indep_gpn | P10 | 0.16 | 0.552867 | 128 |
| PB-WIND16 | indep_gpn | P11 | 1.78 | 0.368638 | 128 |
| PB-WIND16 | indep_gpn | P12 | 0.12 | 0.568191 | 128 |
| PB-WIND16 | indep_gpn | P13 | 1.66 | 0.438403 | 128 |
| PB-WIND16 | indep_gpn | P14 | 0.05 | 0.537892 | 128 |
| PB-WIND16 | indep_gpn | P15 | 1.72 | 0.377756 | 128 |
| PB-WIND16 | indep_gpn | P16 | 0.02 | 0.590270 | 128 |
| PB-WIND16 | indep_single | P1 | 2.38 | 0.557065 | 128 |
| PB-WIND16 | indep_single | P2 | 0.07 | 0.592185 | 128 |
| PB-WIND16 | indep_single | P3 | 1.77 | 0.545166 | 128 |
| PB-WIND16 | indep_single | P4 | 0.00 | 0.535142 | 128 |
| PB-WIND16 | indep_single | P5 | 1.96 | 0.526438 | 128 |
| PB-WIND16 | indep_single | P6 | 0.00 | 0.581616 | 128 |
| PB-WIND16 | indep_single | P7 | 1.85 | 0.587801 | 128 |
| PB-WIND16 | indep_single | P8 | 0.00 | 0.580323 | 128 |
| PB-WIND16 | indep_single | P9 | 1.98 | 0.564704 | 128 |
| PB-WIND16 | indep_single | P10 | 0.00 | 0.587468 | 128 |
| PB-WIND16 | indep_single | P11 | 2.15 | 0.548691 | 128 |
| PB-WIND16 | indep_single | P12 | 0.00 | 0.605913 | 128 |
| PB-WIND16 | indep_single | P13 | 1.91 | 0.548970 | 128 |
| PB-WIND16 | indep_single | P14 | 0.00 | 0.549579 | 128 |
| PB-WIND16 | indep_single | P15 | 1.93 | 0.564048 | 128 |
| PB-WIND16 | indep_single | P16 | 0.00 | 0.594102 | 128 |
| PB-WIND16 | random | P1 | 1.52 | n/a | 0 |
| PB-WIND16 | random | P2 | 0.43 | n/a | 0 |
| PB-WIND16 | random | P3 | 1.52 | n/a | 0 |
| PB-WIND16 | random | P4 | 0.48 | n/a | 0 |
| PB-WIND16 | random | P5 | 1.55 | n/a | 0 |
| PB-WIND16 | random | P6 | 0.52 | n/a | 0 |
| PB-WIND16 | random | P7 | 1.58 | n/a | 0 |
| PB-WIND16 | random | P8 | 0.45 | n/a | 0 |
| PB-WIND16 | random | P9 | 1.52 | n/a | 0 |
| PB-WIND16 | random | P10 | 0.55 | n/a | 0 |
| PB-WIND16 | random | P11 | 1.45 | n/a | 0 |
| PB-WIND16 | random | P12 | 0.45 | n/a | 0 |
| PB-WIND16 | random | P13 | 1.42 | n/a | 0 |
| PB-WIND16 | random | P14 | 0.55 | n/a | 0 |
| PB-WIND16 | random | P15 | 1.55 | n/a | 0 |
| PB-WIND16 | random | P16 | 0.45 | n/a | 0 |

RMSE is `n/a` for arms with no posterior mean (`random`) or when no replicate reached the probe round with a finite snapshot.

## 6. Wall-clock at the final recorded round, per arm

| family | arm | particles | mean cumulative seconds | mean simple regret |
|---|---|---:|---:|---:|
| PB-W16 | shared_gpn | 16,384 | 1142.337 | 0.067383 |
| PB-W16 | indep_gpn | 16,384 | 169.679 | 0.076148 |
| PB-W16 | indep_single | -- | 11.313 | 0.110072 |
| PB-W16 | random | -- | 0.087 | 0.103990 |
| PB-WIND16 | shared_gpn | 16,384 | 1180.858 | 0.210832 |
| PB-WIND16 | indep_gpn | 16,384 | 160.686 | 0.158418 |
| PB-WIND16 | indep_single | -- | 11.296 | 0.219941 |
| PB-WIND16 | random | -- | 0.096 | 0.205953 |

Full regret-vs-wall-clock curves (every round) are in `wallclock_curves.csv` and the `wallclock_<family>.png` figures.

## 7. Random-search anchor (`random` arm)

- family `PB-W16`: random mean regret at n=24 = 0.135548. Ratio (arm/random): indep_gpn=0.769x, indep_single=1.054x, shared_gpn=0.723x.
- family `PB-WIND16`: random mean regret at n=24 = 0.279456. Ratio (arm/random): indep_gpn=0.787x, indep_single=1.120x, shared_gpn=1.010x.

