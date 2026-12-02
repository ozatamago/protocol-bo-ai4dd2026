# Bayesian Optimization of Protocols

This repository is the official code, run records and LaTeX source of the paper
**Bayesian Optimization of Protocols**
(Yusuke Ozaki, Kazunari Kaizu, Koichi Takahashi; NeurIPS 2026 Workshop on AI for Drug Discovery,
[OpenReview](https://openreview.net/forum?id=UWMCL1kx7y)).

![A library of related protocols](docs/overview.png)

ProtocolUCB optimizes over a finite library of experimental protocols. Each protocol is a typed computation graph of
reusable operations, and an execution returns a noisy scalar response only at the terminal node. ProtocolUCB assigns
one Bayesian model (a Gaussian-process operation map) to each operation type, shares it across every protocol that
uses the type, composes the maps along each graph, and applies an upper confidence bound over protocol-condition
pairs. This repository reproduces every experimental number, table and figure of the paper from the published run
records, and contains the code that produced those records.

## Contents

- [Repository structure](#repository-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Reproducing the paper's tables and figures](#reproducing-the-papers-tables-and-figures)
- [Results](#results)
- [Re-running the experiments](#re-running-the-experiments)
- [Verification of the code against the run records](#verification-of-the-code-against-the-run-records)
- [Internal names](#internal-names)
- [License](#license)
- [Citation](#citation)

## Repository structure

```
├── experiments/   code of the experiments and of the two aggregators (see experiments/README.md, PROVENANCE.md)
├── results/       run records of Sections 4.1 and 4.2 (see results/README.md)
├── analysis/      Figure 2, the executed-query figure, and every number of the paper, from the run records
├── scripts/       reproduce_paper.sh, comparison with the published files, check of re-runs
├── workflows/     the driver script of the Section 4.2 runs, as run on the authors' machine
├── paper/         LaTeX source of the camera-ready paper
└── docs/          figures of this README
```

The run records (about 55 MB) are in the repository; posterior particles and checkpoints are not.

## Requirements

| Item | Requirement |
|---|---|
| OS | Linux (tested on Ubuntu 24.04) |
| Python | 3.12 (the paper's runs and the verification used 3.12.9) |
| Reproducing tables and figures from the run records | CPU only, about 30 seconds |
| Re-running GP-UCB and random search | CPU only |
| Re-running GPN-UCB and ProtocolUCB | NVIDIA GPU with CUDA 12 (JAX 0.10.2); the paper used Tesla V100 SXM2 16 GB |
| Run time of the paper's runs (median per replicate, sum of the per-round times) | Section 4.1: GPN-UCB with 262,144 particles 47 s on two V100; Section 4.2: ProtocolUCB 20 min and independent GPN-UCB 2.7 min on one V100, independent GP-UCB 11 s |

## Installation

```bash
git clone https://github.com/ozatamago/protocol-bo-ai4dd2026.git
cd protocol-bo-ai4dd2026
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` pins the versions with which the run records were reproduced bit for bit. To re-run the GPU arms,
additionally install the CUDA build of JAX:

```bash
pip install "jax[cuda12]==0.10.2"
```

## Reproducing the paper's tables and figures

```bash
bash scripts/reproduce_paper.sh
```

This command uses the CPU only and takes about 30 seconds. From the run records only, it

1. runs the two aggregators of the paper (`experiments/u14_aggregate.py`, `experiments/u15_compare_aggregate.py`)
   and checks that their outputs agree with the published aggregates in `results/` (identical bytes for Section 4.1;
   every published row present unchanged for Section 4.2, whose aggregator also writes the checkpoint t = 40);
2. regenerates Figure 2 and the executed-query figure of the appendix (`analysis/plot_experimental_summary.py`) and
   checks that their data equal `paper/figures/*.csv`;
3. recomputes all 79 experimental numbers of the paper (`analysis/paper_numbers.py`) and prints each next to the
   value printed in the paper.

Outputs go to `outputs/aggregate/` and `outputs/figures/`.

| Paper | Source of the numbers | Script |
|---|---|---|
| Figure 2 (a) and tab:composition-paired | `outputs/aggregate/{m5,m6}/paired_tests.csv` | `experiments/u14_aggregate.py` |
| tab:composition-all-results | `outputs/aggregate/{m5,m6}/regret_checkpoints.csv` | `experiments/u14_aggregate.py` |
| Figure 2 (b), (c); tab:transfer-joint-means (shared maps); tab:transfer-t40-results (means) | `outputs/figures/experimental_summary.csv` | `analysis/plot_experimental_summary.py` |
| Text of Section 4.2 at t = 24; tab:transfer-paired-full; tab:transfer-joint-means (independent-map control) | `outputs/aggregate/m10e/{paired_tests,regret_checkpoints}.csv` | `experiments/u15_compare_aggregate.py` |
| fig:m10-execution-regret, tab:m10-execution-regret | `outputs/figures/m10_execution_regret.csv` | `analysis/plot_experimental_summary.py` |
| Paired reductions at t = 40, executed-query reductions, sharing-specific reduction | recomputed from the run records | `analysis/paper_numbers.py` |

The paper computed the last row outside the two aggregators, and the random stream of those bootstrap intervals was
not recorded. `analysis/paper_numbers.py` therefore requires their point estimates to agree exactly and recomputes
their 95% intervals with a recorded seed; each bound agrees with the paper within 0.0025. All other numbers agree
exactly to the printed digits.

Figure 1 (the DNA-assembly protocol library) is a diagram and is drawn in `paper/figures/dna_assembly_protocols.tex`.

## Results

![Figure 2](docs/fig_experimental_summary.png)

**Figure 2.** (a) Regret reduction of GPN-UCB (262,144 particles) relative to fixed-hyperparameter GP-UCB at T = 20,
on three compositional objective families and the single-GP control. (b) Joint recommendation regret s(t) and
(c) mean protocol-wise simple regret through t = 40 on the 16-protocol library with shared operation maps. Whiskers
and bands are 95% bootstrap intervals over 128 paired draws. Command: `python analysis/plot_experimental_summary.py`.

**Section 4.2, shared maps** (mean simple regret over 128 paired draws, 95% bootstrap interval; from
tab:transfer-t40-results):

| Method | Joint regret, t = 40 | Mean protocol-wise regret, t = 40 | Protocol-wise reduction vs. ProtocolUCB |
|---|---|---|---|
| ProtocolUCB | **0.0674** [0.0476, 0.0903] | **0.2313** [0.2071, 0.2566] | — |
| Independent GPN-UCB | 0.0761 [0.0507, 0.1063] | 0.2980 [0.2681, 0.3284] | 0.0667 [0.0453, 0.0891] |
| Independent GP-UCB | 0.1101 [0.0771, 0.1483] | 0.3104 [0.2811, 0.3407] | 0.0791 [0.0570, 0.1017] |
| Random search | 0.1040 [0.0769, 0.1352] | 0.2748 [0.2511, 0.2989] | 0.0434 [0.0237, 0.0643] |

Sharing lowers the mean protocol-wise regret by 22% relative to independent GPN-UCB at t = 40; the difference in joint
regret is inconclusive.

## Re-running the experiments

All commands run in `experiments/`. Each run writes `results/<experiment>/<run name>/<family>/<arm>/rep_NNNN.npz` and
a `run_config.json`; `scripts/check_rerun.py <published arm dir> <re-run arm dir>` compares a re-run with the
published records array by array.

**1. A short check on the CPU (about 10 seconds).** One replicate of independent GP-UCB and random search on the
shared-map library of Section 4.2:

```bash
cd experiments
JAX_PLATFORMS=cpu python u15_compare.py --families PB-W16 --arms indep_single random --replicates 1 \
    --workers 1 --gpus-per-worker 1 --run-name tutorial_m10e_cpu --total-observations 40 --particles 16384 \
    --pcn-mode segment-blocked --pcn-steps 48 \
    --fixed-hypers-json PB-W16=../results/u15_comparison/single_fixed_hypers_PB-W16.json
for A in indep_single random; do
  python ../scripts/check_rerun.py ../results/u15_comparison/m10e_cpu_arms/PB-W16/$A \
      ../results/u15_comparison/tutorial_m10e_cpu/PB-W16/$A
done
```

`check_rerun.py` prints `ALL_MATCH`: every result array equals the published one bit for bit. The re-run also writes
a few arrays that the published records do not contain (see [Verification](#verification-of-the-code-against-the-run-records));
they are reported as "extra arrays" and do not count as differences.

**2. The full runs.** The command lines of the paper's runs are recorded in each `run_config.json` (`cli_args`) and,
for Section 4.2, in `workflows/m10e_run_all.sh` (determinism check, CPU arms, independent GPN-UCB, ProtocolUCB,
aggregation). The paper used 8 workers with one V100 each (`--workers 8 --gpus-per-worker 1`); Section 4.1 used
`--gpus-per-worker 2` for 262,144 particles. Examples:

```bash
# Section 4.1, family TA3 (smooth, depth 3): GPN-UCB with 262,144 particles (two GPUs), and the CPU baselines
python u14_compare.py --families TA3 --arms gpn_p262144 --replicates 128 --workers 1 --gpus-per-worker 2 \
    --run-name m5_gpn_p262144 --total-observations 20
python u14_compare.py --families TA3 --arms single_fixed single_mle random --replicates 128 --workers 1 \
    --gpus-per-worker 1 --run-name m5_cpu_arms --total-observations 20 \
    --fixed-hypers-json TA3=../results/u14_comparison/single_fixed_hypers_TA3.json
# Section 4.2: ProtocolUCB on both generators (one GPU)
python u15_compare.py --families PB-W16 PB-WIND16 --arms shared_gpn --replicates 128 --workers 1 \
    --gpus-per-worker 1 --run-name m10e_shared_gpn --total-observations 40 --particles 16384 \
    --pcn-mode segment-blocked --pcn-steps 48
```

Use a new `--run-name` to keep the published records unchanged. The fixed GP-UCB hyperparameters were fitted by
`u14_fit_single_gp_hypers.py` and `u15_fit_single_gp_hypers.py`; their outputs are the `single_fixed_hypers_*.json`
files in `results/`.

## Verification of the code against the run records

The run records were produced on 2026-08-19 (Section 4.1) and 2026-08-23 (Section 4.2) on the authors' machine
(8x Tesla V100 SXM2). The code of Section 4.2 was later extended for other experiments, and no copy taken exactly on
2026-08-23 survives; `experiments/` contains the earliest surviving copies, listed with their dates and md5 in
[experiments/PROVENANCE.md](experiments/PROVENANCE.md). On 2026-12-02 we re-ran replicates with this code on the
same kind of GPU and compared every result array with the published records:

| Experiment | Arm | Families | Replicates re-run | GPU | Result |
|---|---|---|---|---|---|
| Section 4.1 | `single_fixed`, `single_mle`, `random` | TA3, TB, TA5, TC | 0, 1 | (CPU) | identical |
| Section 4.1 | `gpn_p4096`, `gpn_p32768` (one GPU) | TA3, TB, TA5, TC | 0 | H100 NVL | identical |
| Section 4.1 | `gpn_p262144` (two GPUs) | TA3, TB, TA5, TC | 0 | 2x H100 NVL | identical |
| Section 4.2 | `indep_single`, `random` | PB-W16, PB-WIND16 | 0, 1 | (CPU) | identical |
| Section 4.2 | `indep_gpn` | PB-W16, PB-WIND16 | 0 | V100 | identical |
| Section 4.2 | `shared_gpn` (ProtocolUCB) | PB-W16 (0, 1), PB-WIND16 (0) | 0, 1 | V100 | identical |
| Section 4.2 | `shared_gpn` (ProtocolUCB) | PB-WIND16 (0), PB-W16 (1) | 0, 1 | H100 NVL | identical queries, recommendations and regrets; posterior means differ by at most 2.2e-16 |

"Identical" means that every result array of the published record (objective, queried points, recommendations,
regrets, posterior-mean snapshots, pCN statistics) is equal bit for bit; only the wall-clock times differ. The GPN
arms must be re-run with the number of GPUs per worker used by the paper (`--gpus-per-worker`, recorded in
`run_config.json`): the particles are split across the GPUs, and a re-run of `gpn_p4096` on two GPUs instead of one
gave different results (`results/verification/verify_u14gpn_small_2gpus_1654.out`). On an H100 instead of the V100,
ProtocolUCB made the same decisions, but its posterior means differed in the last bit.

The later copies of the Section 4.2 code write a few additional arrays (`adaptive_*`, `ess_by_round`,
`target_*`) and configuration keys with default values (`adaptive_checkpoint_offsets: []`, `grid_indices: [32]`,
`warmup_batch_size: 1`) that do not change the computation; all arrays of the published records are reproduced
bit for bit. The logs and the comparison of each re-run are in `results/verification/`.

## Internal names

The file and directory names of the code and the run records keep the names used while the experiments were run.

| Internal name | Meaning |
|---|---|
| `u14`, `M5`, `M6` | the composition experiment of Section 4.1 (M5: families TA3 and TB; M6: TA5 and TC) |
| `u15`, `M10e` | the transfer experiment of Section 4.2 |
| `TA3`, `TA5`, `TC`, `TB` | Smooth depth 3, Smooth depth 5, Rough depth 5, Single-GP control |
| `PB-W16`, `PB-WIND16` | the 16-protocol library with shared operation maps, and the independent-map control |
| `gpn_pNNNN` | GPN-UCB (the single-protocol form of ProtocolUCB) with NNNN particles |
| `single_fixed`, `single_mle` | GP-UCB with fixed hyperparameters, and with hyperparameters refitted after every observation |
| `shared_gpn`, `indep_gpn`, `indep_single`, `random` | ProtocolUCB, independent GPN-UCB, independent GP-UCB, random search |
| `profiling` (aggregate endpoint) | mean protocol-wise simple regret |
| `rep_NNNN` | paired replicate NNNN (same objective draw, noise and initial design for every arm) |

Comments in the code refer to design notes (`U13_...md`, `U15_PROTOCOL_BANDITS_PLAN.md`) that are not part of this
repository. The driver script in `workflows/` records absolute paths of the authors' machine.

## License

MIT (see [LICENSE](LICENSE)). The run records are distributed under the same terms. The NeurIPS style file in
`paper/` is distributed by the NeurIPS Foundation under its own terms.

## Citation

```bibtex
@inproceedings{ozaki2026protocolbo,
  title     = {Bayesian Optimization of Protocols},
  author    = {Ozaki, Yusuke and Kaizu, Kazunari and Takahashi, Koichi},
  booktitle = {NeurIPS 2026 Workshop on AI for Drug Discovery: Bridging the Translation Gap},
  year      = {2026},
  url       = {https://openreview.net/forum?id=UWMCL1kx7y}
}
```
