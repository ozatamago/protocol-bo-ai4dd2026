# Bayesian Optimization of Protocols

[![reproduce](https://github.com/ozatamago/protocol-bo-ai4dd2026/actions/workflows/reproduce.yml/badge.svg)](https://github.com/ozatamago/protocol-bo-ai4dd2026/actions/workflows/reproduce.yml)

This repository is the official code, run records and LaTeX source of the paper
**Bayesian Optimization of Protocols**
(Yusuke Ozaki, Kazunari Kaizu, Koichi Takahashi; NeurIPS 2026 Workshop on AI for Drug Discovery,
[OpenReview](https://openreview.net/forum?id=UWMCL1kx7y)).

![A library of related protocols](docs/overview.png)

ProtocolUCB optimizes over a finite library of experimental protocols. Each protocol is a typed computation graph of
reusable operations, and an execution returns a noisy scalar response only at the terminal node. ProtocolUCB assigns
one Bayesian model (a Gaussian-process operation map) to each operation type, shares it across every protocol that
uses the type, composes the maps along each graph, and applies an upper confidence bound over protocol-condition
pairs.

This repository contains the code that produced the paper's results, the run records it produced, scripts that
regenerate every experimental number, table and figure of the paper from those records, and **`protocolucb`, a
Python package to run ProtocolUCB on your own protocols** (written in Python, labcode YAML, ofplang v0, LabOP, Autoprotocol or protocolucb YAML, or taken from protocols.io). Re-runs with the released
code reproduce the published records bit for bit ([Verification](#verification-of-the-code-against-the-run-records)).

## Contents

- [Quick start](#quick-start)
- [One command](#one-command)
- [Using ProtocolUCB on your own protocols](#using-protocolucb-on-your-own-protocols)
- [What ProtocolUCB cannot do](#what-protocolucb-cannot-do)
- [Validation of the protocolucb API](#validation-of-the-protocolucb-api)
- [Repository structure](#repository-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Running the experiments](#running-the-experiments)
- [Reproducing the results from the run records](#reproducing-the-results-from-the-run-records)
- [Run records](#run-records)
- [Results](#results)
- [Verification of the code against the run records](#verification-of-the-code-against-the-run-records)
- [Internal names](#internal-names)
- [Contributing](#contributing)
- [License](#license)
- [Citation](#citation)

## Quick start

```bash
git clone https://github.com/ozatamago/protocol-bo-ai4dd2026.git
cd protocol-bo-ai4dd2026
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest && pip install -e .
bash scripts/reproduce_paper.sh      # every number, table and figure of the paper from the run records (CPU, 30 s)
pytest                               # the same, re-runs of the CPU arms compared with the records, API tests (CPU, 2 min)
python examples/quickstart.py        # ProtocolUCB on three DNA-assembly protocols in labcode format (CPU, 3 min)
```

## One command

```bash
pip install "git+https://github.com/ozatamago/protocol-bo-ai4dd2026"     # add [cuda] on an NVIDIA GPU
protocolucb golden_gate.yaml gibson.ofplang.yaml ludox.nt od_assay.json --observations results.csv --append
#   next experiment : gibson  insert_vector_ratio=3  incubation_min=30  voltage_kv=1.8
#   best so far     : ...
```

`protocolucb` reads each file in its own format (labcode, ofplang v0, LabOP, Autoprotocol or protocolucb YAML,
detected from the extension and content; `protocolsio:<id>` structures a protocols.io protocol with Claude), combines
them into one library (operations of the same type share one model), reads the observations so far from a CSV file
(`protocol`, one column per condition, `value`), and prints the next experiment and the current best candidate. With
`--append` it adds the next experiment to the CSV with an empty `value`: run it, fill in the measurement, and run the
command again. The posterior is recomputed from the CSV with a fixed seed each time, so the same file gives the same
answer on any computer.

The candidate conditions come from `<file>.conditions.yaml` next to each file (or one `--conditions` file with an
entry per protocol); for LabOP and Autoprotocol the entry also says which values are the conditions:

```yaml
# ludox_protocol.conditions.yaml
conditions: {water_ul: [50, 100, 150], ludox_ul: [50, 100, 150]}     # every combination is a candidate
parameters: {water_ul: CallBehaviorAction3.amount, ludox_ul: CallBehaviorAction5.amount}
```

`protocolucb doctor [files]` shows what the computer offers (CPU cores, memory, JAX backend and GPUs) and the settings
the command would use there (particles, chunk size). The examples in `examples/` all have conditions files, so
`protocolucb examples/dna_assembly/gibson.yaml examples/ofplang/dna_assembly.yaml examples/labop/ludox_protocol.nt
examples/autoprotocol/od_assay.json` runs as is (about 5 s on a CPU). Protocols whose measured outputs are different
quantities can be combined, but the next experiment is chosen by comparing their predicted values, so measure the
outputs on a common scale when they are to be compared.

## Using ProtocolUCB on your own protocols

`pip install -e .` installs the package `protocolucb` (`src/protocolucb/`). It implements the model and the
acquisition rule of the paper for any library of protocols that share operation types:

- each protocol is a directed acyclic graph of operations; an operation's input is its parents' outputs followed by
  its own controlled conditions, and only the output of the terminal operation is measured (with Gaussian noise);
- every operation type is one Gaussian-process operation map (squared-exponential kernel), shared by all its
  occurrences in all protocols; operations evaluated at identical inputs are evaluated once;
- the posterior is a particle approximation over the hidden operation maps (whitened latent values), reweighted with
  the exact likelihood of the terminal layer (Rao-Blackwellised), resampled when the effective sample size falls
  below 65%, and moved by blocked pCN steps (48 steps in segments of 8, one block per operation type);
- the next pair maximises the upper confidence bound `mean + sqrt(log(n + 2)) * sd` over the protocol-condition
  pairs not yet observed, and the recommendation is the pair with the largest posterior mean.

**In Python:**

```python
from protocolucb import Node, OperationType, Protocol, ProtocolLibrary, ProtocolUCB, grid

conditions = grid(ratio=[1.0, 3.0, 5.0], voltage=[1.5, 1.8, 2.1])          # candidate conditions (9 rows)
def assembly_protocol(name, method):
    return Protocol(name, [
        Node("mix", "Mix", conditions=("ratio",)),
        Node("assembly", method, parents=("mix",)),
        Node("electroporation", "Electroporation", parents=("assembly",), conditions=("voltage",)),
        Node("sequencing", "Sequencing", parents=("electroporation",)),   # terminal: the measured response
    ], output="sequencing", candidates=conditions)

library = ProtocolLibrary(
    [assembly_protocol("golden_gate", "GoldenGate"), assembly_protocol("gibson", "Gibson")],
    [OperationType("Mix", amplitude=0.7, lengthscale=2.0),               # one lengthscale per input dimension
     OperationType("Electroporation", lengthscale=(0.5, 0.3))],          # (assembly output, voltage); others: defaults
)
optimizer = ProtocolUCB(library, noise_std=0.05, n_particles=4096)

optimizer.observe("golden_gate", {"ratio": 3.0, "voltage": 1.8}, 0.42)  # initial data (candidate dict or index)
for _ in range(20):
    s = optimizer.suggest()                                             # s.protocol, s.index, s.conditions
    y = run_in_the_lab(s.protocol, s.conditions)                       # your experiment
    optimizer.observe(s.protocol, s.index, y)
best = optimizer.recommend()                                            # largest posterior mean
mean, sd = optimizer.posterior_by_protocol()["gibson"]                 # posterior over one protocol's candidates
```

**From other protocol formats.** Every loader returns a `ProtocolLibrary`; candidate conditions are given per
protocol (`{protocol: {condition: values}}`, see `grid`). In every format, the same operation type in different
protocols shares one model, and the graph follows the flow of material: an operation depends on the operations whose
output it takes and on the last earlier operation that acted on the same container. Operations with neither inputs
nor conditions are constant and removed; an operation used with different numbers of inputs gets one type per input
dimension (`name#d`).

| Format | Loader | Operations / types | Conditions | Measured output |
|---|---|---|---|---|
| [labcode / ofplang-proto](https://github.com/kaizu/ofplang-proto/tree/main/samples) YAML | `load_labcode` | `operations` (`type`), `connections` | protocol `input`s | the operation connected to `output` |
| [ofplang v0](https://github.com/kaizu/ofplang) | `load_ofplang` | atomic processes; composite, `map`, `fold` unrolled; `branch` on a Bool input and `do_while` counts give one protocol per choice | numeric entry inputs | the entry process output |
| [LabOP](https://bioprotocols.github.io/labop) (RDF; `pip install -e ".[labop]"`) | `load_labop` | `CallBehaviorAction` primitives; object flows and containers; bookkeeping primitives passed through | value pins named in `parameters` (`labop_parameters` lists them) | the action feeding the output parameter, or `output` |
| [Autoprotocol](https://autoprotocol.org) JSON | `load_autoprotocol` | instruction `op`s; containers (`refs`); seal/cover passed through; repeated ops merged | `${name}` placeholders, or field paths in `parameters` | the last measurement, or `output` |
| protocolucb YAML (`protocolucb.spec`) | `load_spec` | `operations` with `type`, `parents` | `conditions` with candidates | `output` |
| [protocols.io](https://www.protocols.io) (`pip install -e ".[llm,ofplang]"`) | `protocolucb.protocolsio` | structured by Claude, written as an ofplang v0 document (validated) for review | numeric parameters stated in the steps, with candidates around them (in `<name>.conditions.yaml`) | the measurement step |

```python
from protocolucb import load_labop, labop_parameters, load_autoprotocol, grid
labop_parameters("examples/labop/ludox_protocol.nt")      # numeric value pins you can optimise
library = load_labop({"ludox": "examples/labop/ludox_protocol.nt"},
                     {"ludox": grid(water=[50, 100], ludox=[50, 100])},
                     parameters={"ludox": {"water": "CallBehaviorAction3.amount",
                                           "ludox": "CallBehaviorAction5.amount"}})
library = load_autoprotocol(["examples/autoprotocol/od_assay.json"],   # "${incubation_min}:minute" placeholders
                            {"od_assay": grid(buffer_volume=[50, 100], sample_volume=[5, 10], incubation_min=[30, 60])})
```

**protocols.io.** Protocols there are written for people, so `protocolucb.protocolsio` asks Claude (Claude Opus 5.5,
structured JSON output) to propose the operations, their types and dependencies, the tunable numeric parameters with
candidate values, and the measured output. From that structure it builds an **ofplang v0 document**
deterministically (atomic processes for the operation types, a composite `main` wiring them, numeric entry inputs for
the conditions), validates it with the `ofplang` package, and writes `<name>.ofplang.yaml` plus `<name>.conditions.yaml`
(candidate values, units, source steps and the model's assumptions, for which ofplang has no place). Operation types
found in earlier protocols are passed to the next one, so the same operation gets the same type across protocols.
Review and edit both files before optimising; the documents are ordinary ofplang and can be shared as such.

```python
from protocolucb.protocolsio import fetch_protocol, structure_protocols, save_ofplang, load_structured
protocols = [fetch_protocol(pid, token=PROTOCOLS_IO_TOKEN) for pid in (12345, 67890)]
paths = [save_ofplang(s, "structured/")[0]           # needs ANTHROPIC_API_KEY (or ant auth login)
         for s in structure_protocols(protocols)]    # -> review structured/*.ofplang.yaml, *.conditions.yaml
library = load_structured(paths)                     # = load_ofplang with the candidates of the conditions files
```

See [examples/quickstart.py](examples/quickstart.py), [examples/dna_assembly/](examples/dna_assembly/) and
[examples/ofplang/](examples/ofplang/) for complete examples.

**Practical notes.**
- Put the conditions on scales where the lengthscales are meaningful (or give one lengthscale per input in the units
  of that input). Operation outputs have the prior scale of `amplitude`; the paper used amplitude 0.7 and
  lengthscales 1.0 (first-stage operations on conditions in [-1, 1]) and 0.5 (operations on upstream outputs).
- The terminal (measured) operation is integrated out exactly and must be a type that does not occur elsewhere
  (with several objectives, one such type per objective).
- The cost grows with the number of distinct input points of each hidden operation type (a Cholesky factorisation
  per particle) and with the number of particles. Small libraries run on a CPU; for libraries of the paper's size
  (16 protocols x 64 conditions) use a GPU and 16,384 particles, as in the paper. On machines with more than
  64 cores, OpenBLAS can fail inside JAX on the CPU; restrict the cores (e.g. `taskset -c 0-15`).
- Validation: `tests/test_api.py` checks the exact Gaussian-process limit, agreement with importance sampling, and
  that the network of the 16-protocol library of Section 4.2 written with this API reproduces the paper's objective
  draws (to 2e-8). `validation/` runs the API on the paper's Section 4.2 replicates and compares its regrets with the
  paper's ProtocolUCB records (see [Validation of the protocolucb API](#validation-of-the-protocolucb-api)).

## What ProtocolUCB cannot do

Protocol languages such as ofplang, LabOP and Autoprotocol allow protocols that ProtocolUCB does not accept. The
loaders reject them with an error (or need an explicit choice), because the model has a fixed structure:

- **Steps that depend on intermediate results are not supported.** ProtocolUCB needs the graph of a protocol to be
  fixed before the experiment runs. A branch decided by a measurement made during the run (e.g. "if the OD is
  below 0.5, add more medium") and a loop that repeats until a condition is met ("passage until confluent") cannot
  be modelled as such. They can only be used with the arm or the number of repetitions fixed in advance
  (`branch_arms`, `loop_iterations`, `repeat`), and each fixed choice is then a separate protocol.
- **Constraints on a measurement are not supported.** Several measured outputs can be optimised together (see
  *Several objectives* below), but a requirement such as "purity at least 0.9" is not modelled; treat the
  constrained measurement as an objective and pick from the Pareto set.

**Intermediate measurements are supported for learning.** The paper observes only the final output, but when an
intermediate result is also measured (e.g. the DNA concentration after assembly), give it to ProtocolUCB with
`observe(protocol, conditions, y, node="assembly")` (or a `node` column in the CSV). It enters the likelihood as a
noisy measurement of that operation's output (noise s.d. `intermediate_noise_std`, default `noise_std`) and informs
the shared operation model in every protocol; the final output remains the quantity that is optimised.

**Several objectives.** A protocol can end in several measured outputs, each optimised (maximised): give
`Protocol(..., output={"yield": "measure", "purity": "assay"})`, with the same objective names in every protocol and
one terminal operation type per objective (Python API only for now; the file loaders and the `protocolucb` command
build one output per protocol). Observations are then mappings (`observe(p, c, {"yield": 0.8, "purity":
0.3})`; a missing objective is allowed), `posterior()` returns arrays of shape `(n_pairs, n_objectives)`, and
`pareto_set()` returns the pairs whose posterior means are not dominated. Two acquisition rules are available:

- `suggest(acquisition="rs-ucb")` (default): random scalarization UCB (Paria, Kandasamy and Poczos, UAI 2019). Each
  step draws weights from a flat Dirichlet distribution and maximises the Chebyshev scalarization of the
  per-objective UCBs `mean + c_n * sd` of ProtocolUCB, so the Pareto front is explored over successive steps;
- `suggest(acquisition="ehvi")`: expected hypervolume improvement over the Pareto front of the posterior means at
  the observed pairs, computed by Monte Carlo over the particles.

`validation/multiobjective.py` compares them on a two-objective version of the branching-and-merging library (see
[Validation of the protocolucb API](#validation-of-the-protocolucb-api)). The consistency theorem of the paper covers
one objective only.

Other requirements, which the loaders handle where they can:

- Loops with a fixed number of passes are unrolled into a chain (ofplang `fold` and `do_while` with
  `loop_iterations`, `repeat` in the protocolucb YAML format); a feedback loop of unknown length is the case above.
- Conditions take values in a finite set; a continuous condition is discretised beforehand (`{range: [lo, hi], n: 8}`
  or `step`).
- The measured (terminal) operation is integrated out exactly and must be of a type that no other operation uses
  (the loaders rename it when needed).
- Hyperparameters of the operation models are fixed by the user, as in the paper; they are not learned from data.
- The cost grows with the number of distinct input points of each operation type; large libraries need a GPU.

## Validation of the protocolucb API

`src/protocolucb` is a new, general implementation of the paper's model, not the paper's code. Two checks compare
it with the paper:

1. **Generative model** (`tests/test_api.py`, CPU). The 16-protocol library of Section 4.2 written with the API
   (`validation/pbw16.py`) has the paper's latent dimension (1,152), and with the same standard-normal draws its
   network reproduces the paper's objective draws (`draw_pbw16_teacher`) for all 1,024 pairs within 2e-8 (rounding of
   blockwise versus one-shot Cholesky factorisation).
2. **Optimisation** (`validation/run_pbw16.py`, `validation/compare_pbw16.py`, GPU). The API was run on replicates
   0-31 of Section 4.2 (shared maps) with the paper's objective, noise and initial design (regenerated with the
   paper's code and checked against the published records) and the paper's settings (16,384 particles, 48 pCN
   steps, ESS fraction 0.65, t = 40). The two implementations use different random numbers inside the particle
   approximation, so the comparison is statistical (paired over the 32 replicates, 95% bootstrap intervals):

| | t = 24 | t = 40 |
|---|---|---|
| Mean protocol-wise regret, API | 0.2992 [0.2440, 0.3556] | 0.2484 [0.1878, 0.3126] |
| Mean protocol-wise regret, paper's ProtocolUCB | 0.3085 [0.2473, 0.3737] | 0.2452 [0.1946, 0.2991] |
| API minus paper (paired) | -0.0094 [-0.0450, 0.0279] | 0.0032 [-0.0369, 0.0422] |
| Joint regret, API | 0.0991 [0.0312, 0.1890] | 0.0713 [0.0283, 0.1262] |
| Joint regret, paper's ProtocolUCB | 0.0992 [0.0391, 0.1782] | 0.0337 [0.0179, 0.0542] |
| API minus paper (paired) | -0.0001 [-0.0790, 0.0650] | 0.0376 [-0.0040, 0.0919] |

All paired differences are inconclusive (the intervals contain zero), and the protocol-wise regrets agree closely.
The joint regret at t = 40 is heavy-tailed: on these 32 replicates the paper's ProtocolUCB had 0.034, lower than
its mean over all 128 replicates (0.067), while the API's 0.071 is close to that mean. The API took a median of
4 min per replicate on one H100 NVL or about 10 min on one V100 (the paper's code: 20 min on one V100). The records
are in `results/api_validation/PB-W16/` and the full comparison (t = 16, 24, 32, 40, and against independent
GPN-UCB) in `results/api_validation/comparison_PB-W16_32reps.txt`.

Three small checks on CPU (minutes each) cover what the paper's experiments do not. The library has two protocols,
`diamond` (Prep -> {Heat, Wash} -> Mix -> Measure: a branch and a merge) and `chain` (Prep -> Heat -> Measure), with
30 protocol-condition pairs; each operation is a function drawn from a squared-exponential GP (amplitude 0.7,
lengthscales 1.0 on conditions and 0.5 on upstream outputs), and observations have noise s.d. 0.1. Means over
objectives drawn from the prior, 95% paired bootstrap intervals, 2 initial observations, 512 particles.

3. **Branching and merging** (`validation/branch_merge.py --reps 50`). After 6 observations the particle
   posterior agrees with importance sampling from 2^17 prior draws to 0.016 (mean) and 0.015 (s.d.). The simple
   regret of ProtocolUCB is lower than that of random search from 10 observations on: 0.043 versus 0.091 at 14
   observations (difference 0.049 [0.014, 0.088]). Measuring the output of Heat in every experiment as well
   (`--intermediate heat`) makes no clear difference here (-0.001 [-0.015, 0.013] at 14 observations).
4. **Two objectives** (`validation/multiobjective.py --reps 20`; Measure and Assay after the last operation, 60
   output values). Hypervolume regret of the recommended set (posterior Pareto set; random search: the
   non-dominated observed pairs):

| Observations | RS-UCB | EHVI | Random search | Random minus RS-UCB | Random minus EHVI | RS-UCB minus EHVI |
|---|---|---|---|---|---|---|
| 5 | 0.259 | 0.348 | 0.642 | 0.383 [0.108, 0.732] | 0.294 [0.111, 0.495] | -0.089 [-0.281, 0.035] |
| 8 | 0.121 | 0.134 | 0.574 | 0.453 [0.157, 0.840] | 0.440 [0.144, 0.801] | -0.012 [-0.107, 0.100] |
| 14 | 0.115 | 0.057 | 0.372 | 0.257 [0.005, 0.641] | 0.315 [0.057, 0.689] | 0.058 [-0.036, 0.165] |

   Both acquisition rules beat random search; the difference between them is inconclusive with 20 objectives
   (the regret is heavy-tailed: one replicate left EHVI at 0.46 and RS-UCB at 0.004). Part of the gap to random
   search comes from the recommendation rule, since random search recommends only pairs it has observed.

## Repository structure

```
├── experiments/   code of the experiments and of the two aggregators (experiments/README.md, PROVENANCE.md)
├── results/       run records of Sections 4.1 and 4.2, and the logs of the verification (results/README.md)
├── analysis/      Figure 2, the executed-query figure, and every number of the paper, from the run records
├── scripts/       reproduce_paper.sh, run_section41.sh, run_section42.sh, comparison and check tools
├── src/protocolucb/  the ProtocolUCB package for your own protocols (Python API and labcode loader)
├── examples/      quickstart.py and DNA-assembly protocols in labcode format
├── validation/    the API on the paper's Section 4.2 replicates, compared with the paper's records
├── tests/         regression tests and API tests (run by GitHub Actions on every push)
├── workflows/     the driver script of the Section 4.2 runs, as run on the authors' machine
├── paper/         LaTeX source of the camera-ready paper
└── docs/          figures of this README
```

## Requirements

| Item | Requirement |
|---|---|
| OS | Linux (tested on Ubuntu 24.04) |
| Python | 3.12 (the paper's runs and the verification used 3.12.9) |
| Reproducing the results from the run records; tests | CPU only |
| Running GP-UCB and random search | CPU only |
| Running GPN-UCB and ProtocolUCB | NVIDIA GPU with CUDA 12 (JAX 0.10.2); the paper used Tesla V100 SXM2 16 GB |

## Installation

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` (and the same list in `pyproject.toml`) pins the versions with which the run records were
reproduced bit for bit. To run the GPU arms, additionally install the CUDA build of JAX:

```bash
pip install "jax[cuda12]==0.10.2"
```

## Running the experiments

The two scripts below run every arm of an experiment with the settings of the paper (128 paired replicates), pool
the arms, and aggregate them. The run names get the prefix `rerun_` (variable `PREFIX`), so the published records stay
unchanged; set `WORKERS` to the number of GPUs (the paper used 8) and `REPS` to run fewer replicates.

```bash
WORKERS=8 bash scripts/run_section41.sh   # Section 4.1: GPN-UCB (3 particle counts), fixed and refit GP-UCB, random
WORKERS=8 bash scripts/run_section42.sh   # Section 4.2: ProtocolUCB, independent GPN-UCB, independent GP-UCB, random
```

| Experiment | Arm (paper) | Device | Median time per replicate in the paper's runs |
|---|---|---|---|
| Section 4.1 | GPN-UCB, 4,096 / 262,144 particles | one / two V100 | 1.8 s / 47 s |
| Section 4.1 | fixed GP-UCB | CPU | 0.4 s |
| Section 4.2 | ProtocolUCB | one V100 | 20 min |
| Section 4.2 | independent GPN-UCB | one V100 | 2.7 min |
| Section 4.2 | independent GP-UCB | CPU | 11 s |

The times are sums of the per-round times recorded in the run records. The GPN arms must run with the number of GPUs
per worker of the paper (one, or two for 262,144 particles; the scripts do this) to reproduce the records bit for bit.

**One replicate.** The scripts in `experiments/` take `--families`, `--arms`, `--replicates`, `--replicate-start` and
`--run-name`; every other setting defaults to the paper's value (the full command lines are recorded in each
`results/*/run_config.json`). For example, one replicate of independent GP-UCB and random search on the shared-map
library of Section 4.2, on the CPU (about 10 seconds), compared with the published record:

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

`check_rerun.py` prints `ALL_MATCH` when every result array equals the published one bit for bit. Arrays that the
re-run writes in addition (see [Verification](#verification-of-the-code-against-the-run-records)) are reported as
"extra arrays" and do not count as differences. The fixed GP-UCB hyperparameters were fitted by
`experiments/u14_fit_single_gp_hypers.py` and `experiments/u15_fit_single_gp_hypers.py`; their outputs are the
`results/*/single_fixed_hypers_*.json` files.

## Reproducing the results from the run records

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
exactly to the printed digits. Figure 1 (the DNA-assembly protocol library) is a diagram, drawn in
`paper/figures/dna_assembly_protocols.tex`.

## Run records

The run records of the paper (about 55 MB) are in `results/`; [results/README.md](results/README.md) describes every
directory and array. They take the place of pretrained models: each `rep_NNNN.npz` holds one replicate of one arm
(objective draw, executed queries, recommendations and regrets at each checkpoint, posterior-mean snapshots), and
each `run_config.json` holds the command line, the machine and the seeds. Posterior particles and checkpoints are not
included.

## Results

![Figure 2](docs/fig_experimental_summary.png)

**Figure 2.** (a) Regret reduction of GPN-UCB (262,144 particles) relative to fixed-hyperparameter GP-UCB at T = 20,
on three compositional objective families and the single-GP control. (b) Joint recommendation regret s(t) and
(c) mean protocol-wise simple regret through t = 40 on the 16-protocol library with shared operation maps. Whiskers
and bands are 95% bootstrap intervals over 128 paired draws. Command: `python analysis/plot_experimental_summary.py`.

**Section 4.2, shared maps** (mean simple regret over 128 paired draws, 95% bootstrap interval; tab:transfer-t40-results).
Command: `bash scripts/reproduce_paper.sh` (rows "tab:transfer-t40-results").

| Method | Joint regret, t = 40 | Mean protocol-wise regret, t = 40 | Protocol-wise reduction by ProtocolUCB |
|---|---|---|---|
| ProtocolUCB | **0.0674** [0.0476, 0.0903] | **0.2313** [0.2071, 0.2566] | — |
| Independent GPN-UCB | 0.0761 [0.0507, 0.1063] | 0.2980 [0.2681, 0.3284] | 0.0667 [0.0453, 0.0891] |
| Independent GP-UCB | 0.1101 [0.0771, 0.1483] | 0.3104 [0.2811, 0.3407] | 0.0791 [0.0570, 0.1017] |
| Random search | 0.1040 [0.0769, 0.1352] | 0.2748 [0.2511, 0.2989] | 0.0434 [0.0237, 0.0643] |

Sharing lowers the mean protocol-wise regret by 22% relative to independent GPN-UCB at t = 40; the difference in joint
regret is inconclusive.

**Section 4.1** (mean simple regret at T = 20; tab:composition-all-results). Command: `bash scripts/reproduce_paper.sh`.

| Method | Smooth, depth 3 | Smooth, depth 5 | Rough, depth 5 | Single-GP control |
|---|---|---|---|---|
| GPN-UCB, 262,144 particles | **0.0182** [0.0129, 0.0243] | **0.0230** [0.0166, 0.0303] | **0.0668** [0.0468, 0.0892] | 0.0136 [0.0083, 0.0198] |
| Fixed exact GP-UCB | 0.0353 [0.0206, 0.0558] | 0.0439 [0.0315, 0.0582] | 0.1350 [0.0875, 0.1932] | **0.0133** [0.0082, 0.0191] |
| Refit exact GP-UCB | 0.1042 [0.0695, 0.1433] | 0.0729 [0.0510, 0.0990] | 0.1407 [0.1019, 0.1847] | 0.0792 [0.0413, 0.1262] |
| Random search | 0.0889 [0.0659, 0.1149] | 0.0561 [0.0383, 0.0781] | 0.1331 [0.0983, 0.1701] | 0.1893 [0.1471, 0.2359] |

## Verification of the code against the run records

The run records were produced on 2026-08-19 (Section 4.1) and 2026-08-23 (Section 4.2) on the authors' machine
(8x Tesla V100 SXM2). The code of Section 4.2 was later extended for other experiments, and no copy taken exactly on
2026-08-23 survives; `experiments/` contains the earliest surviving copies, listed with their dates and md5 in
[experiments/PROVENANCE.md](experiments/PROVENANCE.md). On 2026-12-02 we re-ran replicates with this code and
compared every result array with the published records:

| Experiment | Arm | Families | Replicates re-run | GPU | Result |
|---|---|---|---|---|---|
| Section 4.1 | `single_fixed`, `single_mle`, `random` | TA3, TB, TA5, TC | 0, 1 | (CPU) | identical |
| Section 4.1 | `gpn_p4096`, `gpn_p32768` (one GPU) | TA3, TB, TA5, TC | 0 | H100 NVL | identical |
| Section 4.1 | `gpn_p262144` (two GPUs) | TA3, TB, TA5, TC | 0 | 2x H100 NVL | identical |
| Section 4.2 | `indep_single`, `random` | PB-W16, PB-WIND16 | 0, 1 | (CPU) | identical |
| Section 4.2 | `indep_gpn` | PB-W16, PB-WIND16 | 0 | V100 | identical |
| Section 4.2 | `shared_gpn` (ProtocolUCB) | PB-W16 (0, 1), PB-WIND16 (0) | 0, 1 | V100 | identical |
| Section 4.2 | `shared_gpn` (ProtocolUCB), `indep_gpn` | PB-W16, PB-WIND16 | 0, 1 | H100 NVL | identical queries, recommendations and regrets; posterior means differ by at most 4.4e-16 |

"Identical" means that every result array of the published record (objective, queried points, recommendations,
regrets, posterior-mean snapshots, pCN statistics) is equal bit for bit; only the wall-clock times differ. The later
copies of the Section 4.2 code write a few additional arrays (`adaptive_*`, `ess_by_round`, `target_*`) and
configuration keys with default values (`adaptive_checkpoint_offsets: []`, `grid_indices: [32]`,
`warmup_batch_size: 1`) that do not change the computation. A re-run of `gpn_p4096` on two GPUs instead of one gave
different results (`results/verification/verify_u14gpn_small_2gpus_1654.out`): the particles are split across the
GPUs. On an H100 instead of the V100, ProtocolUCB and independent GPN-UCB made the same decisions, but their posterior means differed in the
last bit. `scripts/run_section41.sh` (with `GPN_ARMS="gpn_p4096 gpn_p32768"`, one GPU) and `scripts/run_section42.sh` were
also run end to end with one replicate (`REPS=1`); their records agree with the published ones as in the table. The
logs and the comparison of each re-run are in `results/verification/`.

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
repository. The driver script in `workflows/` and the logs record absolute paths of the authors' machines.

## Contributing

Questions, bug reports and reproductions on other hardware are welcome as
[GitHub issues](https://github.com/ozatamago/protocol-bo-ai4dd2026/issues); see [CONTRIBUTING.md](CONTRIBUTING.md).
The code in `experiments/` is kept as it produced the paper's results, so changes to it are accepted only as fixes
that keep `pytest` passing.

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
