"""ProtocolUCB on your own protocols: a library of three DNA-assembly protocols written in the labcode format.

The three protocols (examples/dna_assembly/*.yaml) share the operations Mix, Electroporation, Culture and Sequencing
and differ in the assembly method. ProtocolUCB models every operation type once and shares it across the protocols,
so a measurement of one protocol also informs the others.

In a real campaign, `measure` is the laboratory: run the suggested protocol at the suggested conditions and return
the measured response. Here a response surface drawn from the model's prior plays that role.

usage: python examples/quickstart.py      (CPU, about 1 minute)
"""
from pathlib import Path

import numpy as np

from protocolucb import OperationType, ProtocolUCB, grid, load_labcode

HERE = Path(__file__).resolve().parent

# 1. Candidate conditions of each protocol (physical units).
common = dict(insert_vector_ratio=[1.0, 3.0, 5.0], voltage_kv=[1.5, 1.8, 2.1])
candidates = {
    "golden_gate": grid(cycles=[10.0, 30.0, 50.0], **common),
    "gibson": grid(incubation_min=[15.0, 30.0, 60.0], **common),
    "yeast_assembly": grid(recovery_h=[1.0, 2.0, 4.0], **common),
}

# 2. Gaussian-process priors of the operation types. An operation's input is its parents' outputs followed by its
#    own conditions; give one lengthscale per input dimension in the units of that input.
operation_types = [
    OperationType("Mix", amplitude=0.7, lengthscale=2.0),                       # (ratio)
    OperationType("GoldenGateAssembly", lengthscale=(0.5, 20.0)),               # (Mix output, cycles)
    OperationType("GibsonAssembly", lengthscale=(0.5, 25.0)),                   # (Mix output, minutes)
    OperationType("YeastAssembly", lengthscale=(0.5, 1.5)),                     # (Mix output, hours)
    OperationType("Electroporation", lengthscale=(0.5, 0.3)),                   # (assembly output, kV)
    OperationType("Culture", lengthscale=0.5),                                  # (electroporation output)
    OperationType("Sequencing", lengthscale=0.5),                               # (culture output) -> measured
]

library = load_labcode(sorted(p for p in HERE.glob("dna_assembly/*.yaml") if not p.name.endswith(".conditions.yaml")),
                       candidates, operation_types)
print(library.summary())

# 3. The laboratory (here: a response surface drawn from the prior, plus measurement noise).
optimizer = ProtocolUCB(library, noise_std=0.05, n_particles=256, pcn_steps=16, seed=0)  # use more on a GPU
rng = np.random.default_rng(1)
_, truth = optimizer.net.sample_prior(rng)


def measure(protocol: str, index: int) -> float:
    return float(truth[library.flat_index(protocol, index)] + 0.05 * rng.normal())


# 4. Initial design: one middle candidate of each protocol.
initial = [(p.name, p.n_candidates // 2) for p in library.protocols]
optimizer.observe_many([(name, i, measure(name, i)) for name, i in initial])

# 5. Sequential optimisation.
for t in range(20):
    s = optimizer.suggest()
    y = measure(s.protocol, s.index)
    optimizer.observe(s.protocol, s.index, y)
    print(f"{t + 1:2d}  {s.protocol:15s} {s.conditions}  ucb mean {s.mean:+.3f} sd {s.sd:.3f}  measured {y:+.3f}")

best = optimizer.recommend()
regret = truth.max() - truth[library.flat_index(best.protocol, best.index)]
print(f"\nrecommended: {best.protocol} {best.conditions} (posterior mean {best.mean:+.3f}); simple regret {regret:.4f}")
for p in library.protocols:
    r = optimizer.recommend(p.name)
    print(f"  best {p.name:15s} {r.conditions}  posterior mean {r.mean:+.3f} sd {r.sd:.3f}")
