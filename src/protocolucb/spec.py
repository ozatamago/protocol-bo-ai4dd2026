"""The protocolucb YAML format: a short, human-editable description of a protocol for ProtocolUCB.

It is the format written by ``protocolucb.protocolsio`` (protocols structured by an LLM, for review) and can also be
written by hand::

    name: golden_gate
    operations:                 # in execution order
      - id: mix
        type: Mix               # operation type: the same type in any protocol shares one model
        conditions: [ratio]
      - id: assembly
        type: GoldenGateAssembly
        parents: [mix]          # operations whose material or result this operation takes
        conditions: [cycles]
      - id: sequencing
        type: Sequencing
        parents: [assembly]
    output: sequencing          # the operation whose result is measured
                                # (an operation with `repeat: 3` is a loop of 3 passes, unrolled into a chain)
    conditions:                 # candidate values of each condition (or a list directly)
      ratio: {unit: "insert:vector", candidates: [1, 3, 5]}
      cycles: {range: [10, 50], n: 5}   # a continuous range, discretised beforehand (n points or step)
    operation_types:            # optional Gaussian-process hyperparameters
      Mix: {amplitude: 0.7, lengthscale: 2.0}

Conditions are combined as a grid (every combination is a candidate) unless ``candidate_table: true``, in which case
all condition lists have the same length and row i is candidate i.
"""
from __future__ import annotations

import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

from ._graph import adapt_operation_types, build_protocol, split_types_by_input_dim
from .library import OperationType, Protocol, ProtocolLibrary, candidate_values, grid


def _load(source) -> dict:
    if isinstance(source, Mapping):
        return dict(source)
    import yaml

    return yaml.safe_load(pathlib.Path(source).read_text())


def protocol_from_spec(source, candidates: Mapping[str, Sequence[float]] | None = None, *, name: str | None = None) -> Protocol:
    """Read one protocol in the protocolucb YAML format (a path or a parsed mapping)."""
    spec = _load(source)
    name = name or spec.get("name") or (pathlib.Path(source).stem if not isinstance(source, Mapping) else "protocol")
    if candidates is None:
        columns = {cname: list(candidate_values(c)) for cname, c in (spec.get("conditions") or {}).items()}
        candidates = columns if spec.get("candidate_table") else (grid(**columns) if columns else {})
    nodes, last = {}, {}
    for op in spec.get("operations") or []:
        oid, typ = str(op["id"]), str(op["type"])
        parents = [last.get(str(p), str(p)) for p in op.get("parents") or []]
        conds = [str(c) for c in op.get("conditions") or []]
        repeat = int(op.get("repeat", 1))  # a loop of `repeat` passes, unrolled into a chain
        prev = None
        for k in range(repeat):
            nid = oid if k == 0 else f"{oid}[{k + 1}]"
            nodes[nid] = (typ, parents if k == 0 else [prev], conds)
            prev = nid
        last[oid] = prev
    output = last.get(str(spec.get("output")), str(spec.get("output")))
    if output not in nodes:
        raise ValueError(f"{name}: output {spec.get('output')!r} is not one of the operations")
    return build_protocol(name, nodes, output, candidates)


def spec_operation_types(sources: Sequence[Any]) -> dict[str, OperationType]:
    out = {}
    for src in sources:
        for t, h in (_load(src).get("operation_types") or {}).items():
            out[t] = OperationType(t, float(h.get("amplitude", 0.7)),
                                   tuple(h["lengthscale"]) if isinstance(h.get("lengthscale"), list) else float(h.get("lengthscale", 0.5)))
    return out


def load_spec(sources: Mapping[str, Any] | Sequence[Any], candidates: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
              operation_types: Mapping[str, OperationType] | Sequence[OperationType] | None = None) -> ProtocolLibrary:
    """Build a protocol library from protocolucb YAML files (paths, or a mapping name -> path or parsed mapping).

    Candidates and operation types come from the files unless given here (per protocol name / per type).
    """
    items = list(sources.items()) if isinstance(sources, Mapping) else [(None, s) for s in sources]
    protocols = [protocol_from_spec(src, (candidates or {}).get(n) if n else None, name=n) for n, src in items]
    types = spec_operation_types([s for _, s in items])
    if operation_types:
        types.update(operation_types if isinstance(operation_types, Mapping) else {t.name: t for t in operation_types})
    protocols = split_types_by_input_dim(protocols)
    return ProtocolLibrary(protocols, adapt_operation_types(protocols, types))
