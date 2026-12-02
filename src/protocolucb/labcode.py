"""Protocols written in the labcode / ofplang-proto YAML format.

A protocol file has a protocol-level ``input`` list (the controlled conditions), an ``output`` list (the measured
response), ``operations`` (``id`` and ``type``) and ``connections``. Each connection links a source address
``input: [operation id or "input", port]`` to a destination address ``output: [operation id or "output", port]``
(see https://github.com/kaizu/ofplang-proto/tree/main/samples). The mapping to a ProtocolUCB protocol is:

* every operation becomes a node whose operation type is its ``type``, so operations of the same type share one
  Gaussian-process operation map across all protocols of the library;
* a connection from operation ``a`` to operation ``b`` makes ``a`` a parent of ``b`` (in the order of the
  connections);
* a connection from the protocol input ``x`` to operation ``b`` makes ``x`` a condition of ``b``;
* the operation connected to the protocol output (``output_port``, by default the only one) is the terminal node;
* operations whose type is in ``passthrough_types`` (by default labware handling such as ``ServePlate96`` and
  ``StoreLabware``) carry objects without changing the response; they are removed and their parents are connected
  to their children. Literal ``value`` inputs of operations are fixed settings and are not modelled.
"""
from __future__ import annotations

import pathlib
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .library import Node, OperationType, Protocol, ProtocolLibrary

DEFAULT_PASSTHROUGH_TYPES = frozenset({"ServePlate96", "StoreLabware"})


def protocol_from_labcode(source: str | pathlib.Path | Mapping[str, Any], candidates: Mapping[str, Sequence[float]],
                          *, name: str | None = None, output_port: str | None = None,
                          passthrough_types: Iterable[str] = DEFAULT_PASSTHROUGH_TYPES) -> Protocol:
    """Read one labcode protocol (a YAML path or an already parsed mapping)."""
    if isinstance(source, Mapping):
        raw, default_name = source, "protocol"
    else:
        import yaml

        path = pathlib.Path(source)
        raw, default_name = yaml.safe_load(path.read_text()), path.stem
    name = name or default_name
    ops = {str(o["id"]): str(o["type"]) for o in raw.get("operations", ())}
    inputs = {str(i["id"]) for i in raw.get("input", ())}
    outputs = [str(o["id"]) for o in raw.get("output", ())]
    if output_port is None:
        if len(outputs) != 1:
            raise ValueError(f"protocol {name!r} has outputs {outputs}; choose one with output_port")
        output_port = outputs[0]
    passthrough = set(passthrough_types)

    parents: dict[str, list[str]] = {o: [] for o in ops}
    conditions: dict[str, list[str]] = {o: [] for o in ops}
    terminal: list[str] = []
    for conn in raw.get("connections", ()):
        (src, _src_port), (dst, dst_port) = conn["input"], conn["output"]
        src, dst = str(src), str(dst)
        if dst == "output":
            if str(dst_port) == output_port:
                terminal.append(src)
            continue
        if dst not in ops:
            raise ValueError(f"protocol {name!r}: connection to unknown operation {dst!r}")
        if src == "input":
            if str(_src_port) not in inputs:
                raise ValueError(f"protocol {name!r}: unknown protocol input {_src_port!r}")
            if str(_src_port) not in conditions[dst]:
                conditions[dst].append(str(_src_port))
        else:
            if src not in ops:
                raise ValueError(f"protocol {name!r}: connection from unknown operation {src!r}")
            if src not in parents[dst]:
                parents[dst].append(src)
    if len(terminal) != 1:
        raise ValueError(f"protocol {name!r}: {len(terminal)} operations feed the output {output_port!r}")

    # Remove pass-through operations: their parents (and conditions) go to their children.
    def resolve(op: str) -> tuple[list[str], list[str]]:
        if ops[op] not in passthrough:
            return [op], []
        ps, cs = [], list(conditions[op])
        for q in parents[op]:
            p2, c2 = resolve(q)
            ps += p2
            cs += c2
        return ps, cs

    nodes = []
    for op, typ in ops.items():
        if typ in passthrough:
            continue
        ps, cs = [], list(conditions[op])
        for q in parents[op]:
            p2, c2 = resolve(q)
            ps += [p for p in p2 if p not in ps]
            cs += [c for c in c2 if c not in cs]
        nodes.append(Node(op, typ, tuple(ps), tuple(cs)))
    out, extra = resolve(terminal[0])
    if len(out) != 1 or extra:
        raise ValueError(f"protocol {name!r}: the output must come from one modelled operation")
    used = {c for n in nodes for c in n.conditions}
    missing = used - set(candidates)
    if missing:
        raise ValueError(f"protocol {name!r}: no candidate values for conditions {sorted(missing)}")
    keep = _ancestors_and_self(nodes, out[0])
    return Protocol(name, [n for n in nodes if n.id in keep], out[0], {k: v for k, v in candidates.items() if k in used})


def load_labcode(sources: Mapping[str, str | pathlib.Path] | Sequence[str | pathlib.Path],
                 candidates: Mapping[str, Mapping[str, Sequence[float]]],
                 operation_types: Mapping[str, OperationType] | Sequence[OperationType] | None = None,
                 **kwargs) -> ProtocolLibrary:
    """Build a protocol library from labcode YAML files.

    ``sources`` is a list of paths (protocol names are the file stems) or a mapping name -> path; ``candidates`` maps
    each protocol name to its table of candidate conditions (``{condition: values}``, see ``protocolucb.grid``);
    ``operation_types`` sets the Gaussian-process hyperparameters of operation types (others use the defaults).
    """
    items = sources.items() if isinstance(sources, Mapping) else [(pathlib.Path(s).stem, s) for s in sources]
    protocols = [protocol_from_labcode(path, candidates[name], name=name, **kwargs) for name, path in items]
    return ProtocolLibrary(protocols, operation_types)


def _ancestors_and_self(nodes: Sequence[Node], nid: str) -> set[str]:
    by_id = {n.id: n for n in nodes}
    seen, stack = set(), [nid]
    while stack:
        q = stack.pop()
        if q not in seen:
            seen.add(q)
            stack.extend(by_id[q].parents)
    return seen
