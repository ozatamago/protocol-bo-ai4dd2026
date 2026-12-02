"""Protocols written in Autoprotocol (https://autoprotocol.org), the JSON format of Transcriptic/Strateos.

An Autoprotocol document has ``refs`` (containers) and an ordered list of ``instructions`` (``op`` plus parameters;
wells are written ``"<ref>/<well>"``). The mapping to a ProtocolUCB protocol is:

* every instruction is a node whose operation type is its ``op`` (or ``type_of(instruction)``), so instructions with
  the same op share one Gaussian-process operation map across protocols (an op used with different numbers of
  inputs gets one type per input dimension, ``op#d``);
* an instruction depends on the last earlier instruction that touched any of the same containers (the container
  carries the effect of earlier steps); instructions whose op is in ``passthrough_ops`` (sealing, covering) do not
  change the response and are skipped;
* the conditions are the parameters to optimise. Write them as placeholders in the JSON (``"${temperature}:celsius"``,
  ``"${volume}:microliter"``) or point at existing fields with ``parameters={"temperature":
  "instructions[5].where"}``;
* consecutive instructions with the same op where each depends only on the previous one (e.g. the hundreds of
  ``liquid_handle`` steps of a serial dilution) are merged into one node when ``merge_repeats`` is true (default);
* the measured output is the last measurement instruction (``absorbance``, ``fluorescence``, ``luminescence``, ...),
  or instruction number ``output``.

Autoprotocol documents describe one concrete run; the placeholders or ``parameters`` say which values vary.
"""
from __future__ import annotations

import json
import pathlib
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ._graph import ContainerChains, adapt_operation_types, build_protocol, split_types_by_input_dim
from .library import OperationType, Protocol, ProtocolLibrary

DEFAULT_PASSTHROUGH_OPS = frozenset({"seal", "unseal", "cover", "uncover"})
MEASUREMENT_OPS = frozenset({"absorbance", "fluorescence", "luminescence", "spectrophotometry", "measure_concentration",
                             "measure_mass", "measure_volume", "flow_analyze", "flow_cytometry", "image_plate",
                             "sanger_sequence", "illumina_sequence", "gel_separate", "gel_purify", "image"})
PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _walk(value, path=""):
    if isinstance(value, Mapping):
        for k, v in value.items():
            yield from _walk(v, f"{path}.{k}" if path else str(k))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from _walk(v, f"{path}[{i}]")
    else:
        yield path, value


def protocol_from_autoprotocol(source: str | pathlib.Path | Mapping[str, Any], candidates: Mapping[str, Sequence[float]],
                               *, name: str | None = None, parameters: Mapping[str, str] | None = None,
                               output: int | None = None, type_of: Callable[[Mapping], str] | None = None,
                               passthrough_ops: Sequence[str] = DEFAULT_PASSTHROUGH_OPS,
                               merge_repeats: bool = True) -> Protocol:
    """Read one Autoprotocol document (a JSON path or a parsed mapping)."""
    if isinstance(source, Mapping):
        doc, stem = source, "protocol"
    else:
        path = pathlib.Path(source)
        doc, stem = json.loads(path.read_text()), path.stem
    name = name or stem
    refs = set((doc.get("refs") or {}).keys())
    instructions = doc.get("instructions") or []
    if not instructions:
        raise ValueError(f"{name}: no instructions")
    by_index: dict[int, list[str]] = {}
    for cond, ref in (parameters or {}).items():
        m = re.match(r"instructions\[(\d+)\]", ref)
        if not m or int(m.group(1)) >= len(instructions):
            raise ValueError(f"{name}: parameter {cond!r} points at {ref!r}, not at a field of an instruction")
        by_index.setdefault(int(m.group(1)), []).append(cond)
    if output is None:
        meas = [i for i, ins in enumerate(instructions) if ins.get("op") in MEASUREMENT_OPS]
        if not meas:
            raise ValueError(f"{name}: no measurement instruction; give output=<instruction number>")
        output = meas[-1]
    chains, nodes = ContainerChains(), {}
    for i, ins in enumerate(instructions[: output + 1]):
        op = str(ins.get("op"))
        containers, conds = [], list(by_index.get(i, []))
        for key, v in _walk(ins):
            if isinstance(v, str):
                for c in PLACEHOLDER.findall(v):
                    if c not in conds:
                        conds.append(c)
                ref = v.split("/", 1)[0]
                if (ref in refs) and ref not in containers and (key.endswith("object") or "/" in v or v == ref):
                    containers.append(ref)
        if op in passthrough_ops and i != output:
            continue
        if op in MEASUREMENT_OPS and i != output:
            continue  # earlier measurements read the material without changing it
        nid = f"{i}:{op}"
        typ, parents = (type_of(ins) if type_of else op), chains.parents(containers)
        if merge_repeats and i != output and len(parents) == 1 and nodes[parents[0]][0] == typ:
            prev = parents[0]  # same operation repeated on the same material: one node
            nodes[prev][2].extend(c for c in conds if c not in nodes[prev][2])
            chains.touch(prev, containers)
            continue
        nodes[nid] = (typ, parents, conds)
        chains.touch(nid, containers)
    terminal = f"{output}:{instructions[output].get('op')}"
    return build_protocol(name, nodes, terminal, candidates)


def load_autoprotocol(sources: Mapping[str, Any] | Sequence[Any], candidates: Mapping[str, Mapping[str, Sequence[float]]],
                      operation_types: Mapping[str, OperationType] | Sequence[OperationType] | None = None,
                      *, parameters: Mapping[str, Mapping[str, str]] | None = None,
                      output: Mapping[str, int] | None = None, **kwargs) -> ProtocolLibrary:
    """Build a protocol library from Autoprotocol documents (paths, or a mapping name -> path or parsed document).

    ``parameters`` and ``output`` are given per protocol name; other keyword arguments apply to all documents.
    """
    items = sources.items() if isinstance(sources, Mapping) else [(pathlib.Path(s).stem, s) for s in sources]
    protocols = [protocol_from_autoprotocol(src, candidates[n], name=n, parameters=(parameters or {}).get(n),
                                            output=(output or {}).get(n), **kwargs) for n, src in items]
    protocols = split_types_by_input_dim(protocols)
    return ProtocolLibrary(protocols, adapt_operation_types(protocols, operation_types))
