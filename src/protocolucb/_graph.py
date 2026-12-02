"""Helpers shared by the protocol loaders: container chains, pruning, and building a Protocol."""
from __future__ import annotations

import re

from collections.abc import Iterable, Mapping, Sequence

from .library import Node, Protocol


class ContainerChains:
    """Dependencies through shared containers: an operation that acts on a container depends on the last earlier
    operation that acted on it (the container carries the effect of that operation)."""

    def __init__(self):
        self.last: dict[str, str] = {}

    def parents(self, containers: Iterable[str]) -> list[str]:
        out = []
        for c in containers:
            p = self.last.get(c)
            if p is not None and p not in out:
                out.append(p)
        return out

    def touch(self, node: str, containers: Iterable[str]) -> None:
        for c in containers:
            self.last[c] = node


def build_protocol(name: str, nodes: Mapping[str, tuple[str, Sequence[str], Sequence[str]]], terminal: str,
                   candidates: Mapping[str, Sequence[float]]) -> Protocol:
    """``nodes`` maps node id -> (operation type, parent ids, condition names), in execution order.

    Keeps only the nodes the terminal depends on, and removes nodes with neither parents nor conditions (their
    output is the same in every run, so they carry no information); their children simply lose that parent.
    """
    nodes = {k: (t, list(p), list(c)) for k, (t, p, c) in nodes.items()}
    keep, stack = set(), [terminal]
    while stack:
        q = stack.pop()
        if q not in keep:
            keep.add(q)
            stack.extend(nodes[q][1])
    nodes = {k: v for k, v in nodes.items() if k in keep}
    changed = True
    while changed:
        changed = False
        for k, (t, p, c) in list(nodes.items()):
            if not p and not c:
                if k == terminal:
                    raise ValueError(f"protocol {name!r}: the measured output does not depend on any condition; "
                                     "give candidates for at least one parameter")
                del nodes[k]
                for k2, (t2, p2, c2) in nodes.items():
                    if k in p2:
                        p2.remove(k)
                changed = True
    missing = {c for _, _, cs in nodes.values() for c in cs} - set(candidates)
    if missing:
        raise ValueError(f"protocol {name!r}: no candidate values for conditions {sorted(missing)}")
    used = {c for _, _, cs in nodes.values() for c in cs}
    return Protocol(name, [Node(k, t, tuple(p), tuple(c)) for k, (t, p, c) in nodes.items()], terminal,
                    {k: v for k, v in candidates.items() if k in used})


def split_types_by_input_dim(protocols: Sequence[Protocol]) -> list[Protocol]:
    """Give an operation type used with different numbers of inputs one type per input dimension.

    A Gaussian-process operation map has a fixed input dimension (parents + conditions). Protocols translated from
    other formats can use the same operation (e.g. ``liquid_handle``) with different numbers of inputs; those
    occurrences become types ``name#d`` (``d`` = input dimension), shared among occurrences with the same ``d``.
    """
    dims: dict[str, set[int]] = {}
    for p in protocols:
        for n in p.nodes:
            dims.setdefault(n.type, set()).add(len(n.parents) + len(n.conditions))
    multi = {t for t, d in dims.items() if len(d) > 1}
    terminal = {n.type for p in protocols for n in p.nodes if n.id in p.output_nodes}
    hidden = {n.type for p in protocols for n in p.nodes if n.id not in p.output_nodes}
    both = terminal & hidden  # the terminal operation is integrated out exactly and needs its own type

    def rename(n, is_output):
        t = f"{n.type}#{len(n.parents) + len(n.conditions)}" if n.type in multi else n.type
        return f"{t}@output" if (is_output and n.type in both) else t

    if not multi and not both:
        return list(protocols)
    out = []
    for p in protocols:
        nodes = [Node(n.id, rename(n, n.id in p.output_nodes), n.parents, n.conditions) for n in p.nodes]
        out.append(Protocol(p.name, nodes, p.output, p.candidates))
    return out


def adapt_operation_types(protocols: Sequence[Protocol], operation_types) -> dict:
    """Operation types for protocols renamed by ``split_types_by_input_dim``: a type given for ``name`` also applies to
    ``name#d`` (its amplitude, and its lengthscale when that is a scalar)."""
    from .library import OperationType

    given = dict(operation_types or {}) if isinstance(operation_types, Mapping) else {t.name: t for t in operation_types or []}
    out = dict(given)
    for p in protocols:
        for n in p.nodes:
            if n.type in out or ("#" not in n.type and "@" not in n.type):
                continue
            base = given.get(re.split(r"[#@]", n.type, maxsplit=1)[0])
            if base is not None:
                ls = base.lengthscale if not isinstance(base.lengthscale, (tuple, list)) else 0.5
                out[n.type] = OperationType(n.type, base.amplitude, ls)
    return out
