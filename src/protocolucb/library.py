"""Protocol libraries: operation types, protocols as typed computation graphs, and candidate conditions.

A *protocol library* is a finite set of protocols. Each protocol is a directed acyclic graph of *nodes*; every node
is an occurrence of an *operation type*. A node's input is the concatenation of its parents' outputs (in the order
of ``parents``) and of its own controlled conditions (in the order of ``conditions``). Every protocol has exactly one
terminal node, whose output is the only quantity that is observed (with noise). Every occurrence of an operation type,
in any protocol, is modelled by the same Gaussian-process operation map; this sharing is what transfers information
between protocols.

Each protocol has a finite set of *candidate conditions*: a table with one column per condition name and one row per
candidate setting. ProtocolUCB chooses among all (protocol, candidate) pairs of the library.
"""
from __future__ import annotations

import hashlib
import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class OperationType:
    """A Gaussian-process prior for one operation type (squared-exponential kernel).

    ``lengthscale`` is a scalar or one value per input dimension (parents first, then conditions).
    The defaults are those of the paper's terminal and second-layer types.
    """

    name: str
    amplitude: float = 0.7
    lengthscale: float | tuple[float, ...] = 0.5

    def lengthscales(self, dim: int) -> np.ndarray:
        ls = np.atleast_1d(np.asarray(self.lengthscale, dtype=np.float64))
        if ls.size == 1:
            return np.full(dim, float(ls[0]))
        if ls.size != dim:
            raise ValueError(f"operation type {self.name!r}: {ls.size} lengthscales for input dimension {dim}")
        return ls


@dataclass(frozen=True)
class Node:
    """One occurrence of an operation type in a protocol."""

    id: str
    type: str
    parents: tuple[str, ...] = ()
    conditions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "parents", tuple(self.parents))
        object.__setattr__(self, "conditions", tuple(self.conditions))


@dataclass
class Protocol:
    """A protocol: nodes, the terminal node ``output``, and the table of candidate conditions.

    ``output`` is the id of the terminal node, or, for several objectives, a mapping ``{objective: node id}`` (every
    protocol of a library then has the same objective names). ``candidates`` maps each condition name used by the nodes to a 1-D array; all arrays have the same length (the
    number of candidates of this protocol). A protocol without conditions needs ``n_candidates=1``.
    """

    name: str
    nodes: Sequence[Node]
    output: str | Mapping[str, str]
    candidates: Mapping[str, Sequence[float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.nodes = tuple(self.nodes)
        if isinstance(self.output, Mapping):
            self.output = dict(self.output)
        self.candidates = {k: np.asarray(v, dtype=np.float64).reshape(-1) for k, v in self.candidates.items()}
        lengths = {len(v) for v in self.candidates.values()}
        if len(lengths) > 1:
            raise ValueError(f"protocol {self.name!r}: candidate columns have different lengths {sorted(lengths)}")

    @property
    def objective_names(self) -> tuple[str, ...]:
        return tuple(self.output) if isinstance(self.output, dict) else ("y",)

    @property
    def output_nodes(self) -> tuple[str, ...]:
        """Terminal node ids, in the order of ``objective_names``."""
        return tuple(self.output.values()) if isinstance(self.output, dict) else (self.output,)

    @property
    def n_candidates(self) -> int:
        return len(next(iter(self.candidates.values()))) if self.candidates else 1

    def candidate(self, index: int) -> dict[str, float]:
        return {k: float(v[index]) for k, v in self.candidates.items()}

    def index_of(self, conditions: Mapping[str, float]) -> int:
        """Index of the candidate whose conditions equal ``conditions`` (exactly)."""
        mask = np.ones(self.n_candidates, dtype=bool)
        for k, v in conditions.items():
            if k not in self.candidates:
                raise KeyError(f"protocol {self.name!r} has no condition {k!r}")
            mask &= self.candidates[k] == float(v)
        hits = np.flatnonzero(mask)
        if hits.size != 1:
            raise ValueError(f"{hits.size} candidates of protocol {self.name!r} match {dict(conditions)}")
        return int(hits[0])


def grid(**axes: Sequence[float]) -> dict[str, np.ndarray]:
    """Candidate table of the Cartesian product of the given axes, e.g. ``grid(temperature=[30, 37], time=[1, 2])``."""
    names = list(axes)
    rows = list(itertools.product(*(np.asarray(axes[n], dtype=np.float64) for n in names)))
    return {n: np.array([r[i] for r in rows]) for i, n in enumerate(names)}


# ---------------------------------------------------------------------------- compiled form
@dataclass(frozen=True)
class Block:
    """The values of one (non-terminal) operation type at one set of input points.

    Nodes of different protocols whose inputs are identical (same type, same parent blocks, same condition values)
    share one block, so the operation map is evaluated once at those points.
    """

    type_index: int
    n_points: int  # distinct input points
    parents: tuple[int, ...]
    parent_index: np.ndarray  # (n_points, n_parents): the point of each parent block that feeds each input point
    conditions: np.ndarray  # (n_points, n_conditions)
    static: bool  # inputs do not depend on other latent values, and neither do earlier blocks of the same type


@dataclass(frozen=True)
class CompiledLibrary:
    types: tuple[OperationType, ...]
    type_input_dim: tuple[int, ...]
    hidden_types: tuple[int, ...]  # non-terminal types, in the order of their latent segments
    blocks: tuple[Block, ...]
    blocks_of_type: dict[int, tuple[int, ...]]
    segment: dict[int, tuple[int, int]]  # latent (whitened) segment [start, stop) of each hidden type
    latent_dim: int
    protocol_offsets: np.ndarray  # flat candidate index of the first candidate of each protocol
    n_candidates: int
    # terminal layer (one row per flat candidate)
    terminal_type: np.ndarray  # (n_candidates,) type index
    terminal_parent_blocks: tuple[tuple[int, ...], ...]  # per protocol
    terminal_parent_index: tuple[np.ndarray, ...]  # per protocol, (n_p, n_parents): parent block point per candidate
    terminal_conditions: tuple[np.ndarray, ...]  # per protocol, (n_p, n_terminal_conditions)
    terminal_input_dim: int  # max over terminal types
    # (protocol index, node id) -> (block, latent point of that block for every candidate), for hidden nodes
    node_points: dict = field(default_factory=dict)
    block_offsets: tuple[int, ...] = ()  # start of each block in the concatenated vector of block values
    objectives: tuple[str, ...] = ("y",)
    n_rows: int = 0  # terminal rows = protocol-condition pairs x objectives
    row_of: np.ndarray | None = None  # (n_candidates, n_objectives): terminal row of each pair and objective


class ProtocolLibrary:
    """A validated set of protocols over shared operation types."""

    def __init__(self, protocols: Sequence[Protocol], operation_types: Mapping[str, OperationType] | Sequence[OperationType] | None = None):
        self.protocols = tuple(protocols)
        if not self.protocols:
            raise ValueError("a protocol library needs at least one protocol")
        names = [p.name for p in self.protocols]
        if len(set(names)) != len(names):
            raise ValueError(f"protocol names are not unique: {names}")
        if operation_types is None:
            operation_types = {}
        if not isinstance(operation_types, Mapping):
            operation_types = {t.name: t for t in operation_types}
        used = sorted({n.type for p in self.protocols for n in p.nodes})
        self.operation_types = {t: operation_types.get(t, OperationType(t)) for t in used}
        self._validate()
        self.compiled = self._compile()

    # ------------------------------------------------------------------ queries
    @property
    def objective_names(self) -> tuple[str, ...]:
        return tuple(self.output) if isinstance(self.output, dict) else ("y",)

    @property
    def output_nodes(self) -> tuple[str, ...]:
        """Terminal node ids, in the order of ``objective_names``."""
        return tuple(self.output.values()) if isinstance(self.output, dict) else (self.output,)

    @property
    def n_candidates(self) -> int:
        return self.compiled.n_candidates

    def protocol(self, name: str) -> Protocol:
        for p in self.protocols:
            if p.name == name:
                return p
        raise KeyError(f"no protocol {name!r}")

    def protocol_index(self, name: str) -> int:
        return [p.name for p in self.protocols].index(name)

    def hidden_point(self, protocol: str, condition: int | Mapping[str, float], node: str) -> int:
        """Index, in the concatenated vector of hidden block values, of the value of ``node`` (a non-terminal node
        of ``protocol``) at ``condition``."""
        k = self.protocol_index(protocol)
        p = self.protocols[k]
        if node in p.output_nodes:
            raise ValueError(f"{node!r} is a terminal node of {protocol!r}; observe it as an output, not with node=")
        key = (k, node)
        if key not in self.compiled.node_points:
            raise KeyError(f"protocol {protocol!r} has no non-terminal node {node!r}")
        i = condition if isinstance(condition, (int, np.integer)) else p.index_of(condition)
        block, points = self.compiled.node_points[key]
        return int(self.compiled.block_offsets[block] + points[int(i)])

    @property
    def objectives(self) -> tuple[str, ...]:
        return self.compiled.objectives

    def row_index(self, protocol: str, condition: int | Mapping[str, float], objective: str | None = None) -> int:
        """Terminal row of a (protocol, candidate, objective); ``objective`` may be omitted with one objective."""
        objs = self.compiled.objectives
        if objective is None:
            if len(objs) != 1:
                raise ValueError(f"this library has objectives {list(objs)}; name one")
            objective = objs[0]
        return int(self.compiled.row_of[self.flat_index(protocol, condition), objs.index(objective)])

    def flat_index(self, protocol: str, condition: int | Mapping[str, float]) -> int:
        """Flat index of a (protocol, candidate) pair; ``condition`` is a candidate index or a dict of conditions."""
        p = self.protocol(protocol)
        i = condition if isinstance(condition, (int, np.integer)) else p.index_of(condition)
        if not 0 <= int(i) < p.n_candidates:
            raise IndexError(f"candidate {i} out of range for protocol {protocol!r} ({p.n_candidates} candidates)")
        return int(self.compiled.protocol_offsets[self.protocol_index(protocol)] + int(i))

    def unflatten(self, flat: int) -> tuple[str, int]:
        k = int(np.searchsorted(self.compiled.protocol_offsets, flat, side="right") - 1)
        return self.protocols[k].name, int(flat - self.compiled.protocol_offsets[k])

    def summary(self) -> str:
        c = self.compiled
        lines = [f"{len(self.protocols)} protocols, {c.n_candidates} protocol-condition pairs, latent dimension {c.latent_dim}"]
        for ti, t in enumerate(c.types):
            role = "hidden" if ti in c.hidden_types else "terminal"
            n = sum(c.blocks[b].n_points for b in c.blocks_of_type.get(ti, ()))
            lines.append(f"  {t.name}: {role}, input dimension {c.type_input_dim[ti]}" + (f", {n} latent points" if role == "hidden" else ""))
        return "\n".join(lines)

    # ------------------------------------------------------------------ validation
    def _validate(self) -> None:
        input_dim: dict[str, int] = {}
        terminal_types, hidden_types = set(), set()
        for p in self.protocols:
            ids = [n.id for n in p.nodes]
            if len(set(ids)) != len(ids):
                raise ValueError(f"protocol {p.name!r}: node ids are not unique")
            by_id = {n.id: n for n in p.nodes}
            outs = p.output_nodes
            for o in outs:
                if o not in by_id:
                    raise ValueError(f"protocol {p.name!r}: output node {o!r} does not exist")
            if p.objective_names != self.protocols[0].objective_names:
                raise ValueError(f"protocol {p.name!r} has objectives {list(p.objective_names)}, but "
                                 f"{self.protocols[0].name!r} has {list(self.protocols[0].objective_names)}")
            for n in p.nodes:
                for q in n.parents:
                    if q not in by_id:
                        raise ValueError(f"protocol {p.name!r}: node {n.id!r} has unknown parent {q!r}")
                for c in n.conditions:
                    if c not in p.candidates:
                        raise ValueError(f"protocol {p.name!r}: node {n.id!r} uses condition {c!r} without candidates")
                d = len(n.parents) + len(n.conditions)
                if d == 0:
                    raise ValueError(f"protocol {p.name!r}: node {n.id!r} has neither parents nor conditions")
                if input_dim.setdefault(n.type, d) != d:
                    raise ValueError(f"operation type {n.type!r} is used with input dimensions {input_dim[n.type]} and {d}")
                self.operation_types[n.type].lengthscales(d)
            _topological_order(p)  # raises on cycles
            children = {q for n in p.nodes for q in n.parents}
            for o in outs:
                if o in children:
                    raise ValueError(f"protocol {p.name!r}: the output node {o!r} feeds another node")
            reachable = set(outs).union(*(_ancestors(p, o) for o in outs))
            if reachable != set(ids):
                raise ValueError(f"protocol {p.name!r}: nodes {sorted(set(ids) - reachable)} do not lead to an output")
            terminal_types.update(by_id[o].type for o in outs)
            hidden_types.update(n.type for n in p.nodes if n.id not in outs)
        both = terminal_types & hidden_types
        if both:
            raise ValueError(f"operation types {sorted(both)} are used both as terminal and as non-terminal operations; "
                             "the terminal operation is integrated out exactly and must be a separate type")
        self._input_dim = input_dim

    # ------------------------------------------------------------------ compilation
    def _compile(self) -> CompiledLibrary:
        type_names = sorted(self.operation_types)
        tindex = {t: i for i, t in enumerate(type_names)}
        terminal_names = {self._node(p, o).type for p in self.protocols for o in p.output_nodes}
        objectives = self.protocols[0].objective_names
        hidden = tuple(tindex[t] for t in type_names if t not in terminal_names)
        blocks: list[Block] = []
        signature_to_block: dict[tuple, int] = {}
        terminal_parent_blocks, terminal_parent_index, terminal_conditions, terminal_type_rows = [], [], [], []
        all_node_points = {}
        for pk, p in enumerate(self.protocols):
            # node id -> (block, point index of that block for every candidate of p)
            node_points: dict[str, tuple[int, np.ndarray]] = {}
            term: dict[str, tuple] = {}
            for nid in _topological_order(p):
                n = self._node(p, nid)
                cond = np.stack([p.candidates[c] for c in n.conditions], axis=1) if n.conditions else np.zeros((p.n_candidates, 0))
                parents = tuple(node_points[q][0] for q in n.parents)
                pidx = np.stack([node_points[q][1] for q in n.parents], axis=1) if n.parents else np.zeros((p.n_candidates, 0), dtype=np.int64)
                if nid in p.output_nodes:
                    term[nid] = (parents, pidx, cond, tindex[n.type])
                    continue
                # distinct input points: same parent points and same condition values
                keys = np.concatenate([pidx.astype(np.float64), cond], axis=1)
                uniq, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
                order = np.argsort(first)  # keep the order of first appearance
                rank = np.empty_like(order)
                rank[order] = np.arange(len(order))
                point_of_candidate = rank[inverse.reshape(-1)]
                u_pidx = pidx[first[order]]
                u_cond = cond[first[order]]
                key = (n.type, parents, hashlib.sha1(np.ascontiguousarray(np.concatenate([u_pidx.astype(np.float64), u_cond], 1)).tobytes()).hexdigest(), u_cond.shape)
                if key not in signature_to_block:
                    ti = tindex[n.type]
                    earlier_static = all(blk.static for blk in blocks if blk.type_index == ti)
                    blocks.append(Block(ti, len(u_cond), parents, u_pidx, u_cond, static=(not parents) and earlier_static))
                    signature_to_block[key] = len(blocks) - 1
                node_points[nid] = (signature_to_block[key], point_of_candidate)
                all_node_points[(pk, nid)] = node_points[nid]
            for o in p.output_nodes:  # terminal rows: protocol by protocol, objective by objective
                parents, pidx, cond, ti = term[o]
                terminal_parent_blocks.append(parents)
                terminal_parent_index.append(pidx)
                terminal_conditions.append(cond)
                terminal_type_rows.append(np.full(p.n_candidates, ti))
        blocks_of_type = {ti: tuple(b for b, blk in enumerate(blocks) if blk.type_index == ti) for ti in hidden}
        segment, start = {}, 0
        for ti in hidden:
            n = sum(blocks[b].n_points for b in blocks_of_type[ti])
            segment[ti] = (start, start + n)
            start += n
        offsets = np.cumsum([0] + [p.n_candidates for p in self.protocols])
        terminal_type = np.concatenate(terminal_type_rows)
        n_obj = len(objectives)
        row_of = np.zeros((int(offsets[-1]), n_obj), dtype=np.int64)
        row = 0
        for k, p in enumerate(self.protocols):
            for j in range(n_obj):
                row_of[offsets[k]: offsets[k] + p.n_candidates, j] = np.arange(row, row + p.n_candidates)
                row += p.n_candidates
        type_input_dim = tuple(self._input_dim[t] for t in type_names)
        return CompiledLibrary(
            types=tuple(self.operation_types[t] for t in type_names),
            type_input_dim=type_input_dim,
            hidden_types=hidden,
            blocks=tuple(blocks),
            blocks_of_type=blocks_of_type,
            segment=segment,
            latent_dim=start,
            protocol_offsets=offsets[:-1].astype(np.int64),
            n_candidates=int(offsets[-1]),
            terminal_type=terminal_type.astype(np.int64),
            terminal_parent_blocks=tuple(terminal_parent_blocks),
            terminal_parent_index=tuple(terminal_parent_index),
            node_points=all_node_points,
            objectives=objectives,
            n_rows=int(row),
            row_of=row_of,
            block_offsets=tuple(int(x) for x in np.cumsum([0] + [b.n_points for b in blocks])[:-1]),
            terminal_conditions=tuple(terminal_conditions),
            terminal_input_dim=max(type_input_dim[tindex[t]] for t in terminal_names),
        )

    @staticmethod
    def _node(p: Protocol, nid: str) -> Node:
        return next(n for n in p.nodes if n.id == nid)


def _topological_order(p: Protocol) -> list[str]:
    by_id = {n.id: n for n in p.nodes}
    order, state = [], {}

    def visit(nid: str, path: tuple[str, ...]) -> None:
        if state.get(nid) == 2:
            return
        if state.get(nid) == 1:
            raise ValueError(f"protocol {p.name!r}: cycle through {' -> '.join(path + (nid,))}")
        state[nid] = 1
        for q in by_id[nid].parents:
            visit(q, path + (nid,))
        state[nid] = 2
        order.append(nid)

    for n in p.nodes:
        visit(n.id, ())
    return order


def _ancestors(p: Protocol, nid: str) -> set[str]:
    by_id = {n.id: n for n in p.nodes}
    seen, stack = set(), list(by_id[nid].parents)
    while stack:
        q = stack.pop()
        if q not in seen:
            seen.add(q)
            stack.extend(by_id[q].parents)
    return seen


def candidate_values(spec) -> np.ndarray:
    """Candidate values of one condition from a list, or from a continuous range discretised beforehand.

    Accepted forms: ``[1, 3, 5]``; ``{"candidates": [...]}``; ``{"range": [lo, hi], "n": 8}`` (evenly spaced,
    endpoints included); ``{"range": [lo, hi], "step": 0.5}``; add ``"scale": "log"`` for log spacing with ``n``.
    ProtocolUCB works on a finite set of candidates, so a continuous condition is optimised over this grid.
    """
    if isinstance(spec, Mapping):
        if "candidates" in spec:
            return np.asarray(spec["candidates"], dtype=np.float64)
        if "range" in spec:
            lo, hi = (float(v) for v in spec["range"])
            if "step" in spec:
                step = float(spec["step"])
                return np.round(np.arange(lo, hi + step / 2, step), 12)
            n = int(spec.get("n", 5))
            if spec.get("scale") == "log":
                return np.geomspace(lo, hi, n)
            return np.linspace(lo, hi, n)
        raise ValueError(f"cannot read candidate values from {dict(spec)}")
    return np.asarray(spec, dtype=np.float64).reshape(-1)
