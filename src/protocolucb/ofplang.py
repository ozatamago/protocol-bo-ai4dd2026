"""Protocols written in ofplang v0 (Object-flow Programming Language, https://github.com/kaizu/ofplang).

A v0 document defines atomic processes (operations) and composite processes (graphs of nodes). The entry composite
process is unrolled into one or more directed acyclic graphs of atomic invocations, which become ProtocolUCB
protocols:

* every atomic process is an operation type, shared by all its invocations in all protocols;
* a node's ``state`` and ``bind`` inputs that come from other nodes make those nodes its parents; inputs that come
  from numeric inputs of the entry process make those inputs its conditions; literal values are fixed settings and
  are not modelled; Object inputs supplied from outside carry no information and are ignored;
* composite nodes are inlined;
* ``map`` and ``fold`` nodes are unrolled over their arrays (the array length must be known: a literal, or an array
  input of the entry process whose candidates are given as columns ``name[0]``, ``name[1]``, ...);
* a ``branch`` whose condition comes from a Bool input of the entry process (or a literal) is a design choice: each
  arm becomes a separate protocol of the library (so ProtocolUCB also chooses the arm), unless ``fixed_inputs`` fixes
  the input. A branch whose condition comes from a node output depends on the results and is unrolled only for the
  arm given in ``branch_arms[node path]``;
* a ``do_while`` repeats a number of times that depends on the results; it is unrolled for the iteration count(s)
  given in ``loop_iterations[node path]`` (several counts give one protocol per count);
* the terminal node is the node that produces the measured output of the entry process (``output``, by default its
  only Data output).

Node paths are the node ids joined by ``/`` through composite nodes (e.g. ``"prepare/passage"``).
If the ``ofplang`` package is installed, documents are validated first (and ``$import`` is resolved).
"""
from __future__ import annotations

import pathlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .library import Node, OperationType, Protocol, ProtocolLibrary

PRIMITIVE_DATA = {"Bool", "Int", "Float", "String"}


# ------------------------------------------------------------------------------------------------ value sources
@dataclass(frozen=True)
class Cond:  # a numeric input of the entry process (a condition optimised by ProtocolUCB)
    name: str


@dataclass(frozen=True)
class Out:  # the output of an unrolled atomic invocation
    node: str


@dataclass(frozen=True)
class Const:  # a literal or fixed value (not modelled)
    value: Any


@dataclass(frozen=True)
class Choice:  # a Bool input of the entry process used as a design choice
    name: str


@dataclass(frozen=True)
class Group:  # several sources (an array, or the inputs passed through a pass-through process)
    items: tuple


NONE = Group(())


class _NeedChoice(Exception):
    def __init__(self, key: str, options: Sequence[Any]):
        super().__init__(key)
        self.key, self.options = key, list(options)


def _flatten(src) -> list:
    if isinstance(src, Group):
        return [s for item in src.items for s in _flatten(item)]
    return [src]


# ------------------------------------------------------------------------------------------------ loading
def _load_document(source) -> tuple[dict, str]:
    if isinstance(source, Mapping):
        return dict(source), "protocol"
    path = pathlib.Path(source)
    text = path.read_text()
    try:
        import ofplang  # noqa: F401
        have_ofplang = True
    except ImportError:
        have_ofplang = False
    if have_ofplang:
        from ofplang import validate

        result = validate(str(path))
        if not result.ok:
            msgs = "; ".join(f"{d.code} {d.path}: {d.message}" for d in result.diagnostics[:10])
            raise ValueError(f"{path} is not a valid ofplang v0 document: {msgs}")
        if "$import" in text:
            from ofplang.imports import load_expanded

            return _ynode_to_python(load_expanded(path)), path.stem
    elif "$import" in text:
        raise ImportError("documents with $import need the ofplang package (pip install git+https://github.com/kaizu/ofplang)")
    import yaml

    return yaml.safe_load(text), path.stem


def _ynode_to_python(node):
    from ofplang.yamlnode import YMap, YScalar, YSeq
    import yaml

    if isinstance(node, YMap):
        return {k.text: _ynode_to_python(v) for k, v in node.entries}
    if isinstance(node, YSeq):
        return [_ynode_to_python(v) for v in node.items]
    if isinstance(node, YScalar):
        return yaml.safe_load(node.text) if not node.is_str else node.text
    raise TypeError(type(node))


# ------------------------------------------------------------------------------------------------ unrolling
class _Unroller:
    def __init__(self, doc: Mapping, candidates: Mapping[str, Sequence[float]], fixed_inputs: Mapping[str, Any],
                 passthrough: set[str], loop_iterations: Mapping[str, Any], branch_arms: Mapping[str, Any],
                 choices: Mapping[str, Any]):
        self.processes = doc.get("processes", {})
        self.types = doc.get("types", {})
        self.candidates, self.fixed = candidates, fixed_inputs
        self.passthrough, self.loops, self.arms, self.choices = passthrough, loop_iterations, branch_arms, choices
        self.nodes: dict[str, tuple[str, list, list]] = {}  # node path -> (process, parent paths, condition names)

    # ---- entry inputs
    def entry_inputs(self, proc: Mapping) -> dict[str, Any]:
        env = {}
        for name, port in (proc.get("inputs") or {}).items():
            typ = str(port.get("type", "")) if isinstance(port, Mapping) else str(port)
            if name in self.fixed:
                v = self.fixed[name]
                env[name] = Group(tuple(Const(x) for x in v)) if isinstance(v, (list, tuple)) else Const(v)
            elif typ == "Bool":
                env[name] = Choice(name)
            elif typ in ("Float", "Int"):
                env[name] = Cond(name) if name in self.candidates else None
            elif typ.startswith("Array<"):
                cols = sorted((k for k in self.candidates if re.fullmatch(rf"{re.escape(name)}\[\d+\]", k)),
                              key=lambda k: int(k[len(name) + 1:-1]))
                env[name] = Group(tuple(Cond(c) for c in cols)) if cols else None
            elif typ == "String" or self._is_object(typ):
                env[name] = NONE if self._is_object(typ) else Const(None)
            else:
                env[name] = None
        return env

    def _is_object(self, typ: str) -> bool:
        base = typ[6:-1] if typ.startswith("Array<") else typ
        t = self.types.get(base)
        return isinstance(t, Mapping) and t.get("domain") == "object"

    # ---- references
    def resolve(self, entry: Mapping, scope: Mapping[str, Any], outputs: Mapping[str, Mapping[str, Any]], where: str):
        if "value" in entry:
            v = entry["value"]
            return Group(tuple(Const(x) for x in v)) if isinstance(v, list) else Const(v)
        ref = str(entry["from"])
        head, _, port = ref.partition(".")
        if head == "inputs":
            if port not in scope:
                raise ValueError(f"{where}: unknown input {ref!r}")
            src = scope[port]
            if src is None:
                raise ValueError(f"{where}: the entry input {port!r} is used but has neither candidates nor a fixed value; "
                                 f"give candidates (or columns {port}[0], {port}[1], ... for arrays) or fixed_inputs")
            return src
        if head not in outputs:
            raise ValueError(f"{where}: unknown node {head!r} in {ref!r}")
        node_out = outputs[head]
        return node_out.get(port, node_out.get("*", NONE))

    # ---- processes
    def invoke(self, process: str, inputs: Mapping[str, Any], path: str) -> dict[str, Any]:
        """Unroll one invocation of ``process`` with resolved inputs; return its outputs (port -> source)."""
        proc = self.processes.get(process)
        if proc is None:
            raise ValueError(f"{path}: unknown process {process!r}")
        if proc.get("kind") == "composite":
            return self.composite(proc, inputs, path)
        srcs = [s for v in inputs.values() for s in _flatten(v)]
        if process in self.passthrough:
            return {"*": Group(tuple(srcs))}
        parents, conds = [], []
        for s in srcs:
            if isinstance(s, Out) and s.node not in parents:
                parents.append(s.node)
            elif isinstance(s, Cond) and s.name not in conds:
                conds.append(s.name)
        self.nodes[path] = (process, parents, conds)
        return {"*": Out(path)}

    def composite(self, proc: Mapping, scope: Mapping[str, Any], path: str) -> dict[str, Any]:
        outputs: dict[str, dict[str, Any]] = {}
        body = proc.get("body") or {}
        for node in body.get("nodes") or []:
            nid = str(node["id"])
            npath = f"{path}/{nid}" if path else nid
            outputs[nid] = self.node(node, scope, outputs, npath)
        returns = {}
        for port, entry in (body.get("returns") or {}).items():
            returns[port] = self.resolve(entry, scope, outputs, f"{path or 'entry'} returns.{port}")
        return returns

    def _bindings(self, node, sections, scope, outputs, where):
        res = {}
        for sec in sections:
            for port, entry in (node.get(sec) or {}).items():
                res[port] = self.resolve(entry, scope, outputs, f"{where}.{sec}.{port}")
        return res

    def node(self, node: Mapping, scope, outputs, path: str) -> dict[str, Any]:
        kind = node.get("kind", "call")
        if kind in ("call", None) or "kind" not in node:
            return self.invoke(str(node["process"]), self._bindings(node, ("state", "bind"), scope, outputs, path), path)
        if kind == "map":
            each = self._bindings(node, ("each",), scope, outputs, path)
            bind = self._bindings(node, ("bind", "state"), scope, outputs, path)
            n = self._length(each, path)
            collected: dict[str, list] = {}
            for i in range(n):
                out = self.invoke(str(node["process"]), {**bind, **{k: _flatten(v)[i] for k, v in each.items()}}, f"{path}[{i}]")
                for port, src in out.items():
                    collected.setdefault(port, []).append(src)
            return {port: Group(tuple(v)) for port, v in collected.items()} or {"*": NONE}
        if kind in ("fold", "do_while"):
            carry = self._bindings(node, ("carry",), scope, outputs, path)
            bind = self._bindings(node, ("bind",), scope, outputs, path)
            each = self._bindings(node, ("each",), scope, outputs, path)
            if kind == "fold":
                n = self._length(each, path) if each else 0
            else:
                n = self._choose(f"loop:{path}", self.loops.get(path), path,
                                 "do_while repeats a result-dependent number of times; give loop_iterations")
                n = int(n)
                if not 1 <= n <= int(node.get("max_iterations", {}).get("value", n)):
                    raise ValueError(f"{path}: {n} iterations outside 1..max_iterations")
            modes = {p: (m.get("mode") if isinstance(m, Mapping) else m) for p, m in (node.get("outputs") or {}).items()}
            collected: dict[str, list] = {}
            last: dict[str, Any] = {}
            for i in range(n):
                elem = {k: _flatten(v)[i] for k, v in each.items()}
                out = self.invoke(str(node["process"]), {**bind, **carry, **elem}, f"{path}[{i}]")
                for port in list(carry):
                    carry[port] = out.get(port, out.get("*", NONE))
                for port in set(out) | set(modes):
                    src = out.get(port, out.get("*", NONE))
                    collected.setdefault(port, []).append(src)
                    last[port] = src
            res: dict[str, Any] = dict(carry)
            for port, mode in modes.items():
                if mode == "collect":
                    res[port] = Group(tuple(collected.get(port, [])))
                elif mode == "last":
                    res[port] = last.get(port, NONE)
            return res
        if kind == "branch":
            cond = self.resolve(node["condition"], scope, outputs, f"{path}.condition")
            if isinstance(cond, Const):
                arm = bool(cond.value)
            elif isinstance(cond, Choice):
                arm = bool(self._choose(f"input:{cond.name}", [True, False], path, ""))
            else:
                arm = self.arms.get(path)
                if arm is None:
                    raise ValueError(f"{path}: the branch condition depends on results ({node['condition']}); "
                                     "give the arm to use in branch_arms (True for then, False for else)")
                arm = bool(arm)
            spec = node.get("then" if arm else "else")
            args = self._bindings(node, ("args",), scope, outputs, path)
            if spec is None:  # implicit identity else arm
                return {port: src for port, src in args.items()}
            return self.invoke(str(spec["process"]), args, f"{path}.{'then' if arm else 'else'}")
        raise ValueError(f"{path}: unsupported node kind {kind!r}")

    def _length(self, each: Mapping[str, Any], path: str) -> int:
        lengths = {len(_flatten(v)) for v in each.values()}
        if len(lengths) != 1:
            raise ValueError(f"{path}: each-inputs have unknown or different lengths {sorted(lengths)}")
        return lengths.pop()

    def _choose(self, key: str, options, path: str, message: str):
        if key in self.choices:
            return self.choices[key]
        if options is None:
            raise ValueError(f"{path}: {message}")
        options = list(options) if isinstance(options, (list, tuple)) else [options]
        if len(options) == 1:
            return options[0]
        raise _NeedChoice(key, options)


def protocols_from_ofplang(source, candidates: Mapping[str, Sequence[float]], *, name: str | None = None,
                           entry: str | None = None, output: str | None = None,
                           fixed_inputs: Mapping[str, Any] | None = None,
                           passthrough_processes: Sequence[str] = (),
                           loop_iterations: Mapping[str, int | Sequence[int]] | None = None,
                           branch_arms: Mapping[str, bool] | None = None) -> list[Protocol]:
    """Unroll the entry process of one ofplang v0 document into ProtocolUCB protocols (one per design choice)."""
    doc, stem = _load_document(source)
    name = name or stem
    entry = entry or doc.get("entry") or "main"
    proc = doc.get("processes", {}).get(entry)
    if proc is None or proc.get("kind") != "composite":
        raise ValueError(f"{name}: the entry process {entry!r} must be a composite process")
    outs = {p: (v.get("type") if isinstance(v, Mapping) else v) for p, v in (proc.get("outputs") or {}).items()}
    if output is None:
        data_outs = [p for p, t in outs.items() if str(t) in PRIMITIVE_DATA - {"Bool", "String"}]
        if len(data_outs) != 1:
            raise ValueError(f"{name}: the entry process has numeric outputs {data_outs}; choose one with output")
        output = data_outs[0]
    protocols, pending = [], [dict()]
    while pending:
        choices = pending.pop(0)
        u = _Unroller(doc, candidates, fixed_inputs or {}, set(passthrough_processes), loop_iterations or {},
                      branch_arms or {}, choices)
        try:
            returns = u.composite(proc, u.entry_inputs(proc), "")
        except _NeedChoice as need:
            pending.extend({**choices, need.key: opt} for opt in need.options)
            continue
        src = returns.get(output)
        flat = _flatten(src) if src is not None else []
        if len(flat) != 1 or not isinstance(flat[0], Out):
            raise ValueError(f"{name}: the output {output!r} must come from exactly one modelled operation")
        terminal = flat[0].node
        keep, stack = set(), [terminal]
        while stack:
            q = stack.pop()
            if q not in keep:
                keep.add(q)
                stack.extend(u.nodes[q][1])
        nodes = [Node(p, proc_name, tuple(parents), tuple(conds)) for p, (proc_name, parents, conds) in u.nodes.items() if p in keep]
        used = {c for n in nodes for c in n.conditions}
        label = ", ".join(f"{k.split(':', 1)[1]}={v}" for k, v in sorted(choices.items()))
        protocols.append(Protocol(f"{name}[{label}]" if label else name, nodes, terminal,
                                  {k: v for k, v in candidates.items() if k in used}))
    return protocols


def load_ofplang(sources: Mapping[str, Any] | Sequence[Any], candidates: Mapping[str, Mapping[str, Sequence[float]]],
                 operation_types: Mapping[str, OperationType] | Sequence[OperationType] | None = None,
                 **kwargs) -> ProtocolLibrary:
    """Build a protocol library from ofplang v0 documents.

    ``sources`` is a list of paths (names are the file stems) or a mapping name -> path or parsed document;
    ``candidates`` maps each name to its candidate table (``{entry input: values}``; an array input ``x`` is given as
    columns ``x[0]``, ``x[1]``, ...). A document whose entry process has design choices (Bool-selected branches,
    do_while with several iteration counts) contributes one protocol per choice, named ``name[choice=value, ...]``;
    all of them use the document's candidate table. Other keyword arguments are passed to ``protocols_from_ofplang``.
    """
    items = sources.items() if isinstance(sources, Mapping) else [(pathlib.Path(s).stem, s) for s in sources]
    protocols = []
    for name, src in items:
        protocols += protocols_from_ofplang(src, candidates[name], name=name, **kwargs)
    return ProtocolLibrary(protocols, operation_types)
