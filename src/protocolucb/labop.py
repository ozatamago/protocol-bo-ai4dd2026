"""Protocols written in LabOP (Laboratory Open Protocol language, https://bioprotocols.github.io/labop).

A LabOP protocol is a UML activity in RDF: ``CallBehaviorAction`` nodes call primitives (``Provision``,
``Transfer``, ``MeasureAbsorbance``, ...), pins carry inputs and outputs, ``ObjectFlow`` edges connect pins, and
``ControlFlow`` edges order the actions. The mapping to a ProtocolUCB protocol is:

* every action is a node whose operation type is its primitive (``type_of`` may override), so actions calling the
  same primitive share one Gaussian-process operation map across protocols (a primitive used with different numbers
  of inputs gets one type per input dimension, ``name#d``);
* an object flow from an action's output to another action's input makes the first a parent of the second; actions
  that act on the same container depend on the last earlier action (in control-flow order) that acted on it,
  because primitives such as ``Provision`` change a container without producing an output;
* bookkeeping primitives in ``passthrough_primitives`` (declaring containers, selecting wells) only pass containers
  on and are removed;
* the conditions are the values to optimise: value pins named in ``parameters={"water_volume":
  "CallBehaviorAction3.amount"}`` (action display id and pin name; ``labop_parameters`` lists them), and numeric
  protocol inputs whose names have candidates;
* the measured output is the action feeding the protocol's output parameter (``output`` may name a parameter or an
  action display id).

Reading RDF needs ``rdflib`` (``pip install -e ".[labop]"``).
"""
from __future__ import annotations

import pathlib
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ._graph import ContainerChains, adapt_operation_types, build_protocol, split_types_by_input_dim
from .library import OperationType, Protocol, ProtocolLibrary

UML = "http://bioprotocols.org/uml#"
LABOP = "http://bioprotocols.org/labop#"
OM = "http://www.ontology-of-units-of-measure.org/resource/om-2/"
DEFAULT_PASSTHROUGH_PRIMITIVES = frozenset({
    "EmptyContainer", "EmptyRack", "PlateCoordinates", "ContainerSet", "LoadContainerInRack",
    "LoadContainerOnInstrument", "LoadRackOnInstrument", "ConfigureRobot", "DuplicateCollection", "Join",
    "StockReagent", "ExcelMetadata",
})


def _graph(source):
    try:
        import rdflib
    except ImportError as e:  # pragma: no cover
        raise ImportError("reading LabOP needs rdflib: pip install rdflib (or pip install -e '.[labop]')") from e
    if isinstance(source, rdflib.Graph):
        return source, "protocol"
    path = pathlib.Path(source)
    fmt = {".nt": "nt", ".ttl": "turtle", ".jsonld": "json-ld", ".json": "json-ld", ".rdf": "xml", ".xml": "xml"}.get(path.suffix, None)
    g = rdflib.Graph()
    g.parse(str(path), format=fmt)
    return g, path.stem


def _ln(uri) -> str:
    return re.split(r"[#/]", str(uri).rstrip("/"))[-1]


class _Reader:
    def __init__(self, g, protocol_uri):
        import rdflib
        from rdflib.namespace import RDF

        self.g, self.RDF, self.U, self.L = g, RDF, rdflib.Namespace(UML), rdflib.Namespace(LABOP)
        self.p = protocol_uri
        self.nodes = list(g.objects(protocol_uri, self.U.node))
        self.actions = [n for n in self.nodes if (n, RDF.type, self.U.CallBehaviorAction) in g]
        self.pin_owner = {}
        for a in self.actions:
            for pin in list(g.objects(a, self.U.input)) + list(g.objects(a, self.U.output)):
                self.pin_owner[pin] = a
        self.obj_in: dict[Any, list] = {}
        self.ctl_out: dict[Any, list] = {}
        for e in g.objects(protocol_uri, self.U.edge):
            s, t = g.value(e, self.U.source), g.value(e, self.U.target)
            if (e, RDF.type, self.U.ObjectFlow) in g:
                self.obj_in.setdefault(t, []).append(s)
            elif (e, RDF.type, self.U.ControlFlow) in g:
                self.ctl_out.setdefault(s, []).append(t)

    def kind(self, x) -> str:
        return _ln(self.g.value(x, self.RDF.type) or "")

    def primitive(self, a) -> str:
        return _ln(self.g.value(a, self.U.behavior))

    def display_id(self, a) -> str:
        return str(self.g.value(a, rdflib_sbol("displayId")) or _ln(a))

    def pins(self, a, which="input"):
        return list(self.g.objects(a, self.U.input if which == "input" else self.U.output))

    def pin_name(self, pin) -> str:
        return str(self.g.value(pin, self.U.name) or self.g.value(pin, rdflib_sbol("name")) or _ln(pin))

    def parameter_name(self, apn) -> tuple[str, str]:
        """(name, direction) of the protocol parameter behind an ActivityParameterNode."""
        prop = self.g.value(apn, self.U.parameter)
        param = self.g.value(prop, self.U.propertyValue) or prop
        name = (self.g.value(param, self.U.name) or self.g.value(param, rdflib_sbol("name"))) if param is not None else None
        direction = self.g.value(param, self.U.direction) if param is not None else None
        return (str(name) if name is not None else _ln(apn)), (str(direction) if direction is not None else "")

    def control_order(self) -> list:
        """Actions in control-flow order (topological; ties and actions without control flows by display id)."""
        succ = {a: [t for t in self.ctl_out.get(a, [])] for a in self.nodes}
        indeg = {a: 0 for a in self.nodes}
        for a, ts in succ.items():
            for t in ts:
                if t in indeg:
                    indeg[t] += 1
        natural = lambda x: [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", _ln(x))]
        ready = sorted([a for a, d in indeg.items() if d == 0], key=natural)
        order = []
        while ready:
            a = ready.pop(0)
            order.append(a)
            for t in succ.get(a, []):
                if t in indeg:
                    indeg[t] -= 1
                    if indeg[t] == 0:
                        ready.append(t)
                        ready.sort(key=natural)
        seen = set(order)
        order += sorted([a for a in self.nodes if a not in seen], key=natural)
        return [a for a in order if a in set(self.actions)]

    def numeric_value(self, pin):
        prefix = str(pin) + "/"
        for s, o in self.g.subject_objects(rdflib_om("hasNumericalValue")):
            if str(s).startswith(prefix):
                unit = self.g.value(s, rdflib_om("hasUnit"))
                return float(o), (_ln(unit) if unit is not None else "")
        for s, o in self.g.subject_objects(self.U.integerValue):
            if str(s).startswith(prefix):
                return float(o), ""
        return None


def rdflib_sbol(local):
    import rdflib
    return rdflib.URIRef("http://sbols.org/v3#" + local)


def rdflib_om(local):
    import rdflib
    return rdflib.URIRef(OM + local)


def _protocol_uri(g, protocol, L):
    from rdflib.namespace import RDF
    import rdflib

    protos = list(g.subjects(RDF.type, rdflib.URIRef(LABOP + "Protocol")))
    if protocol is not None:
        protos = [p for p in protos if str(p) == str(protocol) or _ln(p) == str(protocol)]
    if len(protos) != 1:
        raise ValueError(f"found {len(protos)} LabOP protocols{'' if protocol is None else f' named {protocol!r}'}: "
                         f"{[str(p) for p in protos]}; choose one with protocol=")
    return protos[0]


def labop_parameters(source, protocol: str | None = None) -> list[dict[str, Any]]:
    """Numeric value pins of a LabOP protocol (candidates for ``parameters``): action, primitive, pin, value, unit."""
    g, _ = _graph(source)
    r = _Reader(g, _protocol_uri(g, protocol, None))
    out = []
    for a in r.control_order():
        for pin in r.pins(a):
            v = r.numeric_value(pin)
            if v is not None:
                out.append({"parameter": f"{r.display_id(a)}.{r.pin_name(pin)}", "primitive": r.primitive(a),
                            "value": v[0], "unit": v[1]})
    return out


def protocol_from_labop(source, candidates: Mapping[str, Sequence[float]], *, name: str | None = None,
                        protocol: str | None = None, parameters: Mapping[str, str] | None = None,
                        output: str | None = None, type_of: Callable[[str, str], str] | None = None,
                        passthrough_primitives: Sequence[str] = DEFAULT_PASSTHROUGH_PRIMITIVES) -> Protocol:
    """Read one LabOP protocol (a path to RDF, or an rdflib Graph)."""
    g, stem = _graph(source)
    puri = _protocol_uri(g, protocol, None)
    r = _Reader(g, puri)
    name = name or str(g.value(puri, rdflib_sbol("name")) or "") or _ln(puri) or stem
    passthrough = set(passthrough_primitives)
    cond_of = {}  # (display id, pin name) -> condition
    for cond, ref in (parameters or {}).items():
        aid, _, pin = ref.partition(".")
        cond_of[(aid, pin)] = cond

    def upstream(x, seen=frozenset()):
        """(data-parent actions, container roots, conditions) feeding element x."""
        if x in seen:
            return set(), set(), set()
        seen = seen | {x}
        k = r.kind(x)
        if x in r.pin_owner and k in ("OutputPin",):
            a = r.pin_owner[x]
            if r.primitive(a) in passthrough:
                parents, roots, conds = set(), set(), set()
                for pin in r.pins(a):
                    for s in r.obj_in.get(pin, []):
                        p2, r2, c2 = upstream(s, seen)
                        parents |= p2; roots |= r2; conds |= c2
                if not roots:
                    roots = {str(a)}  # a container declared here
                return parents, roots, conds
            return {a}, set(), set()
        if k == "ActivityParameterNode":
            pname, _ = r.parameter_name(x)
            if pname in candidates:
                return set(), set(), {pname}
            return set(), {f"param:{pname}"}, set()
        parents, roots, conds = set(), set(), set()
        for s in r.obj_in.get(x, []):  # fork, merge, decision nodes, pins
            p2, r2, c2 = upstream(s, seen)
            parents |= p2; roots |= r2; conds |= c2
        return parents, roots, conds

    chains, nodes, ids = ContainerChains(), {}, {}
    for a in r.control_order():
        prim = r.primitive(a)
        if prim in passthrough:
            continue
        aid = r.display_id(a)
        ids[a] = aid
        parents, roots, conds = set(), set(), []
        for pin in r.pins(a):
            c = cond_of.get((aid, r.pin_name(pin)))
            if c is not None and c not in conds:
                conds.append(c)
            for s in r.obj_in.get(pin, []):
                p2, r2, c2 = upstream(s)
                parents |= p2
                roots |= r2
                conds += [c for c in sorted(c2) if c not in conds]
        plist = [ids[p] for p in sorted(parents, key=str) if p in ids]
        plist += [p for p in chains.parents(sorted(roots)) if p not in plist]
        nodes[aid] = (type_of(prim, aid) if type_of else prim, plist, conds)
        if not prim.startswith("Measure"):
            chains.touch(aid, sorted(roots))
    terminal = None
    if output is not None and output in nodes:
        terminal = output
    else:
        outs = [n for n in r.nodes if r.kind(n) == "ActivityParameterNode" and r.parameter_name(n)[1].endswith("out")]
        if output is not None:
            outs = [n for n in outs if r.parameter_name(n)[0] == output]
        feeders = set()
        for n in outs:
            p2, _, _ = upstream(n)
            feeders |= {ids[p] for p in p2 if p in ids}
        if len(feeders) == 1:
            terminal = feeders.pop()
        else:
            meas = [k for k, v in nodes.items() if v[0].startswith("Measure")]
            if len(meas) == 1 or (meas and not feeders):
                terminal = meas[-1]
            else:
                listing = ", ".join(f"{k} ({v[0]})" for k, v in nodes.items())
                raise ValueError(f"{name}: cannot tell which action gives the measured output; give output= one of {listing}")
    return build_protocol(name, nodes, terminal, candidates)


def load_labop(sources: Mapping[str, Any] | Sequence[Any], candidates: Mapping[str, Mapping[str, Sequence[float]]],
               operation_types: Mapping[str, OperationType] | Sequence[OperationType] | None = None,
               *, parameters: Mapping[str, Mapping[str, str]] | None = None, output: Mapping[str, str] | None = None,
               protocol: Mapping[str, str] | None = None, **kwargs) -> ProtocolLibrary:
    """Build a protocol library from LabOP files (paths, or a mapping name -> path or rdflib Graph).

    ``parameters``, ``output`` and ``protocol`` (URI or display id, when a file holds several protocols) are given
    per protocol name; other keyword arguments apply to all.
    """
    items = sources.items() if isinstance(sources, Mapping) else [(pathlib.Path(s).stem, s) for s in sources]
    protocols = [protocol_from_labop(src, candidates[n], name=n, protocol=(protocol or {}).get(n),
                                     parameters=(parameters or {}).get(n), output=(output or {}).get(n), **kwargs)
                 for n, src in items]
    protocols = split_types_by_input_dim(protocols)
    return ProtocolLibrary(protocols, adapt_operation_types(protocols, operation_types))
