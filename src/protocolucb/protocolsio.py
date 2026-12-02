"""Protocols from protocols.io (https://www.protocols.io), structured with Claude.

protocols.io protocols are written for people: numbered steps of text with amounts, durations and temperatures.
This module turns them into ofplang v0 documents (https://github.com/kaizu/ofplang) in three steps:

1. ``fetch_protocol`` downloads a protocol and its steps through the protocols.io API (an access token is needed;
   https://www.protocols.io/developers), or ``read_protocol`` reads a JSON file saved from the API;
2. ``structure_protocol`` asks Claude (structured JSON output) to identify the operations, which operations take
   the material or result of which, the numeric parameters that can be tuned (with candidate values around the
   stated ones), and the measured output. Operation types already used by other protocols can be passed as
   ``known_types`` so that the same operation gets the same type, which is what lets ProtocolUCB share information
   between protocols;
3. ``save_ofplang`` builds an ofplang v0 document from that structure deterministically (atomic processes for the
   operation types, a composite ``main`` process wiring them, numeric entry inputs for the conditions), validates it
   with the ``ofplang`` package when installed, and writes ``<name>.ofplang.yaml`` and ``<name>.conditions.yaml``
   (candidate values, units, sources and the model's assumptions, which ofplang has no place for).

**Review and edit both files** before optimising: the structure is a proposal from a language model. Then
``load_structured`` (or ``protocolucb.load_ofplang`` with the candidates) builds the protocol library. The ofplang
documents can also be shared and edited as ordinary ofplang. (``to_spec``/``save_spec`` write the shorter
protocolucb YAML format instead.)

Calling Claude needs the ``anthropic`` package (``pip install -e ".[llm]"``) and Claude API credentials
(``ANTHROPIC_API_KEY`` or ``ant auth login``).
"""
from __future__ import annotations

import json
import pathlib
import urllib.request
from collections.abc import Mapping, Sequence
from typing import Any

MODEL = "claude-opus-5-5"
API = "https://www.protocols.io/api/v4/protocols/{id}"

SYSTEM = """You convert laboratory protocols written for people into a structured description used by a Bayesian \
optimization method (ProtocolUCB). ProtocolUCB models every operation type with one shared model across all \
protocols of a library, follows the flow of material and results between operations, and tunes numeric conditions \
to maximize one measured output.

Rules:
- Operations: one entry per laboratory operation that changes or measures material (mixing, transfer, incubation, \
centrifugation, purification, transformation, culture, measurement, ...). Skip pure bookkeeping (labelling, \
preparing a rack, waiting without conditions, discarding waste). Merge consecutive repetitions of the same operation \
on the same material into one operation.
- Types: a short, generic CamelCase name for the kind of operation (e.g. Mix, Incubate, Centrifuge, Electroporate, \
Culture, MeasureAbsorbance), so that the same operation in different protocols gets the same type. Reuse a name from \
the known types whenever it fits.
- Parents: the earlier operations whose material or result this operation directly takes.
- Conditions: numeric parameters stated in the text that a scientist could reasonably vary (volumes, \
concentrations, temperatures, durations, speeds, voltages, ratios). Give each a snake_case name, its unit, the \
stated value, and 3 to 5 candidate values around it within a range that is physically sensible for that step. \
Attach each condition to the operation it belongs to. Do not invent parameters that the text does not mention.
- Output: the operation whose result is measured (usually the last measurement). If the protocol has no \
measurement, choose the operation that produces the final product and say so in the assumptions.
- Use the step numbers of the source. Record every judgement you were unsure about in assumptions."""

SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "operations": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "id": {"type": "string"}, "type": {"type": "string"},
                "parents": {"type": "array", "items": {"type": "string"}},
                "conditions": {"type": "array", "items": {"type": "string"}},
                "steps": {"type": "array", "items": {"type": "string"}},
                "note": {"type": "string"},
            },
            "required": ["id", "type", "parents", "conditions", "steps", "note"], "additionalProperties": False}},
        "output": {"type": "string"},
        "measured_quantity": {"type": "string"},
        "conditions": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string"}, "unit": {"type": "string"}, "stated_value": {"type": "string"},
                "candidates": {"type": "array", "items": {"type": "number"}},
                "step": {"type": "string"}, "reason": {"type": "string"},
            },
            "required": ["name", "unit", "stated_value", "candidates", "step", "reason"], "additionalProperties": False}},
        "assumptions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["name", "operations", "output", "measured_quantity", "conditions", "assumptions"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------------------------- reading protocols
def fetch_protocol(protocol_id: str | int, token: str) -> dict:
    """Download a protocol with its steps (protocols.io API v4; step text as Markdown)."""
    def get(url):
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())

    base = API.format(id=protocol_id)
    proto = get(base + "?content_format=markdown")
    proto = proto.get("payload", proto)
    if not proto.get("steps"):
        steps = get(base + "/steps?content_format=markdown")
        proto["steps"] = steps.get("payload", steps)
    return proto


def read_protocol(path: str | pathlib.Path) -> dict:
    """Read a protocol saved from the protocols.io API (JSON)."""
    data = json.loads(pathlib.Path(path).read_text())
    return data.get("payload", data) if isinstance(data, Mapping) else data


def _draft_text(value) -> str:
    """Plain text of a step: Draft.js JSON (the API default), Markdown or HTML."""
    if isinstance(value, Mapping):
        draft = value
    else:
        try:
            draft = json.loads(value)
        except (TypeError, ValueError):
            return str(value or "")
    if isinstance(draft, Mapping) and "blocks" in draft:
        return "\n".join(b.get("text", "") for b in draft["blocks"])
    return str(value)


def protocol_text(protocol: Mapping[str, Any]) -> str:
    """The protocol as numbered plain text (title, description, materials, steps with sections and cases)."""
    lines = [f"Title: {protocol.get('title', '')}"]
    for key in ("description", "before_start", "materials_text"):
        if protocol.get(key):
            lines.append(f"{key.replace('_', ' ').capitalize()}: {_draft_text(protocol[key])}")
    for i, s in enumerate(protocol.get("steps") or [], start=1):
        number = s.get("number") or str(i)
        section = f" [{s['section']}]" if s.get("section") else ""
        lines.append(f"Step {number}{section}: {_draft_text(s.get('step', ''))}")
        for c in s.get("cases") or []:
            lines.append(f"  Case {c.get('title', '')}: {_draft_text(c.get('description', ''))}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------- structuring
def structure_protocol(protocol: Mapping[str, Any] | str, *, known_types: Sequence[str] = (), client=None,
                       model: str = MODEL, effort: str = "high") -> dict:
    """Ask Claude to structure a protocol (protocols.io JSON or plain text). Returns the structure (operations with
    types, parents, conditions and source steps; conditions with units, stated values and candidates; the output;
    assumptions), to be written with ``save_ofplang`` (or ``save_spec``)."""
    if client is None:
        import anthropic

        client = anthropic.Anthropic()
    text = protocol if isinstance(protocol, str) else protocol_text(protocol)
    known = ", ".join(sorted(set(known_types))) or "(none yet)"
    response = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        system=SYSTEM,
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": f"Known operation types: {known}\n\nProtocol:\n{text}"}],
    )
    if response.stop_reason == "refusal":
        raise RuntimeError(f"Claude declined to structure this protocol: {getattr(response, 'stop_details', None)}")
    if response.stop_reason == "max_tokens":
        raise RuntimeError("the structured protocol was cut off (max_tokens); split the protocol and try again")
    return json.loads(next(b.text for b in response.content if b.type == "text"))


def to_spec(raw: Mapping[str, Any]) -> dict:
    """Convert the model's JSON into the protocolucb YAML layout."""
    ops = []
    for op in raw["operations"]:
        entry = {"id": op["id"], "type": op["type"]}
        if op.get("parents"):
            entry["parents"] = list(op["parents"])
        if op.get("conditions"):
            entry["conditions"] = list(op["conditions"])
        entry["source_steps"] = list(op.get("steps") or [])
        if op.get("note"):
            entry["note"] = op["note"]
        ops.append(entry)
    conds = {}
    for c in raw.get("conditions") or []:
        conds[c["name"]] = {"unit": c.get("unit", ""), "stated_value": c.get("stated_value", ""),
                            "candidates": [float(v) for v in c.get("candidates") or []],
                            "source_step": c.get("step", ""), "reason": c.get("reason", "")}
    return {"name": raw.get("name") or "protocol", "operations": ops, "output": raw["output"],
            "measured_quantity": raw.get("measured_quantity", ""), "conditions": conds,
            "assumptions": list(raw.get("assumptions") or []),
            "review": "Generated by an LLM from a protocols.io protocol: check operation types, parents, conditions "
                      "and candidates before use."}


def structure_protocols(protocols: Sequence[Mapping[str, Any] | str], **kwargs) -> list[dict]:
    """Structure several protocols in turn, passing the operation types found so far as ``known_types`` so that the
    same operation gets the same type in every protocol."""
    known = list(kwargs.pop("known_types", ()))
    specs = []
    for p in protocols:
        structure = structure_protocol(p, known_types=known, **kwargs)
        known += [op["type"] for op in structure["operations"] if op["type"] not in known]
        specs.append(structure)
    return specs


def save_spec(structure: Mapping[str, Any], path: str | pathlib.Path) -> pathlib.Path:
    """Write a structure in the protocolucb YAML format (``protocolucb.load_spec`` reads it)."""
    import yaml

    spec = to_spec(structure) if "review" not in structure else structure
    path = pathlib.Path(path)
    path.write_text("# Review before use: generated by an LLM (see 'review' and 'assumptions').\n"
                    + yaml.safe_dump(dict(spec), sort_keys=False, allow_unicode=True))
    return path


# ---------------------------------------------------------------------------------------------- ofplang v0 output
def _ident(name: str) -> str:
    """An ofplang identifier: letters, digits and underscores, not starting with a digit."""
    import re

    out = re.sub(r"[^A-Za-z0-9_]", "_", str(name)).strip("_") or "x"
    return out if not out[0].isdigit() else f"_{out}"


def to_ofplang(structure: Mapping[str, Any]) -> tuple[dict, dict]:
    """Build an ofplang v0 document and its conditions file from a structure (``structure_protocol``).

    Every operation type becomes an atomic process; material passes as a ``Sample`` object (created by operations
    without parents, consumed and re-created by operations that combine several, passed on otherwise); an operation
    whose result is used by several later operations passes its sample to the first and a Float ``result`` to the
    others. Conditions are Float inputs of ``main``; the output operation also returns the measured Float ``measurement``.
    """
    ops = [dict(op) for op in structure["operations"]]
    ids = {op["id"]: _ident(op["id"]) for op in ops}
    output = structure["output"]
    children: dict[str, list[str]] = {op["id"]: [] for op in ops}
    for op in ops:
        for q in op.get("parents") or []:
            children[q].append(op["id"])
    # the edge from parent q to child c carries q's sample if c is q's first child, else q's Float result
    obj_edge = {(q, cs[0]) for q, cs in children.items() if cs}
    processes, signature, port_names = {}, {}, {}
    for op in ops:
        typ = _ident(op["type"])
        parents = list(op.get("parents") or [])
        obj_in = [q for q in parents if (q, op["id"]) in obj_edge]
        data_in = [q for q in parents if (q, op["id"]) not in obj_edge]
        sig = (len(obj_in), len(data_in), len(op.get("conditions") or []), op["id"] == output,
               len(children[op["id"]]) > 1)
        if typ in signature and signature[typ] != sig:
            typ = f"{typ}_{len(parents)}in{len(op.get('conditions') or [])}c"  # same kind, other arity
        signature.setdefault(typ, sig)
        op["_process"], op["_obj_in"], op["_data_in"] = typ, obj_in, data_in
        if typ in processes:
            continue
        inputs = {f"sample{i + 1}" if len(obj_in) > 1 else "sample": {"type": "Sample", "phase": "data"} for i in range(len(obj_in))}
        inputs.update({f"result{i + 1}": {"type": "Float", "phase": "data"} for i in range(len(data_in))})
        port_names[typ] = [_ident(c) for c in op.get("conditions") or []]  # named after the first use
        inputs.update({nm: {"type": "Float", "phase": "data"} for nm in port_names[typ]})
        outputs = {"sample": {"type": "Sample", "phase": "data"}}
        if len(children[op["id"]]) > 1:
            outputs["result"] = {"type": "Float", "phase": "data"}
        if op["id"] == output:
            outputs["measurement"] = {"type": "Float", "phase": "data"}
        if len(obj_in) == 1:
            objects = {"map": {"outputs.sample": "inputs.sample"}}
        else:
            objects = {"create": ["outputs.sample"]}
            if obj_in:
                objects["consume"] = [f"inputs.sample{i + 1}" for i in range(len(obj_in))]
        processes[typ] = {"kind": "atomic", "inputs": inputs, "outputs": outputs, "objects": objects}
    cond_names = {c["name"]: _ident(c["name"]) for c in structure.get("conditions") or []}
    nodes = []
    for op in ops:
        node = {"id": ids[op["id"]], "process": op["_process"]}
        obj_in, data_in = op["_obj_in"], op["_data_in"]
        if obj_in:
            node["state"] = {(f"sample{i + 1}" if len(obj_in) > 1 else "sample"): {"from": f"{ids[q]}.sample"} for i, q in enumerate(obj_in)}
        bind = {f"result{i + 1}": {"from": f"{ids[q]}.result"} for i, q in enumerate(data_in)}
        bind.update({port_names[op["_process"]][i]: {"from": f"inputs.{cond_names.get(c, _ident(c))}"}
                     for i, c in enumerate(op.get("conditions") or [])})
        if bind:
            node["bind"] = bind
        nodes.append(node)
    main_inputs = {cond_names[c]: {"type": "Float", "phase": "data"} for c in cond_names}
    doc = {
        "spec_version": "0.0",
        "types": {"Sample": {"domain": "object"}},
        "processes": {**processes, "main": {
            "kind": "composite", "inputs": main_inputs,
            "outputs": {"measurement": {"type": "Float", "phase": "data"}, "sample": {"type": "Sample", "phase": "data"}},
            "body": {"nodes": nodes, "returns": {"measurement": {"from": f"{ids[output]}.measurement"},
                                                 "sample": {"from": f"{ids[output]}.sample"}}}}},
        "entry": "main",
    }
    conditions = {
        "protocol": structure.get("name") or "protocol",
        "measured_quantity": structure.get("measured_quantity", ""),
        "conditions": {cond_names[c["name"]]: {"candidates": [float(v) for v in c.get("candidates") or []],
                                               "unit": c.get("unit", ""), "stated_value": c.get("stated_value", ""),
                                               "source_step": c.get("step", ""), "reason": c.get("reason", "")}
                       for c in structure.get("conditions") or []},
        "operations": {ids[op["id"]]: {"process": op["_process"], "type": op["type"],
                                       "source_steps": list(op.get("steps") or []), "note": op.get("note", "")}
                       for op in ops},
        "assumptions": list(structure.get("assumptions") or []),
        "review": "Generated by an LLM from a protocols.io protocol: check the ofplang document (operation types, "
                  "connections) and these candidates before use.",
    }
    return doc, conditions


def save_ofplang(structure: Mapping[str, Any], directory: str | pathlib.Path, *, validate: bool = True) -> tuple[pathlib.Path, pathlib.Path]:
    """Write ``<name>.ofplang.yaml`` and ``<name>.conditions.yaml``; validate the document with ``ofplang`` if
    installed (raises on errors)."""
    import yaml

    doc, conditions = to_ofplang(structure)
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = _ident(conditions["protocol"])
    doc_path = directory / f"{name}.ofplang.yaml"
    doc_path.write_text(f"# ofplang v0 document generated by protocolucb from a protocols.io protocol ({conditions['protocol']}).\n"
                        "# Review before use; candidate values and the model's notes are in "
                        f"{name}.conditions.yaml.\n" + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    cond_path = directory / f"{name}.conditions.yaml"
    cond_path.write_text("# Review before use: generated by an LLM.\n" + yaml.safe_dump(conditions, sort_keys=False, allow_unicode=True))
    if validate:
        try:
            from ofplang import validate as ofplang_validate
        except ImportError:
            ofplang_validate = None
        if ofplang_validate is not None:
            result = ofplang_validate(str(doc_path))
            if not result.ok:
                msgs = "; ".join(f"{d.code} {d.path}: {d.message}" for d in result.diagnostics[:10])
                raise ValueError(f"generated document {doc_path} is not valid ofplang v0: {msgs}")
    return doc_path, cond_path


def read_candidates(conditions_path: str | pathlib.Path) -> dict[str, list[float]]:
    """Candidate table (grid of the candidate values) from a ``<name>.conditions.yaml`` file."""
    import yaml
    from .library import candidate_values, grid

    data = yaml.safe_load(pathlib.Path(conditions_path).read_text())
    return grid(**{k: candidate_values(v) for k, v in (data.get("conditions") or {}).items()})


def load_structured(doc_paths: Sequence[str | pathlib.Path], operation_types=None, **kwargs):
    """Protocol library from ofplang documents written by ``save_ofplang`` (each with its conditions file)."""
    from .ofplang import load_ofplang

    items, candidates = {}, {}
    for p in doc_paths:
        p = pathlib.Path(p)
        name = p.name.removesuffix(".ofplang.yaml")
        items[name] = p
        candidates[name] = read_candidates(p.with_name(f"{name}.conditions.yaml"))
    return load_ofplang(items, candidates, operation_types, **kwargs)
