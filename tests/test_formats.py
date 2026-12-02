"""Tests of the Autoprotocol, LabOP, protocolucb YAML and protocols.io loaders."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import pytest

from protocolucb import grid
from protocolucb.autoprotocol import load_autoprotocol, protocol_from_autoprotocol
from protocolucb.spec import load_spec, protocol_from_spec

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"


def by_id(p):
    return {n.id: n for n in p.nodes}


def test_autoprotocol_placeholders_and_container_chain():
    p = protocol_from_autoprotocol(EX / "autoprotocol" / "od_assay.json",
                                   grid(buffer_volume=[50.0, 100.0], sample_volume=[5.0, 10.0], incubation_min=[30.0, 60.0]))
    n = by_id(p)
    assert list(n) == ["0:provision", "1:liquid_handle", "3:incubate", "5:absorbance"]  # seal/unseal passed through
    assert n["1:liquid_handle"].parents == ("0:provision",) and n["1:liquid_handle"].conditions == ("sample_volume",)
    assert n["3:incubate"].parents == ("1:liquid_handle",) and n["3:incubate"].conditions == ("incubation_min",)
    assert p.output == "5:absorbance" and n["5:absorbance"].parents == ("3:incubate",)


def test_autoprotocol_parameters_by_path():
    doc = json.loads((EX / "autoprotocol" / "od_assay.json").read_text().replace("${incubation_min}", "30"))
    lib = load_autoprotocol({"od": doc}, {"od": grid(buffer_volume=[50.0], sample_volume=[5.0, 10.0], temp=[30.0, 37.0])},
                            parameters={"od": {"temp": "instructions[3].where"}})
    assert by_id(lib.protocols[0])["3:incubate"].conditions == ("temp",)


def test_labop_example():
    pytest.importorskip("rdflib")
    from protocolucb.labop import labop_parameters, load_labop

    path = EX / "labop" / "ludox_protocol.nt"
    params = {p["parameter"] for p in labop_parameters(path)}
    assert params == {"CallBehaviorAction3.amount", "CallBehaviorAction5.amount"}
    lib = load_labop({"ludox": path}, {"ludox": grid(water=[50.0, 100.0], ludox=[50.0, 100.0])},
                     parameters={"ludox": {"water": "CallBehaviorAction3.amount", "ludox": "CallBehaviorAction5.amount"}})
    p = lib.protocols[0]
    n = by_id(p)
    assert p.output == "CallBehaviorAction7" and n["CallBehaviorAction7"].type == "MeasureAbsorbance"
    # Provision of water, then of LUDOX into the same plate, then the absorbance measurement of that plate
    assert n["CallBehaviorAction5"].parents == ("CallBehaviorAction3",)
    assert n["CallBehaviorAction7"].parents == ("CallBehaviorAction5",)


SPEC = {
    "name": "gg",
    "operations": [{"id": "mix", "type": "Mix", "conditions": ["ratio"]},
                   {"id": "label", "type": "Label"},  # no inputs: removed
                   {"id": "asm", "type": "GoldenGate", "parents": ["mix", "label"], "conditions": ["cycles"]},
                   {"id": "seq", "type": "Sequencing", "parents": ["asm"]}],
    "output": "seq",
    "conditions": {"ratio": {"unit": "", "candidates": [1, 3, 5]}, "cycles": [10, 30]},
    "operation_types": {"Mix": {"amplitude": 0.7, "lengthscale": 2.0}},
}


def test_spec_format():
    p = protocol_from_spec(SPEC)
    assert p.n_candidates == 6 and "label" not in by_id(p) and by_id(p)["asm"].parents == ("mix",)
    lib = load_spec([SPEC])
    assert {t.name: t.lengthscale for t in lib.compiled.types}["Mix"] == 2.0


RAW = {"name": "od assay", "output": "measure", "measured_quantity": "OD600", "assumptions": ["none"],
       "operations": [
           {"id": "mix", "type": "Mix", "parents": [], "conditions": ["insert_volume"], "steps": ["1"], "note": ""},
           {"id": "buffer", "type": "PrepareBuffer", "parents": [], "conditions": ["salt_mM"], "steps": ["2"], "note": ""},
           {"id": "incubate", "type": "Incubate", "parents": ["mix", "buffer"], "conditions": ["temp"], "steps": ["3"], "note": ""},
           {"id": "dilute", "type": "Dilute", "parents": ["incubate"], "conditions": [], "steps": ["4"], "note": ""},
           {"id": "measure", "type": "MeasureAbsorbance", "parents": ["dilute", "incubate"], "conditions": [], "steps": ["5"], "note": ""}],
       "conditions": [
           {"name": "insert_volume", "unit": "uL", "stated_value": "2", "candidates": [1, 2, 4], "step": "1", "reason": ""},
           {"name": "salt_mM", "unit": "mM", "stated_value": "50", "candidates": [25, 50], "step": "2", "reason": ""},
           {"name": "temp", "unit": "C", "stated_value": "37", "candidates": [30, 37, 42], "step": "3", "reason": ""}]}


class StubMessages:
    def __init__(self):
        self.calls = []

    def create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=json.dumps(RAW))])


def test_protocolsio_to_ofplang(tmp_path):
    from protocolucb.protocolsio import load_structured, protocol_text, save_ofplang, structure_protocols

    proto = {"title": "OD assay", "steps": [
        {"number": "1", "step": json.dumps({"blocks": [{"text": "Mix 2 µL insert with vector."}], "entityMap": {}})},
        {"number": "5", "step": "Measure OD600."}]}
    assert "Step 1: Mix 2 µL insert with vector." in protocol_text(proto)
    stub = StubMessages()
    structures = structure_protocols([proto, proto], client=SimpleNamespace(beta=SimpleNamespace(messages=stub)))
    assert stub.calls[0]["model"] == "claude-opus-5-5" and stub.calls[0]["output_config"]["format"]["type"] == "json_schema"
    assert "Mix" in stub.calls[1]["messages"][0]["content"]  # known types passed on to the next protocol
    doc_path, cond_path = save_ofplang(structures[0], tmp_path)  # validated with the ofplang package if installed
    assert doc_path.name == "od_assay.ofplang.yaml" and cond_path.exists()
    lib = load_structured([doc_path])
    p = lib.protocols[0]
    n = by_id(p)
    assert p.n_candidates == 18 and p.output == "measure"
    assert n["incubate"].parents == ("mix", "buffer") and n["incubate"].conditions == ("temp",)
    assert set(n["measure"].parents) == {"dilute", "incubate"}  # sample from dilute, Float result from incubate


def test_generated_ofplang_is_valid(tmp_path):
    ofplang = pytest.importorskip("ofplang")
    from protocolucb.protocolsio import save_ofplang

    doc_path, _ = save_ofplang(RAW, tmp_path, validate=False)
    result = ofplang.validate(str(doc_path))
    assert result.ok, [(d.code, d.path, d.message) for d in result.diagnostics]


def test_protocolsio_to_spec(tmp_path):
    from protocolucb.protocolsio import save_spec

    lib = load_spec([save_spec(RAW, tmp_path / "od.yaml")])
    assert by_id(lib.protocols[0])["measure"].type == "MeasureAbsorbance"


def test_continuous_ranges_are_discretised():
    from protocolucb import candidate_values

    assert list(candidate_values({"range": [30, 42], "n": 4})) == [30.0, 34.0, 38.0, 42.0]
    assert list(candidate_values({"range": [0, 1], "step": 0.25})) == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert candidate_values({"range": [1, 100], "n": 3, "scale": "log"})[1] == pytest.approx(10.0)
    spec = dict(SPEC, conditions={"ratio": {"range": [1, 5], "n": 3}, "cycles": {"range": [10, 50], "step": 20}})
    assert protocol_from_spec(spec).n_candidates == 9


def test_repeat_unrolls_a_loop():
    spec = dict(SPEC, operations=[{"id": "mix", "type": "Mix", "conditions": ["ratio"]},
                                  {"id": "passage", "type": "Passage", "parents": ["mix"], "repeat": 3},
                                  {"id": "seq", "type": "Sequencing", "parents": ["passage"]}])
    n = by_id(protocol_from_spec(spec))
    assert n["passage[3]"].parents == ("passage[2]",) and n["seq"].parents == ("passage[3]",)
