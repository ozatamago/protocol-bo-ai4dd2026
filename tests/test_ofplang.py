"""Tests of the ofplang v0 loader: unrolling of composite, map, fold, branch and do_while nodes into DAGs."""
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import pytest

from protocolucb import grid, load_ofplang, protocols_from_ofplang

ROOT = Path(__file__).resolve().parents[1]


def atomic(inputs, outputs):
    port = lambda t: {"type": t, "phase": "data"}
    return {"kind": "atomic", "inputs": {k: port(t) for k, t in inputs.items()}, "outputs": {k: port(t) for k, t in outputs.items()}}


def doc(processes, main_inputs, nodes, returns):
    port = lambda t: {"type": t, "phase": "data"}
    procs = dict(processes)
    procs["main"] = {"kind": "composite", "inputs": {k: port(t) for k, t in main_inputs.items()},
                     "outputs": {"y": port("Float")}, "body": {"nodes": nodes, "returns": returns}}
    return {"spec_version": "0.0", "processes": procs, "entry": "main"}


def by_id(protocol):
    return {n.id: n for n in protocol.nodes}


def test_example_document_unrolls_branch_and_loop():
    lib = load_ofplang([ROOT / "examples" / "ofplang" / "dna_assembly.yaml"],
                       {"dna_assembly": grid(ratio=[1, 3, 5], voltage=[1.5, 1.8, 2.1])}, loop_iterations={"culture": [1, 2]})
    names = sorted(p.name for p in lib.protocols)
    assert names == ["dna_assembly[use_gibson=False, culture=1]", "dna_assembly[use_gibson=False, culture=2]",
                     "dna_assembly[use_gibson=True, culture=1]", "dna_assembly[use_gibson=True, culture=2]"]
    p = lib.protocol("dna_assembly[use_gibson=True, culture=2]")
    n = by_id(p)
    assert n["assembly.then"].type == "GibsonAssembly" and n["culture[1]"].parents == ("culture[0]",)
    assert n["electroporation"].conditions == ("voltage",) and p.output == "sequencing"


def test_fixed_bool_input_selects_one_arm():
    ps = protocols_from_ofplang(ROOT / "examples" / "ofplang" / "dna_assembly.yaml", grid(ratio=[1.0], voltage=[1.5]),
                                fixed_inputs={"use_gibson": False}, loop_iterations={"culture": 3})
    assert [p.name for p in ps] == ["dna_assembly"]
    assert "assembly.else" in by_id(ps[0]) and "culture[2]" in by_id(ps[0])


def test_result_dependent_structures_need_a_choice():
    path = ROOT / "examples" / "ofplang" / "dna_assembly.yaml"
    with pytest.raises(ValueError, match="loop_iterations"):
        protocols_from_ofplang(path, grid(ratio=[1.0], voltage=[1.5]))
    d = doc({"M": atomic({"x": "Float"}, {"v": "Float", "ok": "Bool"}), "A": atomic({"v": "Float"}, {"v": "Float"}),
             "B": atomic({"v": "Float"}, {"v": "Float"}), "R": atomic({"v": "Float"}, {"y": "Float"})},
            {"x": "Float"},
            [{"id": "m", "process": "M", "bind": {"x": {"from": "inputs.x"}}},
             {"id": "b", "kind": "branch", "condition": {"from": "m.ok"}, "args": {"v": {"from": "m.v"}},
              "then": {"process": "A"}, "else": {"process": "B"}},
             {"id": "r", "process": "R", "bind": {"v": {"from": "b.v"}}}],
            {"y": {"from": "r.y"}})
    with pytest.raises(ValueError, match="branch_arms"):
        protocols_from_ofplang(d, grid(x=[0.0, 1.0]))
    (p,) = protocols_from_ofplang(d, grid(x=[0.0, 1.0]), branch_arms={"b": False})
    assert by_id(p)["b.else"].parents == ("m",)


def test_map_and_fold_with_array_conditions():
    d = doc({"Dose": atomic({"amount": "Float"}, {"v": "Float"}),
             "Acc": atomic({"acc": "Float", "item": "Float"}, {"acc": "Float"}),
             "Read": atomic({"acc": "Float"}, {"y": "Float"})},
            {"amounts": "Array<Float>", "init": "Float"},
            [{"id": "dose", "kind": "map", "process": "Dose", "each": {"amount": {"from": "inputs.amounts"}}},
             {"id": "acc", "kind": "fold", "process": "Acc", "carry": {"acc": {"from": "inputs.init"}},
              "each": {"item": {"from": "dose.v"}}, "outputs": {"acc": {"mode": "carry"}}},
             {"id": "read", "process": "Read", "bind": {"acc": {"from": "acc.acc"}}}],
            {"y": {"from": "read.y"}})
    cand = {"amounts[0]": [0.0, 1.0], "amounts[1]": [1.0, 0.0], "amounts[2]": [0.5, 0.5], "init": [0.0, 0.0]}
    (p,) = protocols_from_ofplang(d, cand, name="mapfold")
    n = by_id(p)
    assert [n[f"dose[{i}]"].conditions for i in range(3)] == [("amounts[0]",), ("amounts[1]",), ("amounts[2]",)]
    assert n["acc[0]"].parents == ("dose[0]",) and n["acc[0]"].conditions == ("init",)
    assert n["acc[2]"].parents == ("acc[1]", "dose[2]") and p.output == "read"


def test_composite_nodes_are_inlined():
    sub = {"kind": "composite", "inputs": {"x": {"type": "Float", "phase": "data"}},
           "outputs": {"v": {"type": "Float", "phase": "data"}},
           "body": {"nodes": [{"id": "a", "process": "A", "bind": {"x": {"from": "inputs.x"}}}], "returns": {"v": {"from": "a.v"}}}}
    d = doc({"A": atomic({"x": "Float"}, {"v": "Float"}), "R": atomic({"v": "Float"}, {"y": "Float"}), "Sub": sub},
            {"x": "Float"},
            [{"id": "s", "process": "Sub", "bind": {"x": {"from": "inputs.x"}}},
             {"id": "r", "process": "R", "bind": {"v": {"from": "s.v"}}}],
            {"y": {"from": "r.y"}})
    (p,) = protocols_from_ofplang(d, grid(x=[0.0, 1.0]))
    assert by_id(p)["s/a"].conditions == ("x",) and by_id(p)["r"].parents == ("s/a",)
