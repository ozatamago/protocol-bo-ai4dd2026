"""The protocolucb command end to end: mixed formats, CSV observations, --append, determinism."""
import csv
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

from protocolucb.cli import build_library, detect_format, main, read_conditions

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"


@pytest.fixture
def files(tmp_path):
    out = []
    for f in ["dna_assembly/gibson.yaml", "dna_assembly/gibson.conditions.yaml",
              "ofplang/dna_assembly.yaml", "ofplang/dna_assembly.conditions.yaml",
              "autoprotocol/od_assay.json", "autoprotocol/od_assay.conditions.yaml"]:
        shutil.copy(EX / f, tmp_path / Path(f).name)
    return [str(tmp_path / n) for n in ("gibson.yaml", "dna_assembly.yaml", "od_assay.json")]


def test_detect_format():
    assert detect_format(str(EX / "dna_assembly" / "gibson.yaml")) == "labcode"
    assert detect_format(str(EX / "ofplang" / "dna_assembly.yaml")) == "ofplang"
    assert detect_format(str(EX / "autoprotocol" / "od_assay.json")) == "autoprotocol"
    assert detect_format(str(EX / "labop" / "ludox_protocol.nt")) == "labop"
    assert detect_format("protocolsio:12345") == "protocolsio"


def test_suggest_append_and_repeat(files, tmp_path, capsys):
    lib = build_library(files, read_conditions(files, None))
    assert {p.name for p in lib.protocols} == {"gibson", "od_assay", "dna_assembly[use_gibson=True, culture=1]",
                                              "dna_assembly[use_gibson=True, culture=2]",
                                              "dna_assembly[use_gibson=False, culture=1]",
                                              "dna_assembly[use_gibson=False, culture=2]"}
    obs = tmp_path / "results.csv"
    rng = np.random.default_rng(0)
    args = files + ["-o", str(obs), "--particles", "64", "--chunk-size", "64", "--append", "--json"]
    for _ in range(3):  # suggest -> "measure" -> fill in the value
        assert main(args) == 0
        rows = list(csv.DictReader(obs.open()))
        assert rows[-1]["value"] == ""
        rows[-1]["value"] = f"{rng.normal():.4f}"
        with obs.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    capsys.readouterr()
    main(files + ["-o", str(obs), "--particles", "64", "--chunk-size", "64", "--json"])
    first = json.loads(capsys.readouterr().out)
    main(files + ["-o", str(obs), "--particles", "64", "--chunk-size", "64", "--json"])
    assert json.loads(capsys.readouterr().out) == first  # same observations and seed -> same answer
    assert first["next"]["protocol"] in {p.name for p in lib.protocols}


def test_doctor(files, capsys):
    assert main(["doctor"] + files) == 0
    out = capsys.readouterr().out
    assert "JAX backend" in out and "settings" in out


def test_intermediate_measurement_in_csv(files, tmp_path, capsys):
    obs = tmp_path / "results.csv"
    obs.write_text("protocol,insert_vector_ratio,incubation_min,voltage_kv,node,value\n"
                   "gibson,3,30,1.8,,0.42\n"
                   "gibson,3,30,1.8,electroporation,0.10\n")
    assert main(files + ["-o", str(obs), "--particles", "64", "--chunk-size", "64", "--json"]) == 0
    assert "next" in json.loads(capsys.readouterr().out)
