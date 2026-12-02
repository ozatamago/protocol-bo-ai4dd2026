"""The ``protocolucb`` command: the next experiment for your protocols, in one command.

    protocolucb golden_gate.yaml gibson.ofplang.yaml ludox.nt od_assay.json --observations results.csv

1. Each file is read in its own format, detected from its extension and content: labcode / ofplang-proto YAML,
   ofplang v0, LabOP (RDF), Autoprotocol (JSON), protocolucb YAML; ``protocolsio:<id>`` fetches a protocols.io
   protocol and structures it with Claude into an ofplang v0 document (saved under ``structured/`` for review).
2. The candidate conditions of each protocol come from ``<file>.conditions.yaml`` next to it (or ``--conditions``,
   a file with one entry per protocol). An entry lists candidate values per condition, and for LabOP and
   Autoprotocol which values are the conditions (``parameters``) and which step is measured (``output``)::

       conditions: {temp: [30, 37, 42], time: {range: [10, 120], n: 6}}   # every combination is a candidate;
                                                                          # ranges are discretised (n points or step)
       parameters: {temp: CallBehaviorAction9.temperature, time: CallBehaviorAction9.duration}
       output: CallBehaviorAction10

3. Observations are rows of a CSV file: ``protocol``, one column per condition, and ``value`` (the measured
   response); an optional ``node`` column marks a measurement of an intermediate operation (by node id) instead of
   the final output, which also informs the shared operation models. The posterior is recomputed from all rows with a fixed seed on every call, so the same file always
   gives the same answer, on any computer.
4. The settings (particles, chunk size, CPU threads) are chosen for this computer (``protocolucb doctor`` shows
   them; the policy is provisional); ``--particles`` and ``--chunk-size`` override them.

The command prints the next experiment (protocol and conditions) and the current recommendation, and with
``--append`` writes the next experiment as a row with an empty ``value`` to the CSV file, ready to be filled in.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
from collections.abc import Mapping
from typing import Any

from .resources import limit_cpu_threads


# ------------------------------------------------------------------------------------------------- formats
def detect_format(path: str) -> str:
    if path.startswith("protocolsio:"):
        return "protocolsio"
    p = pathlib.Path(path)
    suffix = p.suffix.lower()
    if suffix in (".nt", ".ttl", ".jsonld", ".rdf", ".owl"):
        return "labop"
    if suffix == ".json":
        data = json.loads(p.read_text())
        if isinstance(data, Mapping) and "instructions" in data:
            return "autoprotocol"
        if isinstance(data, Mapping) and "@context" in data:
            return "labop"
        raise ValueError(f"{path}: JSON that is neither Autoprotocol nor LabOP JSON-LD")
    if suffix in (".yaml", ".yml"):
        import yaml

        data = yaml.safe_load(p.read_text())
        if isinstance(data, Mapping) and "processes" in data:
            return "ofplang"
        if isinstance(data, Mapping) and "connections" in data:
            return "labcode"
        if isinstance(data, Mapping) and "operations" in data and "output" in data:
            return "spec"
        raise ValueError(f"{path}: YAML in an unknown format (expected ofplang v0, labcode or protocolucb YAML)")
    raise ValueError(f"{path}: unknown file type {suffix!r}")


def protocol_name(path: str) -> str:
    if path.startswith("protocolsio:"):
        return path.split(":", 1)[1]
    name = pathlib.Path(path).name
    for suffix in (".ofplang.yaml", ".conditions.yaml", ".yaml", ".yml", ".json", ".jsonld", ".nt", ".ttl", ".rdf", ".owl"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return pathlib.Path(path).stem


def _candidates(entry: Mapping[str, Any]) -> dict:
    from .library import candidate_values, grid

    columns = {name: list(candidate_values(value)) for name, value in (entry.get("conditions") or {}).items()}
    return columns if entry.get("candidate_table") else grid(**columns)


def read_conditions(paths: list[str], conditions_file: str | None) -> dict[str, dict]:
    import yaml

    shared = yaml.safe_load(pathlib.Path(conditions_file).read_text()) if conditions_file else {}
    out = {}
    for path in paths:
        name = protocol_name(path)
        if name in (shared or {}):
            out[name] = shared[name]
            continue
        side = pathlib.Path(path).with_name(f"{name}.conditions.yaml") if not path.startswith("protocolsio:") else None
        if side is not None and side.exists():
            out[name] = yaml.safe_load(side.read_text())
        else:
            out[name] = {}
    return out


def build_library(paths: list[str], conditions: dict[str, dict], *, structured_dir: str = "structured"):
    """One protocol library from files in any supported format (every protocol keeps its own name)."""
    from ._graph import adapt_operation_types, split_types_by_input_dim
    from .autoprotocol import protocol_from_autoprotocol
    from .labcode import protocol_from_labcode
    from .labop import protocol_from_labop
    from .library import ProtocolLibrary
    from .ofplang import protocols_from_ofplang
    from .spec import protocol_from_spec, spec_operation_types

    protocols, types = [], {}
    for path in paths:
        fmt, name = detect_format(path), protocol_name(path)
        entry = conditions.get(name) or {}
        if fmt == "protocolsio":
            path, entry = _structure_protocolsio(name, structured_dir)
            fmt = "ofplang"
        if fmt == "spec":
            cand = _candidates(entry) if entry.get("conditions") else None
            protocols.append(protocol_from_spec(path, cand, name=name))
            types.update(spec_operation_types([path]))
            continue
        cand = _candidates(entry)
        if fmt == "labcode":
            protocols.append(protocol_from_labcode(path, cand, name=name))
        elif fmt == "ofplang":
            protocols += protocols_from_ofplang(path, cand, name=name, loop_iterations=entry.get("loop_iterations"),
                                                branch_arms=entry.get("branch_arms"),
                                                fixed_inputs=entry.get("fixed_inputs"))
        elif fmt == "labop":
            protocols.append(protocol_from_labop(path, cand, name=name, parameters=entry.get("parameters"),
                                                 output=entry.get("output"), protocol=entry.get("protocol")))
        elif fmt == "autoprotocol":
            protocols.append(protocol_from_autoprotocol(path, cand, name=name, parameters=entry.get("parameters"),
                                                        output=entry.get("output")))
    protocols = split_types_by_input_dim(protocols)
    return ProtocolLibrary(protocols, adapt_operation_types(protocols, types))


def _structure_protocolsio(pid: str, directory: str):
    import os
    import yaml

    from .protocolsio import fetch_protocol, save_ofplang, structure_protocol

    target = pathlib.Path(directory)
    existing = sorted(target.glob(f"{pid}*.ofplang.yaml")) if target.exists() else []
    if existing:
        doc = existing[0]
    else:
        token = os.environ.get("PROTOCOLS_IO_TOKEN")
        if not token:
            raise SystemExit("protocolsio:<id> needs a protocols.io access token in PROTOCOLS_IO_TOKEN")
        structure = structure_protocol(fetch_protocol(pid, token))
        structure["name"] = f"{pid}_{structure.get('name', 'protocol')}"
        doc, _ = save_ofplang(structure, target)
        print(f"structured protocols.io {pid} -> {doc} (review it and {doc.name.replace('.ofplang', '.conditions')})",
              file=sys.stderr)
    cond = doc.with_name(doc.name.replace(".ofplang.yaml", ".conditions.yaml"))
    return str(doc), yaml.safe_load(cond.read_text())


# ------------------------------------------------------------------------------------------------- observations
def read_observations(path: str, library) -> list[tuple[str, int, float, str | None]]:
    """Rows ``protocol, <conditions...>, value[, node]`` -> (protocol, candidate index, value, node); rows without a
    value are skipped (planned experiments). A non-empty ``node`` marks a measurement of that intermediate operation
    instead of the final output."""
    p = pathlib.Path(path)
    if not p.exists():
        return []
    names = {pr.name: pr for pr in library.protocols}
    out = []
    with p.open(newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f), start=2):
            value = (row.get("value") or "").strip()
            if not value:
                continue
            name = (row.get("protocol") or "").strip()
            if name not in names:
                raise SystemExit(f"{path}:{i}: unknown protocol {name!r} (known: {sorted(names)})")
            pr = names[name]
            if (row.get("index") or "").strip():
                idx = int(row["index"])
            else:
                idx = _match(pr, row, f"{path}:{i}")
            node = (row.get("node") or "").strip() or None
            out.append((name, idx, float(value), node))
    return out


def _match(pr, row, where) -> int:
    import numpy as np

    mask = np.ones(pr.n_candidates, dtype=bool)
    for c, values in pr.candidates.items():
        if c not in row or not str(row[c]).strip():
            raise SystemExit(f"{where}: missing condition {c!r} for protocol {pr.name!r}")
        mask &= np.isclose(values, float(row[c]), rtol=1e-9, atol=1e-12)
    hits = np.flatnonzero(mask)
    if hits.size != 1:
        raise SystemExit(f"{where}: the conditions do not match exactly one candidate of {pr.name!r}")
    return int(hits[0])


def append_row(path: str, library, suggestion) -> None:
    p = pathlib.Path(path)
    conds = sorted({c for pr in library.protocols for c in pr.candidates})
    fields = ["protocol"] + conds + ["value"]
    rows = []
    if p.exists():
        with p.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = list(reader.fieldnames or []) + [c for c in fields if c not in (reader.fieldnames or [])]
            rows = list(reader)
    rows.append({"protocol": suggestion.protocol, **{k: _fmt(v) for k, v in suggestion.conditions.items()}, "value": ""})
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else repr(float(v))


# ------------------------------------------------------------------------------------------------- commands
def cmd_doctor(args) -> int:
    from .resources import choose_settings, describe

    m = describe()
    print(f"system      {m.system}, {m.cpu_cores} CPU cores, {m.memory_gb} GB memory")
    print(f"JAX backend {m.backend}: {', '.join(m.devices)}")
    if any(m.device_memory_gb):
        print(f"device mem  {m.device_memory_gb} GB")
    if m.backend == "cpu":
        print("hint        no GPU in use; with an NVIDIA GPU install the CUDA build: pip install -e '.[cuda]'")
    if args.files:
        conditions = read_conditions(args.files, args.conditions)
        library = build_library(args.files, conditions)
        print(library.summary())
        print("settings    " + choose_settings(library, machine=m).reason)
    return 0


def cmd_suggest(args) -> int:
    import numpy as np

    from .optimizer import ProtocolUCB
    from .resources import choose_settings

    conditions = read_conditions(args.files, args.conditions)
    library = build_library(args.files, conditions, structured_dir=args.structured_dir)
    data = read_observations(args.observations, library) if args.observations else []
    s = choose_settings(library, n_observations=max(len(data), 8))
    particles = args.particles or s.n_particles
    chunk = args.chunk_size or min(s.chunk_size, particles)
    opt = ProtocolUCB(library, noise_std=args.noise_std, n_particles=particles, chunk_size=chunk, seed=args.seed,
                      intermediate_noise_std=args.intermediate_noise_std)
    for name, idx, y, node in data:  # sequential updates, as in the paper
        opt.observe(name, idx, y, node=node)
    print(f"{len(library.protocols)} protocols, {library.n_candidates} protocol-condition pairs, "
          f"{len(data)} observations; {particles} particles", file=sys.stderr)
    nxt = opt.suggest(args.protocol or None)
    best = opt.recommend()
    if args.json:
        print(json.dumps({"next": nxt.__dict__, "recommendation": best.__dict__}, indent=2))
    else:
        cond = lambda d: "  ".join(f"{k}={_fmt(v)}" for k, v in d.items()) or "(no conditions)"
        print(f"next experiment : {nxt.protocol}  {cond(nxt.conditions)}   (mean {nxt.mean:+.3f}, sd {nxt.sd:.3f})")
        print(f"best so far     : {best.protocol}  {cond(best.conditions)}   (mean {best.mean:+.3f}, sd {best.sd:.3f})")
        if args.per_protocol:
            for pr in library.protocols:
                r = opt.recommend(pr.name)
                print(f"  {pr.name:30s} {cond(r.conditions)}   (mean {r.mean:+.3f}, sd {r.sd:.3f})")
    if args.append and args.observations:
        append_row(args.observations, library, nxt)
        print(f"appended the next experiment to {args.observations}; fill in its value after measuring", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    limit_cpu_threads()
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "doctor":
        ap = argparse.ArgumentParser(prog="protocolucb doctor", description="Show this computer and the settings ProtocolUCB would use.")
        ap.add_argument("files", nargs="*")
        ap.add_argument("--conditions")
        return cmd_doctor(ap.parse_args(argv[1:]))
    ap = argparse.ArgumentParser(prog="protocolucb", description=__doc__.split("\n\n")[0],
                                 epilog="See 'protocolucb doctor' for this computer's settings.")
    ap.add_argument("files", nargs="+", help="protocol files (any supported format) or protocolsio:<id>")
    ap.add_argument("--observations", "-o", help="CSV of observations: protocol, <conditions>, value")
    ap.add_argument("--conditions", "-c", help="YAML with one entry per protocol (default: <file>.conditions.yaml)")
    ap.add_argument("--noise-std", type=float, default=0.1, help="observation noise s.d. (default 0.1)")
    ap.add_argument("--intermediate-noise-std", type=float, help="noise s.d. of intermediate measurements (default: --noise-std)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--particles", type=int, help="override the number of particles")
    ap.add_argument("--chunk-size", type=int, help="override the chunk size")
    ap.add_argument("--protocol", action="append", help="restrict the next experiment to these protocols")
    ap.add_argument("--per-protocol", action="store_true", help="also print the best candidate of each protocol")
    ap.add_argument("--append", action="store_true", help="append the next experiment to the CSV (empty value)")
    ap.add_argument("--json", action="store_true", help="print JSON")
    ap.add_argument("--structured-dir", default="structured", help="where protocols.io protocols are structured")
    return cmd_suggest(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
