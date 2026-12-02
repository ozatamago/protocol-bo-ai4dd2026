#!/usr/bin/env python3
"""U15 aggregator: calibration and best-protocol-identification statistics.

Generalises ``u13_aggregate.py`` from the single-protocol 64-point grid to
the four-protocol 256-point joint arm space written by
``u15_protocol_bandits.py`` (schema precommitted in
``U15_PROTOCOL_BANDITS_PLAN.md`` / task shared context). Per the task's hard
rule "do not modify u13_aggregate.py", every piece of ``u13_aggregate``'s
statistical machinery that is ALREADY generic in the candidate-space size
``S`` (it never hardcodes 64 anywhere -- ``S`` is simply ``fd.x.shape[0]``
throughout) is imported and reused UNCHANGED:

  - ``compute_coverage``, ``compute_calibration``, ``compute_diagnostics``,
    ``compute_gate``, ``find_families``, ``write_csv``, ``write_summary``,
    ``wilson_interval``, ``benjamini_hochberg``, and every ``figure_*``
    function -- called exactly as u13_aggregate.py's own ``main()`` calls
    them, just against ``FamilyData`` instances whose arrays happen to be
    256-wide instead of 64-wide.
  - ``compute_pit``, ``compute_pit_pooled_bootstrap``, ``compute_regret``
    (and the ``figure_pit_histogram``/``figure_regret_checkpoints`` figures
    they feed) read the checkpoint list from the MODULE-LEVEL constants
    ``u13_aggregate.PIT_ROUNDS``/``u13_aggregate.CHECKPOINT_ROUNDS`` (looked
    up dynamically at call time, not baked in at import time). This module
    reassigns those two attributes on the imported ``u13_aggregate`` module
    object, once, at import time, to U15's precommitted checkpoints
    ``(8, 16, 24, 40)`` -- this mutates process state, not the u13_aggregate.py
    FILE, and is scoped to this process only (u15_aggregate.py is always run
    as its own script/process, never imported by anything that also needs
    u13's original (8, 14, 20) checkpoints).

New, U15-specific machinery (nothing in u13_aggregate.py generalises to
these, since U13 has no notion of a "protocol"):

  - ``load_u15_family``: reads the U15 npz key names (``recommendation_flat``,
    ``true_maximizer_flat``, no per-replicate ``config_json`` needed beyond
    provenance) into a ``u13_aggregate.FamilyData`` instance -- the SAME
    dataclass type, just populated from different on-disk field names.
  - ``compute_best_protocol_rate``: best-protocol identification rate at
    each checkpoint, from ``recommendation_flat // 64`` vs
    ``true_maximizer_flat // 64`` (task shared context), with a Wilson 95%
    CI via the reused ``wilson_interval``.
  - ``_enrich_protocol_columns``: adds a ``protocol_index``/``local_x_index``
    pair of columns (derived from the existing ``x_index`` flat index) to
    the per-cell coverage/PIT CSV rows, so a reader does not have to compute
    ``x_index // 64`` by hand.

No GPU and no JAX are required -- like u13_aggregate.py, this script only
reads arrays and computes statistics on the CPU.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/cx-bayes-matplotlib")

import numpy as np  # noqa: E402

import u13_aggregate as u13agg  # noqa: E402

# ---------------------------------------------------------------------------
# Precommitted U15 constants (U15_PROTOCOL_BANDITS_PLAN.md / task shared
# context: "regret checkpoints at n in {8,16,24,40}").
# ---------------------------------------------------------------------------
N_PROTOCOLS_U15 = 4
GRID_SIZE_PER_PROTOCOL_U15 = 64
CHECKPOINT_ROUNDS_U15: tuple[int, ...] = (8, 16, 24, 40)  # M8 default
# M10 additive (U15_PROTOCOL_BANDITS_PLAN.md's 2026-08-22 section):
# PB-W16/PB-WIND16 use total_observations=24 with checkpoints {16, 20, 24}
# -- a DIFFERENT set from the M8 default above (40 is out of range; 8 is
# not one of M10's own precommitted reporting checkpoints, though it would
# still be a valid ROUND to report since M10's n0=8). Selectable via
# --checkpoint-rounds (see parse_args) rather than baked in, since this
# module (unlike u15_compare_aggregate.py) is invoked once per calibration
# run directory, typically containing a single family, so a CLI override
# is simpler and safer than threading a per-family lookup through
# u13_aggregate's module-level PIT_ROUNDS/CHECKPOINT_ROUNDS globals (which
# are read at CALL time, not import time, but are still one process-wide
# pair of values -- see the module docstring's reuse-pattern paragraph).
CHECKPOINT_ROUNDS_M10: tuple[int, ...] = (16, 20, 24)

# See the module docstring: this is a deliberate, documented reuse pattern,
# not a modification of u13_aggregate.py's source file. Every function in
# u13_aggregate.py that consults a checkpoint list reads it from these two
# module attributes at call time. Reassigned again in main() if
# --checkpoint-rounds is passed (still the SAME reuse pattern, just with a
# CLI-selected value instead of this default).
u13agg.PIT_ROUNDS = CHECKPOINT_ROUNDS_U15
u13agg.CHECKPOINT_ROUNDS = CHECKPOINT_ROUNDS_U15


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dirs",
        type=Path,
        nargs="+",
        required=True,
        help=(
            "One run directory, or two (first=low particle count, "
            "second=high) for the pilot gate."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--families",
        nargs="+",
        default=None,
        help="Restrict to these family subdirectory names (default: all found).",
    )
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument(
        "--checkpoint-rounds",
        type=int,
        nargs="+",
        default=None,
        metavar="N",
        help=(
            "Override the reporting checkpoint list (PIT/regret/calibration "
            f"plots and tables only -- the coverage GATE itself always uses "
            "EVERY recorded round, unaffected by this flag). Default "
            f"{CHECKPOINT_ROUNDS_U15} (M8); pass '--checkpoint-rounds 16 20 24' "
            "for M10's PB-W16/PB-WIND16 (total_observations=24)."
        ),
    )
    args = parser.parse_args()
    if len(args.run_dirs) not in (1, 2):
        parser.error("--run-dirs accepts exactly one or two directories")
    args.run_dirs = [d.resolve() for d in args.run_dirs]
    for run_dir in args.run_dirs:
        if not run_dir.is_dir():
            parser.error(f"--run-dirs: {run_dir} is not a directory")
    args.output_dir = (
        args.run_dirs[0] / "aggregate"
        if args.output_dir is None
        else args.output_dir.resolve()
    )
    return args


# ---------------------------------------------------------------------------
# Loading: U15 npz key names -> the reused u13_aggregate.FamilyData dataclass.
# ---------------------------------------------------------------------------

# Keys whose on-disk name equals the FamilyData attribute name.
_DIRECT_KEYS: tuple[str, ...] = (
    "truth", "quantiles", "mean", "sd", "pit", "rmse", "integrated_variance",
    "simple_regret", "ess", "resampling_count", "pcn_acceptance", "max_cdf_error",
)


def load_u15_family(run_dir: Path, family: str, run_label: str) -> u13agg.FamilyData:
    """U15 analogue of u13_aggregate.load_family: same dataclass, U15 npz keys.

    Renames ``recommendation_flat`` -> ``recommendation_index`` and
    ``true_maximizer_flat`` -> ``true_maximizer_index`` on the way in; every
    other stacked field has an identical on-disk name to its
    ``u13_aggregate.FamilyData`` attribute.
    """
    family_dir = run_dir / family
    paths = sorted(family_dir.glob("rep_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no rep_*.npz files under {family_dir}")
    stacked: dict[str, list[np.ndarray]] = {key: [] for key in _DIRECT_KEYS}
    recommendation_list: list[np.ndarray] = []
    true_maximizer_list: list[np.ndarray] = []
    x_ref: np.ndarray | None = None
    rounds_ref: np.ndarray | None = None
    particle_counts: list[int] = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            x = np.asarray(data["x"], dtype=np.float64)
            rounds = np.asarray(data["rounds"], dtype=np.int64)
            if x_ref is None:
                x_ref = x
            elif x.shape != x_ref.shape or not np.allclose(x, x_ref):
                raise ValueError(f"{path}: grid x mismatch within family {family}")
            if rounds_ref is None:
                rounds_ref = rounds
            elif not np.array_equal(rounds, rounds_ref):
                raise ValueError(f"{path}: rounds mismatch within family {family}")
            for key in _DIRECT_KEYS:
                stacked[key].append(np.asarray(data[key]))
            recommendation_list.append(np.asarray(data["recommendation_flat"]))
            true_maximizer_list.append(np.asarray(data["true_maximizer_flat"]))
            try:
                config = json.loads(str(data["config_json"].item()))
                particle_counts.append(int(config["particles"]))
            except Exception:  # noqa: BLE001 -- provenance only, never fatal
                pass
    assert x_ref is not None and rounds_ref is not None
    particle_count = particle_counts[0] if particle_counts else None
    if particle_counts and any(p != particle_count for p in particle_counts):
        print(
            f"WARNING: family={family} run={run_label} has replicates with "
            f"differing particle counts {sorted(set(particle_counts))}; "
            f"reporting the first ({particle_count})",
            flush=True,
        )
    return u13agg.FamilyData(
        family=family,
        run_label=run_label,
        run_dir=run_dir,
        particle_count=particle_count,
        x=x_ref,
        rounds=rounds_ref,
        truth=np.stack(stacked["truth"]),
        quantiles=np.stack(stacked["quantiles"]),
        mean=np.stack(stacked["mean"]),
        sd=np.stack(stacked["sd"]),
        pit=np.stack(stacked["pit"]),
        rmse=np.stack(stacked["rmse"]),
        integrated_variance=np.stack(stacked["integrated_variance"]),
        simple_regret=np.stack(stacked["simple_regret"]),
        ess=np.stack(stacked["ess"]),
        resampling_count=np.stack(stacked["resampling_count"]),
        pcn_acceptance=np.stack(stacked["pcn_acceptance"]),
        max_cdf_error=np.stack(stacked["max_cdf_error"]),
        recommendation_index=np.stack(recommendation_list),
        true_maximizer_index=np.asarray(true_maximizer_list, dtype=np.int64).reshape(-1),
        replicate_paths=paths,
    )


def _enrich_protocol_columns(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add ``protocol_index``/``local_x_index`` columns derived from ``x_index``.

    ``x_index`` in u13_aggregate's per-cell rows is, for U15 data, the FLAT
    joint index in ``[0, 256)`` (since ``grid_size = fd.x.shape[0] == 256``
    for every U15 FamilyData) -- this splits it back into
    ``(protocol, local_x)`` for readability without touching
    u13_aggregate.py's row schema.
    """
    for row in rows:
        flat = int(row["x_index"])
        row["protocol_index"] = flat // GRID_SIZE_PER_PROTOCOL_U15
        row["local_x_index"] = flat % GRID_SIZE_PER_PROTOCOL_U15
    return rows


COVERAGE_FIELDS_U15: list[str] = list(u13agg.COVERAGE_FIELDS) + [
    "protocol_index", "local_x_index",
]
PIT_FIELDS_U15: list[str] = list(u13agg.PIT_FIELDS) + [
    "protocol_index", "local_x_index",
]


# ---------------------------------------------------------------------------
# New: best-protocol identification rate.
# ---------------------------------------------------------------------------


def compute_best_protocol_rate(
    fd: u13agg.FamilyData,
    checkpoints: Sequence[int] = CHECKPOINT_ROUNDS_U15,
    grid_size_per_protocol: int = GRID_SIZE_PER_PROTOCOL_U15,
) -> list[dict[str, Any]]:
    """Best-protocol identification rate at each checkpoint.

    ``recommended protocol == argmax protocol`` from
    ``recommendation_flat // 64`` (``fd.recommendation_index``) vs
    ``true_maximizer_flat // 64`` (``fd.true_maximizer_index``), per the
    task shared context. Wilson 95% CI via the reused ``wilson_interval``
    (same construction as u13_aggregate's per-cell coverage CIs).
    """
    rows: list[dict[str, Any]] = []
    n = fd.n_replicates
    true_protocol = fd.true_maximizer_index // grid_size_per_protocol
    for checkpoint in checkpoints:
        matches = np.nonzero(fd.rounds == checkpoint)[0]
        if matches.size == 0:
            print(
                f"WARNING: family={fd.family} run={fd.run_label} missing "
                f"round n={checkpoint} for best-protocol-rate checkpoint",
                flush=True,
            )
            continue
        ridx = int(matches[0])
        recommended_protocol = fd.recommendation_index[:, ridx] // grid_size_per_protocol
        correct = recommended_protocol == true_protocol
        n_correct = int(np.sum(correct))
        wilson_lo, wilson_hi = u13agg.wilson_interval(np.array([n_correct]), n)
        rows.append(
            {
                "family": fd.family,
                "run_label": fd.run_label,
                "run_dir": str(fd.run_dir),
                "particle_count": fd.particle_count,
                "checkpoint_n": checkpoint,
                "n_replicates": n,
                "n_correct": n_correct,
                "frac_best_protocol_correct": float(n_correct) / n if n else float("nan"),
                "wilson_lo": float(wilson_lo[0]),
                "wilson_hi": float(wilson_hi[0]),
            }
        )
    return rows


BEST_PROTOCOL_FIELDS: list[str] = [
    "family", "run_label", "run_dir", "particle_count", "checkpoint_n",
    "n_replicates", "n_correct", "frac_best_protocol_correct", "wilson_lo",
    "wilson_hi",
]


def append_best_protocol_section(
    path: Path,
    run_labels: list[str],
    best_protocol_rows: list[dict[str, Any]],
    checkpoints: Sequence[int] = CHECKPOINT_ROUNDS_U15,
) -> None:
    """Append a Markdown section to the summary.md written by
    ``u13_aggregate.write_summary`` -- kept separate rather than
    reimplementing that function's whole body, since the only new content
    is this one extra table (see module docstring)."""
    lines: list[str] = [
        "",
        "## 7. Best-protocol identification rate "
        "(recommended protocol == argmax protocol, recommendation_flat // 64)",
        "",
        "| family | run | n | correct/total | fraction | Wilson 95% CI |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for label in run_labels:
        families = sorted(
            {r["family"] for r in best_protocol_rows if r["run_label"] == label}
        )
        for family in families:
            for checkpoint in checkpoints:
                sub = [
                    r
                    for r in best_protocol_rows
                    if r["family"] == family
                    and r["run_label"] == label
                    and r["checkpoint_n"] == checkpoint
                ]
                if not sub:
                    continue
                r = sub[0]
                lines.append(
                    f"| {family} | {label} | {checkpoint} | "
                    f"{r['n_correct']}/{r['n_replicates']} | "
                    f"{r['frac_best_protocol_correct']:.1%} | "
                    f"[{r['wilson_lo']:.3f}, {r['wilson_hi']:.3f}] |"
                )
    lines.append("")
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    started = time.time()
    if args.checkpoint_rounds is not None:
        checkpoint_rounds = tuple(sorted(set(args.checkpoint_rounds)))
        u13agg.PIT_ROUNDS = checkpoint_rounds
        u13agg.CHECKPOINT_ROUNDS = checkpoint_rounds
        print(f"--checkpoint-rounds override: {checkpoint_rounds}", flush=True)
    is_pair = len(args.run_dirs) == 2
    run_labels = ["low", "high"] if is_pair else [args.run_dirs[0].name]

    families_by_run = [
        u13agg.find_families(run_dir, args.families) for run_dir in args.run_dirs
    ]
    all_families = sorted(set().union(*(set(f) for f in families_by_run)))
    if is_pair:
        common_families = sorted(
            set(families_by_run[0]).intersection(families_by_run[1])
        )
    else:
        common_families = list(families_by_run[0])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = args.output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    coverage_rows: list[dict[str, Any]] = []
    pit_rows: list[dict[str, Any]] = []
    pit_pooled_bootstrap_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    regret_rows: list[dict[str, Any]] = []
    diagnostics_rows: list[dict[str, Any]] = []
    best_protocol_rows: list[dict[str, Any]] = []
    fd_registry: dict[tuple[str, str], u13agg.FamilyData] = {}

    bootstrap_rng = np.random.default_rng(u13agg.BOOTSTRAP_SEED)

    for run_dir, label, families in zip(args.run_dirs, run_labels, families_by_run):
        for family in families:
            print(f"loading family={family} run={label} dir={run_dir}", flush=True)
            fd = load_u15_family(run_dir, family, label)
            fd_registry[(family, label)] = fd
            print(
                f"  replicates={fd.n_replicates} rounds={fd.rounds.tolist()} "
                f"particles={fd.particle_count} joint_size={fd.x.shape[0]}",
                flush=True,
            )
            coverage_rows.extend(_enrich_protocol_columns(u13agg.compute_coverage(fd)))
            pit_rows.extend(_enrich_protocol_columns(u13agg.compute_pit(fd)))
            pit_pooled_bootstrap_rows.extend(
                u13agg.compute_pit_pooled_bootstrap(fd, bootstrap_rng)
            )
            calibration_rows.extend(u13agg.compute_calibration(fd, bootstrap_rng))
            regret_rows.extend(u13agg.compute_regret(fd))
            diagnostics_rows.append(u13agg.compute_diagnostics(fd))
            best_protocol_rows.extend(
                compute_best_protocol_rate(fd, checkpoints=u13agg.CHECKPOINT_ROUNDS)
            )

    u13agg.write_csv(args.output_dir / "coverage_by_cell.csv", coverage_rows, COVERAGE_FIELDS_U15)
    u13agg.write_csv(args.output_dir / "pit_ks.csv", pit_rows, PIT_FIELDS_U15)
    u13agg.write_csv(
        args.output_dir / "pit_pooled_bootstrap.csv",
        pit_pooled_bootstrap_rows,
        u13agg.PIT_POOLED_BOOTSTRAP_FIELDS,
    )
    u13agg.write_csv(
        args.output_dir / "calibration_curve.csv", calibration_rows, u13agg.CALIBRATION_FIELDS
    )
    u13agg.write_csv(args.output_dir / "regret_checkpoints.csv", regret_rows, u13agg.REGRET_FIELDS)
    u13agg.write_csv(args.output_dir / "diagnostics.csv", diagnostics_rows, u13agg.DIAGNOSTICS_FIELDS)
    u13agg.write_csv(
        args.output_dir / "best_protocol_identification.csv",
        best_protocol_rows,
        BEST_PROTOCOL_FIELDS,
    )
    for name in (
        "coverage_by_cell.csv", "pit_ks.csv", "pit_pooled_bootstrap.csv",
        "calibration_curve.csv", "regret_checkpoints.csv", "diagnostics.csv",
        "best_protocol_identification.csv",
    ):
        print(f"wrote {args.output_dir / name}", flush=True)

    for (family, label), fd in fd_registry.items():
        heatmap_path = figures_dir / f"coverage_heatmap_95_{family}_{label}.png"
        u13agg.figure_coverage_heatmap(fd, coverage_rows, heatmap_path, args.dpi)
        pit_path = figures_dir / f"pit_histogram_{family}_{label}.png"
        u13agg.figure_pit_histogram(fd, pit_path, args.dpi)
        print(f"wrote {heatmap_path}", flush=True)
        print(f"wrote {pit_path}", flush=True)

    for family in all_families:
        if any(r["family"] == family for r in calibration_rows):
            calib_path = figures_dir / f"calibration_curve_{family}.png"
            u13agg.figure_calibration_curve(family, calibration_rows, calib_path, args.dpi)
            print(f"wrote {calib_path}", flush=True)
        fd_by_label = {
            label: fd for (fam, label), fd in fd_registry.items() if fam == family
        }
        if fd_by_label:
            regret_path = figures_dir / f"regret_checkpoints_{family}.png"
            u13agg.figure_regret_checkpoints(family, fd_by_label, regret_path, args.dpi)
            print(f"wrote {regret_path}", flush=True)

    gate: dict[str, Any] | None = None
    if is_pair:
        gate = u13agg.compute_gate(run_labels, coverage_rows, diagnostics_rows, common_families)
        gate_path = args.output_dir / "gate_summary.json"
        gate_path.write_text(
            json.dumps(gate, indent=2, default=u13agg._json_default) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {gate_path}", flush=True)
        print(
            f"GATE: delta_pp={gate['delta_pp']:.4f} gate_pass={gate['gate_pass']}",
            flush=True,
        )

    summary_path = args.output_dir / "summary.md"
    u13agg.write_summary(
        summary_path, args, run_labels, families_by_run, common_families,
        coverage_rows, pit_rows, pit_pooled_bootstrap_rows, calibration_rows,
        regret_rows, diagnostics_rows, gate,
    )
    append_best_protocol_section(
        summary_path, run_labels, best_protocol_rows, checkpoints=u13agg.CHECKPOINT_ROUNDS
    )
    print(f"wrote {summary_path}", flush=True)
    print(f"aggregation complete in {time.time() - started:.2f}s", flush=True)


if __name__ == "__main__":
    main()
