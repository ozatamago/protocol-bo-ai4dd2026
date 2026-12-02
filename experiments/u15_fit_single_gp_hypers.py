#!/usr/bin/env python3
"""U15 ``indep_single`` baseline: moment-matching hyper-fit on protocol P1.

Implements the moment-matching procedure precommitted in the task shared
context ("extend/reuse the u14_fit_single_gp_hypers machinery to fit
protocol P1's marginal per family (1,000 draws, seeds 39000000 +
1000*family_index + r, median type-II MLE, noise fixed 0.10) ... by symmetry
one JSON serves all four protocols of a family"):

For a U15 family (PB-A/PB-IND/PB-B), draw 1,000 teachers at seeds
``39000000 + 1000*family_index + r`` (r=0..999 -- the SAME
``HYPERFIT_SEED_BASE``/``HYPERFIT_SEED_SPACING`` u14 already uses, disjoint
by construction since U15's family_index values (101/102/103) never collide
with U14's (72/73/81/82)), take protocol P1's marginal only (flat indices
0..63 of ``truth + noise``), fit a type-II MLE of ``(amplitude,
lengthscale)`` to each draw independently via the SAME 5-start L-BFGS-B
recipe reused directly from ``u14_compare`` (``fit_type2_mle``/
``FIVE_STARTS`` -- noise fixed at ``--noise-std**2``), and record the median
amplitude/lengthscale over the 1,000 fits. Because every protocol shares the
warped 64-point grid and (for PB-A/PB-IND) the marginal law of one protocol's
truth is exchangeable with any other's under the teacher's construction (all
four protocols are built from the identical library hypers, just different
type draws), this single JSON's hypers serve ``indep_single``'s independent
GP on ALL FOUR protocols of that family -- no separate per-protocol fit.

Writes one JSON per family: ``results/u15_comparison/single_fixed_hypers_
<family>.json``, containing the median/mean/std hypers plus the full
1,000-row fit table.

``--n-fits`` below 1,000 is for self-test/development only -- per the task
shared context the precommitted count is exactly 1,000; a smaller run gets
an ``_nfitsK`` filename suffix (never the plain ``single_fixed_hypers_
<family>.json`` name), so it can never be mistaken for -- or accidentally
picked up as -- the production hyper-fit by
``u15_compare.py --fixed-hypers-json`` (identical convention to
``u14_fit_single_gp_hypers.py``).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from u14_compare import FIVE_STARTS, HYPERFIT_SEED_BASE, HYPERFIT_SEED_SPACING, fit_type2_mle
from u15_compare import (
    FAMILY_REGISTRY,
    GRID_SIZE_PER_PROTOCOL,
    draw_family_teacher,
    family_fit_protocol_index,
    family_n_protocols,
)

THIS_FILE = Path(__file__).resolve()
EXPERIMENT_ROOT = THIS_FILE.parents[1]
DEFAULT_GRID_SOURCE = (
    EXPERIMENT_ROOT
    / "results"
    / "u10_gpn_ucb_initial_design"
    / "u10_gpn_ucb_initial_design.json"
)
DEFAULT_OUTPUT_DIR = EXPERIMENT_ROOT / "results" / "u15_comparison"
PRECOMMITTED_N_FITS = 1000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="+", default=list(FAMILY_REGISTRY))
    parser.add_argument(
        "--n-fits",
        type=int,
        default=PRECOMMITTED_N_FITS,
        help=f"precommitted count is {PRECOMMITTED_N_FITS}; smaller is self-test only",
    )
    parser.add_argument("--grid-source-json", type=Path, default=DEFAULT_GRID_SOURCE)
    parser.add_argument("--noise-std", type=float, default=0.10)
    parser.add_argument("--kernel-jitter", type=float, default=1e-8)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    unknown = [f for f in args.families if f not in FAMILY_REGISTRY]
    if unknown:
        parser.error(f"--families: unknown {unknown}; choices are {sorted(FAMILY_REGISTRY)}")
    if args.n_fits <= 0:
        parser.error("--n-fits must be positive")
    if args.noise_std <= 0.0:
        parser.error("--noise-std must be positive")
    if args.kernel_jitter <= 0.0:
        parser.error("--kernel-jitter must be positive")
    if not args.grid_source_json.exists():
        parser.error(f"--grid-source-json not found: {args.grid_source_json}")
    return args


def output_path_for(output_dir: Path, family: str, n_fits: int) -> Path:
    """The plain ``single_fixed_hypers_<family>.json`` name is reserved for
    the precommitted ``n_fits == 1000`` artifact; anything else (self-test)
    gets an ``_nfitsK`` suffix so it can never be mistaken for -- or
    accidentally picked up as -- the production hyper-fit by
    ``u15_compare.py --fixed-hypers-json``.
    """
    if n_fits == PRECOMMITTED_N_FITS:
        return output_dir / f"single_fixed_hypers_{family}.json"
    return output_dir / f"single_fixed_hypers_{family}_nfits{n_fits}.json"


def fit_one_family(
    family: str,
    n_fits: int,
    warped_x: np.ndarray,
    noise_std: float,
    kernel_jitter: float,
) -> dict[str, Any]:
    # Deferred purely to match the project-wide convention of never importing
    # JAX-adjacent modules at top-level scope (u11_exact_gpn_ucb_initial_design
    # imports jax at module scope); this script does no GPU compute at all --
    # only rbf_covariance/stable_cholesky, both pure numpy -- so there is no
    # CUDA_VISIBLE_DEVICES pinning concern here, just import hygiene.
    import u11_exact_gpn_ucb_initial_design as base  # noqa: E402

    entry = FAMILY_REGISTRY[family]
    family_index = entry["family_index"]
    # M12 additive: the protocol fit ON is now per-family
    # (``family_fit_protocol_index`` -- 0 (P1) for every pre-M12 family,
    # where every protocol's marginal is exchangeable by construction; 4
    # (a TARGET protocol) for PB-D24, since M12's endpoints are
    # analysis-restricted to the target set).
    fit_protocol_index = family_fit_protocol_index(entry)
    fit_start = fit_protocol_index * GRID_SIZE_PER_PROTOCOL
    fit_end = fit_start + GRID_SIZE_PER_PROTOCOL
    fits: list[dict[str, float]] = []
    started = time.time()
    for r in range(n_fits):
        teacher_seed = HYPERFIT_SEED_BASE + HYPERFIT_SEED_SPACING * family_index + r
        noise_seed = teacher_seed + 1
        truth, noise = draw_family_teacher(
            base, family, entry, warped_x, kernel_jitter, teacher_seed, noise_seed, noise_std
        )
        # The configured fit protocol's marginal only (see module
        # docstring: by symmetry the same fit serves every protocol at the
        # pre-M12 default; M12's PB-D24 instead fits on a TARGET protocol).
        noisy_truth_fit = (truth + noise)[fit_start:fit_end]
        amplitude, lengthscale, nll = fit_type2_mle(
            base, warped_x, noisy_truth_fit, noise_std**2, jitter=kernel_jitter, starts=FIVE_STARTS
        )
        fits.append(
            {
                "r": r,
                "teacher_seed": teacher_seed,
                "amplitude": amplitude,
                "lengthscale": lengthscale,
                "nll": nll,
            }
        )

    amplitudes = [row["amplitude"] for row in fits]
    lengthscales = [row["lengthscale"] for row in fits]
    return {
        "family": family,
        "family_index": family_index,
        "n_fits": n_fits,
        "precommitted_n_fits": PRECOMMITTED_N_FITS,
        "protocol_used_for_fit": (
            f"P{fit_protocol_index + 1} (flat indices {fit_start}..{fit_end - 1}); "
            f"applied to every one of P1..P{family_n_protocols(entry)}"
        ),
        "median_amplitude": float(statistics.median(amplitudes)),
        "median_lengthscale": float(statistics.median(lengthscales)),
        "mean_amplitude": float(np.mean(amplitudes)),
        "mean_lengthscale": float(np.mean(lengthscales)),
        "std_amplitude": float(np.std(amplitudes)),
        "std_lengthscale": float(np.std(lengthscales)),
        "seed_formula": (
            "teacher_seed = 39000000 + 1000*family_index + r; "
            "noise_seed = teacher_seed + 1 (r=0..n_fits-1)"
        ),
        "five_starts": [list(pair) for pair in FIVE_STARTS],
        "noise_std_fixed": noise_std,
        "kernel_jitter": kernel_jitter,
        "elapsed_seconds": time.time() - started,
        "fits": fits,
    }


def main() -> None:
    args = parse_args()
    if args.n_fits != PRECOMMITTED_N_FITS:
        print(
            f"WARNING: --n-fits={args.n_fits} != precommitted {PRECOMMITTED_N_FITS}; "
            "this run is self-test/development only, NOT a production indep_single "
            "hyper artifact (output filename carries an _nfitsK suffix).",
            flush=True,
        )

    source = json.loads(args.grid_source_json.resolve().read_text(encoding="utf-8"))
    warped_x = np.asarray(source["teacher"]["warped_x"], dtype=np.float64)
    if len(warped_x) != GRID_SIZE_PER_PROTOCOL:
        raise ValueError(f"expected the {GRID_SIZE_PER_PROTOCOL}-point U10 grid, got {len(warped_x)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for family in args.families:
        result = fit_one_family(family, args.n_fits, warped_x, args.noise_std, args.kernel_jitter)
        out_path = output_path_for(args.output_dir, family, args.n_fits)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(
            f"family={family} n_fits={args.n_fits} "
            f"median_amplitude={result['median_amplitude']:.4f} "
            f"median_lengthscale={result['median_lengthscale']:.4f} "
            f"seconds={result['elapsed_seconds']:.2f} -> {out_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
