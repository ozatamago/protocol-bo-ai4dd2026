#!/usr/bin/env python3
"""U14 ``single_fixed`` baseline: precommitted moment-matching hyper-fit.

Implements the moment-matching procedure precommitted in the task shared
context ("Moment-matching procedure (single_fixed hypers, one JSON per
family, computed once)"): for a U14 family, draw 1,000 teachers at seeds
``39000000 + 1000*family_index + r`` (r=0..999 -- disjoint from every other
seed range used anywhere in U10-U14, all of which live at or above
41,000,000), take ``noisy_truth`` on the full 64-point grid (noise seed =
teacher_seed + 1, the same two-stream convention as every teacher draw in
this project), fit a type-II MLE of ``(amplitude, lengthscale)`` to each
draw independently via the SAME 5-start L-BFGS-B recipe used by the
``single_mle`` arm (``u14_compare.fit_type2_mle``/``FIVE_STARTS``; noise
fixed at ``--noise-std**2``), and record the median amplitude and median
lengthscale over the 1,000 fits -- these become the ``single_fixed`` arm's
fixed hyperparameters for that family (moment-matched misspecification, no
per-run tuning).

Writes one JSON per family: ``results/u14_comparison/single_fixed_hypers_
<family>.json``, containing the median/mean/std hypers plus the full 1,000-row
fit table (also useful diagnostically, e.g. to check the fit distribution is
not multimodal).

``--n-fits`` below 1,000 is for self-test/development only -- per the task
shared context the precommitted count is exactly 1,000; a smaller run is
never a valid ``single_fixed`` input and this script prints a loud warning
and does not use the plain ``single_fixed_hypers_<family>.json`` name in that
case (see ``output_path_for``), so a stray self-test artifact can never be
silently picked up by ``u14_compare.py --arms single_fixed``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from u14_compare import (
    FAMILY_REGISTRY,
    FIVE_STARTS,
    HYPERFIT_SEED_BASE,
    HYPERFIT_SEED_SPACING,
    draw_family_teacher,
    fit_type2_mle,
)

THIS_FILE = Path(__file__).resolve()
EXPERIMENT_ROOT = THIS_FILE.parents[1]
DEFAULT_GRID_SOURCE = (
    EXPERIMENT_ROOT
    / "results"
    / "u10_gpn_ucb_initial_design"
    / "u10_gpn_ucb_initial_design.json"
)
DEFAULT_OUTPUT_DIR = EXPERIMENT_ROOT / "results" / "u14_comparison"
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
    ``u14_compare.py --fixed-hypers-json``.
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
    fits: list[dict[str, float]] = []
    started = time.time()
    for r in range(n_fits):
        teacher_seed = HYPERFIT_SEED_BASE + HYPERFIT_SEED_SPACING * family_index + r
        noise_seed = teacher_seed + 1
        truth, noise = draw_family_teacher(
            base, family, entry, warped_x, kernel_jitter, teacher_seed, noise_seed, noise_std
        )
        noisy_truth = truth + noise
        amplitude, lengthscale, nll = fit_type2_mle(
            base, warped_x, noisy_truth, noise_std**2, jitter=kernel_jitter, starts=FIVE_STARTS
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
            "this run is self-test/development only, NOT a production single_fixed "
            "hyper artifact (output filename carries an _nfitsK suffix).",
            flush=True,
        )

    source = json.loads(args.grid_source_json.resolve().read_text(encoding="utf-8"))
    warped_x = np.asarray(source["teacher"]["warped_x"], dtype=np.float64)
    if len(warped_x) != 64:
        raise ValueError(f"expected the 64-point U10 grid, got {len(warped_x)}")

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
