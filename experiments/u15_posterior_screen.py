#!/usr/bin/env python3
"""U15 M13a posterior screen: conditioning-only, no bandit loop.

Measures what the REAL SMC learner extracts from each candidate cheap
warm-up design, by assimilating a FIXED observation list (never adaptive)
and reporting the posterior RMSE on the target protocols -- see
``U15_PROTOCOL_BANDITS_PLAN.md``'s "M12 outcome and the TRANSFER LAW"
section and the ``u15_m13a_posterior_screen`` workflow's shared context for
the full design.

Three teacher libraries (all registered in ``u15_protocol_bandits.py``'s
``FAMILY_REGISTRY``, built by ``u15_protocol_backend.py``'s
``SharedProtocolGpnBackend``/``IndependentProtocolGpnBackend``):

* LIB-P (PB-D24, family_index 112, EXISTING): simple S_1..S_4 (depth 2,
  protocols 0-3) and target T_1..T_4 (depth 4, protocols 4-7).
* LIB-S (PB-SIB, family_index 115, NEW): target T_1..T_4 (protocols 0-3)
  and 2 "sibling" protocols U_1, U_2 (protocols 4-5) sharing the entire
  downstream B/C/R chain with the targets.
* LIB-B (PB-BAT, family_index 114, NEW): LIB-P's own 8 protocols (target
  T_1..T_4 now protocols 0-3, simple S_1..S_4 now protocols 4-7 -- LIB-B's
  own target-first convention) PLUS 2 ramp protocols S_B (protocol 8),
  S_C (protocol 9) evaluating the shared B/C types at the KNOWN
  ``u15_protocol_bandits.RAMP_W_LIB_B``.

Six fixed observation sets (cells), all against the SAME held-out target
set (RMSE is ALWAYS restricted to that family's own 4 target protocols):

* ``battery24`` (LIB-B): 4 pts (OBS4) on each of S_1..S_4, S_B, S_C = 24.
* ``sibling24`` (LIB-S): 12 pts (OBS6 union OBS6+3) on each of U_1, U_2 = 24.
* ``prefix24``  (LIB-P): 6 pts (OBS6) on each of S_1..S_4 = 24.
* ``direct8``   (LIB-P): 2 pts (OBS2) on each of T_1..T_4 = 8.
* ``direct16``  (LIB-P): 4 pts (OBS4) on each of T_1..T_4 = 16.
* ``none``      (LIB-P): 0 observations -- the prior floor.

BATCH CONDITIONING: observations are assimilated in batches of 4 (one
``assimilate_u15`` call per batch, growing the SAME ``observed`` list every
call). ``u15_protocol_backend.assimilate_u15`` computes the weight update
as ``new_loglik - old_loglik``, where ``new_loglik`` is ``backend.loglik``
of the CURRENT COMPLETE padded observation list (all active observations,
not just the newly-added ones) -- i.e. the loglik DIFFERENCE of the full
observed list before vs. after this call, exactly the valid SMC multi-
observation-jump update (verified by reading padded_observations_u15/
assimilate_u15's body: ``obs_indices, y_padded, active`` are built from the
WHOLE ``observed_flat`` argument every call, and
``logweights = logweights + new_loglik - old_loglik``). No fix was needed
here; batching by simply calling it once per 4-observation growth of
``observed`` (instead of once per single observation) is already correct.

Each (cell, learner, replicate) call assimilates and writes ONE npz with:
posterior mean over all candidates, target-protocol RMSE (mean over the 4
targets of sqrt(mean_x (mu-truth)^2)), per-target RMSE, ESS, pcn_acceptance,
config_json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_ENABLE_X64", "true")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/cx-bayes-matplotlib")

import numpy as np  # noqa: E402 -- CPU-only, safe regardless of mode

import u15_protocol_bandits as bandits  # noqa: E402 -- pure-python at import time

THIS_FILE = Path(__file__).resolve()
EXPERIMENT_ROOT = THIS_FILE.parents[1]
DEFAULT_GRID_SOURCE = (
    EXPERIMENT_ROOT
    / "results"
    / "u10_gpn_ucb_initial_design"
    / "u10_gpn_ucb_initial_design.json"
)
RUN_ROOT = EXPERIMENT_ROOT / "results" / "u15_posterior_screen"
GRID_SIZE_PER_PROTOCOL = 64

# ---------------------------------------------------------------------------
# Fixed observation-grid positions (binding; the workflow's shared context).
# ---------------------------------------------------------------------------
OBS2 = [21, 43]
OBS4 = [10, 26, 42, 58]
OBS6 = [5, 15, 26, 37, 48, 59]
OBS6_PLUS3 = [8, 18, 29, 40, 51, 62]
BATCH_SIZE = 4


def _flat(protocol: int, positions: list[int]) -> list[int]:
    return [protocol * GRID_SIZE_PER_PROTOCOL + x for x in positions]


def _cell_battery24() -> tuple[str, list[int], list[int]]:
    # LIB-B / PB-BAT: protocols 0-3 target, 4-7 simple, 8 S_B, 9 S_C.
    order: list[int] = []
    for p in (4, 5, 6, 7, 8, 9):
        order += _flat(p, OBS4)
    return "PB-BAT", order, [0, 1, 2, 3]


def _cell_sibling24() -> tuple[str, list[int], list[int]]:
    # LIB-S / PB-SIB: protocols 0-3 target, 4-5 siblings U_1, U_2.
    order = []
    pts = OBS6 + OBS6_PLUS3
    for p in (4, 5):
        order += _flat(p, pts)
    return "PB-SIB", order, [0, 1, 2, 3]


def _cell_prefix24() -> tuple[str, list[int], list[int]]:
    # LIB-P / PB-D24: protocols 0-3 simple, 4-7 target.
    order = []
    for p in (0, 1, 2, 3):
        order += _flat(p, OBS6)
    return "PB-D24", order, [4, 5, 6, 7]


def _cell_direct8() -> tuple[str, list[int], list[int]]:
    order = []
    for p in (4, 5, 6, 7):
        order += _flat(p, OBS2)
    return "PB-D24", order, [4, 5, 6, 7]


def _cell_direct16() -> tuple[str, list[int], list[int]]:
    order = []
    for p in (4, 5, 6, 7):
        order += _flat(p, OBS4)
    return "PB-D24", order, [4, 5, 6, 7]


def _cell_none() -> tuple[str, list[int], list[int]]:
    return "PB-D24", [], [4, 5, 6, 7]


CELL_BUILDERS = {
    "battery24": _cell_battery24,
    "sibling24": _cell_sibling24,
    "prefix24": _cell_prefix24,
    "direct8": _cell_direct8,
    "direct16": _cell_direct16,
    "none": _cell_none,
}
CELL_NAMES = tuple(CELL_BUILDERS)


def cell_spec(cell: str) -> dict[str, Any]:
    family, obs_order, target_protocols = CELL_BUILDERS[cell]()
    n_expected = {
        "battery24": 24, "sibling24": 24, "prefix24": 24,
        "direct8": 8, "direct16": 16, "none": 0,
    }[cell]
    if len(obs_order) != n_expected:
        raise AssertionError(f"cell={cell}: expected {n_expected} obs, got {len(obs_order)}")
    return {
        "cell": cell,
        "family": family,
        "obs_order": obs_order,
        "target_protocols": target_protocols,
        "n_rounds": (len(obs_order) + BATCH_SIZE - 1) // BATCH_SIZE,
    }


def independent_learner_config(
    family: str, base_module: Any, warped_x: np.ndarray, library_spec: Any, kernel_jitter: float
) -> tuple[int, tuple[int, ...], tuple[Any, ...] | None]:
    """Returns ``(n_protocols, protocol_depths, protocol_layer1_cholesky)``
    for ``IndependentProtocolGpnBackend`` -- the matched no-sharing learner
    for the given family, per the M12 pattern generalised in this module's
    docstring / the workflow's "Independent-learner counterparts" note.
    """
    if family == "PB-D24":
        # protocols 0-3 simple (depth 2), 4-7 target (depth 4) -- exactly
        # PB-D24's own PROTOCOL_DEPTHS_M12 order.
        return 8, (2, 2, 2, 2, 4, 4, 4, 4), None
    if family == "PB-SIB":
        # 6 uniform depth-4 protocols (targets 0-3, siblings 4-5) -- trivial,
        # no per-protocol first-layer override needed.
        return 6, (4, 4, 4, 4, 4, 4), None
    if family == "PB-BAT":
        # targets 0-3 (depth 4), simple 4-7 (depth 2), ramp S_B=8, S_C=9
        # (depth 2, "private B/C copies evaluated at w only" -- their OWN
        # first-layer Cholesky is the (G,G) RBF factor at B/C's OWN hypers
        # (amplitude 0.70, lengthscale 0.50) evaluated at the KNOWN
        # RAMP_W_LIB_B, NOT the grid-based layer1_cholesky every other
        # protocol here uses).
        layer1_cov = base_module.rbf_covariance(
            warped_x, library_spec.amplitude, library_spec.layer1_lengthscale
        )
        layer1_chol_np, _ = base_module.stable_cholesky(layer1_cov, kernel_jitter)
        ramp_cov = base_module.rbf_covariance(
            bandits.RAMP_W_LIB_B, library_spec.amplitude, library_spec.layer2_lengthscale
        )
        ramp_chol_np, _ = base_module.stable_cholesky(ramp_cov, kernel_jitter)
        import jax.numpy as jnp

        layer1_chol = jnp.asarray(layer1_chol_np, dtype=jnp.float64)
        ramp_chol = jnp.asarray(ramp_chol_np, dtype=jnp.float64)
        chols = tuple([layer1_chol] * 8 + [ramp_chol, ramp_chol])
        return 10, (4, 4, 4, 4, 2, 2, 2, 2, 2, 2), chols
    raise ValueError(f"unknown family {family!r}")


def enumerate_tasks(replicates: int, replicate_start: int) -> list[int]:
    return list(range(replicate_start, replicate_start + replicates))


def shard_tasks(tasks: list[int], workers: int, shard: int) -> list[int]:
    return tasks[shard::workers]


def build_worker_argv(args: argparse.Namespace, shard: int) -> list[str]:
    return [
        "--cell", args.cell,
        "--learner", args.learner,
        "--replicates", str(args.replicates),
        "--replicate-start", str(args.replicate_start),
        "--particles", str(args.particles),
        "--workers", str(args.workers),
        "--gpus-per-worker", str(args.gpus_per_worker),
        "--run-name", args.run_name,
        "--grid-source-json", str(args.grid_source_json),
        "--ess-fraction", str(args.ess_fraction),
        "--pcn-steps", str(args.pcn_steps),
        "--pcn-beta", str(args.pcn_beta),
        "--pcn-mode", args.pcn_mode,
        "--noise-std", str(args.noise_std),
        "--kernel-jitter", str(args.kernel_jitter),
        "--worker-shard", str(shard),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", required=True, choices=CELL_NAMES)
    parser.add_argument("--learner", required=True, choices=["shared_gpn", "indep_gpn"])
    parser.add_argument("--replicates", type=int, required=True)
    parser.add_argument("--replicate-start", type=int, default=0)
    parser.add_argument("--particles", type=int, default=16384)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--gpus-per-worker", type=int, default=1)
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--grid-source-json", type=Path, default=DEFAULT_GRID_SOURCE)
    parser.add_argument("--ess-fraction", type=float, default=0.65)
    parser.add_argument("--pcn-steps", type=int, default=48)
    parser.add_argument("--pcn-beta", type=float, default=0.30)
    parser.add_argument(
        "--pcn-mode", type=str,
        choices=["fixed", "adaptive", "adaptive-blocked", "segment", "segment-blocked"],
        default="segment-blocked",
    )
    parser.add_argument("--noise-std", type=float, default=0.10)
    parser.add_argument("--kernel-jitter", type=float, default=1e-8)
    parser.add_argument("--worker-shard", type=int, default=None)
    args = parser.parse_args()
    if args.replicates <= 0:
        parser.error("--replicates must be positive")
    if args.worker_shard is None:
        if args.workers < 1:
            parser.error("--workers must be >= 1")
    else:
        if not (0 <= args.worker_shard < args.workers):
            parser.error("--worker-shard must be in [0, workers)")
    if (
        args.pcn_mode in ("segment", "segment-blocked")
        and args.pcn_steps % 8 != 0
    ):
        parser.error("--pcn-steps must be a multiple of 8 (PCN_SEGMENT_LENGTH) "
                      f"in --pcn-mode={args.pcn_mode!r}")
    return args


def resolve_visible_gpu_ids() -> list[int]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw:
        return [int(token) for token in raw.split(",") if token.strip() != ""]
    return list(range(8))


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def run_orchestrator(args: argparse.Namespace) -> None:
    visible_ids = resolve_visible_gpu_ids()
    run_dir = RUN_ROOT / args.run_name / args.cell / args.learner
    run_dir.mkdir(parents=True, exist_ok=True)

    tasks = enumerate_tasks(args.replicates, args.replicate_start)
    tasks_per_worker = {k: shard_tasks(tasks, args.workers, k) for k in range(args.workers)}
    spec = cell_spec(args.cell)

    run_config = {
        "run_name": args.run_name,
        "cell": args.cell,
        "learner": args.learner,
        "family": spec["family"],
        "obs_order": spec["obs_order"],
        "target_protocols": spec["target_protocols"],
        "n_rounds": spec["n_rounds"],
        "batch_size": BATCH_SIZE,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": socket.gethostname(),
        "cli_args": {**vars(args), "grid_source_json": str(args.grid_source_json)},
        "visible_gpu_ids": visible_ids,
        "total_tasks": len(tasks),
        "tasks_per_worker": {str(k): v for k, v in tasks_per_worker.items()},
    }
    config_path = run_dir / "run_config.json"
    config_path.write_text(json.dumps(run_config, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"wrote {config_path}", flush=True)
    print(
        f"cell={args.cell} family={spec['family']} learner={args.learner} "
        f"n_obs={len(spec['obs_order'])} n_rounds={spec['n_rounds']} "
        f"replicates={args.replicates} workers={args.workers} particles={args.particles}",
        flush=True,
    )

    processes: list[tuple[int, subprocess.Popen]] = []
    log_handles: list[Any] = []
    started = time.time()
    for k in range(args.workers):
        gpu_ids = visible_ids[k * args.gpus_per_worker : (k + 1) * args.gpus_per_worker]
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpu_ids)
        cmd = [sys.executable, str(THIS_FILE), *build_worker_argv(args, k)]
        log_path = run_dir / f"driver_log_worker{k}.txt"
        log_handle = log_path.open("w", encoding="utf-8")
        print(f"launching worker {k}: gpus={gpu_ids} tasks={len(tasks_per_worker[k])} "
              f"log={log_path}", flush=True)
        proc = subprocess.Popen(cmd, env=env, stdout=log_handle, stderr=subprocess.STDOUT)
        processes.append((k, proc))
        log_handles.append(log_handle)

    failures: list[tuple[int, int]] = []
    for k, proc in processes:
        rc = proc.wait()
        if rc != 0:
            failures.append((k, rc))
    for handle in log_handles:
        handle.close()

    elapsed = time.time() - started
    print(f"all workers finished in {elapsed:.2f}s", flush=True)
    if failures:
        for k, rc in failures:
            print(f"WORKER {k} FAILED rc={rc}; see {run_dir / f'driver_log_worker{k}.txt'}",
                  flush=True)
        raise SystemExit(1)
    print("all workers succeeded", flush=True)


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


def run_replicate(
    base_module: Any,
    backend_module: Any,
    be: Any,
    spec: dict[str, Any],
    replicate: int,
    warped_x: np.ndarray,
    library_spec: Any,
    noise_std: float,
    kernel_jitter: float,
    ess_fraction: float,
    pcn_beta: float,
    pcn_mode: str,
    run_dir: Path,
    learner: str,
) -> Path:
    family = spec["family"]
    entry = bandits.FAMILY_REGISTRY[family]
    family_index = entry["family_index"]
    teacher_seed = bandits.SEED_BASE + bandits.FAMILY_INDEX_SEED_SPACING * family_index + 10 * replicate
    noise_seed = teacher_seed + 1
    inference_seed = teacher_seed + 2

    teacher_fn = bandits.TEACHER_DRAW_FUNCTIONS[family]
    truth, noise, _joint_penultimate, jitters_used = teacher_fn(
        base_module, warped_x, library_spec, kernel_jitter, teacher_seed, noise_seed, noise_std
    )
    noisy_truth = truth + noise

    latent = be.initialise(inference_seed)
    logweights = np.full(be.n_particles, -math.log(be.n_particles))
    old_loglik = np.zeros(be.n_particles, dtype=np.float64)
    observed: list[int] = []
    resampling_count = 0
    last_acceptance: Any = None
    last_pcn_beta: Any = None
    is_segment_mode = pcn_mode in ("segment", "segment-blocked")
    pcn_state = backend_module.PcnBetaState(mode=pcn_mode, fixed_beta=pcn_beta, n_blocks=be.n_pcn_blocks)

    obs_order = spec["obs_order"]
    batches = [obs_order[i : i + BATCH_SIZE] for i in range(0, len(obs_order), BATCH_SIZE)]
    n_total = len(obs_order) if obs_order else 1  # avoid /0 in derive_stream_seed's caller semantics
    # M13 additive: this batch-conditioning loop is now the SHARED
    # ``u15_protocol_backend.assimilate_batches_u15`` helper (also used by
    # ``u15_compare.py``'s PB-BAT warm-up) -- byte-identical numerics to the
    # inline loop it replaces; the only difference is ``last_acceptance``/
    # ``last_pcn_beta`` are now pre-reduced by ``np.mean`` inside the helper
    # rather than at this function's own npz-writing line below, which is a
    # no-op change since ``float(np.mean(float(np.mean(x)))) == float(np.mean(x))``.
    (
        latent, old_loglik, logweights, resampling_count, last_acceptance, last_pcn_beta,
    ) = backend_module.assimilate_batches_u15(
        be, latent, old_loglik, logweights, observed, batches, noisy_truth,
        ess_fraction, pcn_state, inference_seed, n_total, resampling_count, is_segment_mode,
    )

    weights, ess = base_module.normalize_logweights(logweights)
    obs_indices, y_padded, active = backend_module.padded_observations_u15(observed, noisy_truth)
    mean, variance, _within_variance = be.posterior_moments(
        latent, weights, obs_indices, y_padded, active
    )
    mean = np.asarray(mean, dtype=np.float64)
    variance = np.asarray(variance, dtype=np.float64)

    G = GRID_SIZE_PER_PROTOCOL
    per_target_rmse = np.array(
        [
            float(np.sqrt(np.mean((mean[p * G : (p + 1) * G] - truth[p * G : (p + 1) * G]) ** 2)))
            for p in spec["target_protocols"]
        ]
    )
    target_rmse = float(np.mean(per_target_rmse))

    config = {
        "cell": spec["cell"], "family": family, "learner": learner, "replicate": replicate,
        "teacher_seed": teacher_seed, "noise_seed": noise_seed, "inference_seed": inference_seed,
        "n_particles": be.n_particles, "n_candidates": be.n_candidates,
        "pcn_steps": be.pcn_steps, "pcn_mode": pcn_mode, "pcn_beta_cli": pcn_beta,
        "ess_fraction": ess_fraction, "noise_std": noise_std, "kernel_jitter": kernel_jitter,
        "n_obs": len(observed), "target_protocols": spec["target_protocols"],
        "jitters_used": jitters_used,
        "backend_class": type(be).__name__,
    }

    out_path = run_dir / f"rep_{replicate:04d}.npz"
    np.savez(
        out_path,
        mean=mean,
        variance=variance,
        truth=truth,
        noisy_truth=noisy_truth,
        target_rmse=target_rmse,
        per_target_rmse=per_target_rmse,
        target_protocols=np.asarray(spec["target_protocols"], dtype=np.int64),
        ess=float(ess),
        pcn_acceptance=(float(np.mean(last_acceptance)) if last_acceptance is not None else np.nan),
        pcn_beta=(float(np.mean(last_pcn_beta)) if last_pcn_beta is not None else np.nan),
        resampling_count=int(resampling_count),
        observed_flat=np.asarray(observed, dtype=np.int64),
        config_json=json.dumps(config, default=str),
    )
    return out_path


def run_worker(args: argparse.Namespace) -> None:
    import jax  # noqa: E402 -- deferred: CUDA_VISIBLE_DEVICES already fixed
    import u11_exact_gpn_ucb_initial_design as base  # noqa: E402
    import u15_protocol_backend as backend_module  # noqa: E402

    shard = args.worker_shard
    run_dir = RUN_ROOT / args.run_name / args.cell / args.learner
    run_dir.mkdir(parents=True, exist_ok=True)
    source = json.loads(args.grid_source_json.resolve().read_text(encoding="utf-8"))
    warped_x = np.asarray(source["teacher"]["warped_x"], dtype=np.float64)
    if len(warped_x) != GRID_SIZE_PER_PROTOCOL:
        raise ValueError(f"expected a {GRID_SIZE_PER_PROTOCOL}-point grid, got {len(warped_x)}")

    library_spec = backend_module.ProtocolLibrarySpec()
    spec = cell_spec(args.cell)
    family = spec["family"]
    entry = bandits.FAMILY_REGISTRY[family]

    if args.learner == "shared_gpn":
        n_l3 = entry.get("n_l3_types", 0)
        be = backend_module.SharedProtocolGpnBackend(
            warped_x, library_spec, args.noise_std ** 2, args.kernel_jitter,
            args.particles, args.pcn_steps, pcn_mode=args.pcn_mode,
            n_l1_types=entry.get("n_l1_types", 2), n_l2_types=entry.get("n_l2_types", 2),
            n_l3_types=n_l3,
            ramp_w=(bandits.RAMP_W_LIB_B if n_l3 == 3 else None),
        )
    else:
        n_protocols, protocol_depths, protocol_l1_chol = independent_learner_config(
            family, base, warped_x, library_spec, args.kernel_jitter
        )
        be = backend_module.IndependentProtocolGpnBackend(
            warped_x, library_spec, args.noise_std ** 2, args.kernel_jitter,
            args.particles, args.pcn_steps, pcn_mode=args.pcn_mode,
            n_protocols=n_protocols, protocol_depths=protocol_depths,
            protocol_layer1_cholesky=protocol_l1_chol,
        )

    tasks = enumerate_tasks(args.replicates, args.replicate_start)
    my_tasks = shard_tasks(tasks, args.workers, shard)
    print(
        f"[worker {shard}] JAX {jax.__version__} backend={jax.default_backend()} "
        f"gpu_devices={len(jax.devices('gpu'))} particles={args.particles} "
        f"cell={args.cell} family={family} learner={args.learner} tasks={len(my_tasks)}",
        flush=True,
    )

    started = time.time()
    for i, replicate in enumerate(my_tasks):
        t0 = time.time()
        out_path = run_replicate(
            base, backend_module, be, spec, replicate, warped_x, library_spec,
            args.noise_std, args.kernel_jitter, args.ess_fraction, args.pcn_beta,
            args.pcn_mode, run_dir, args.learner,
        )
        print(
            f"[worker {shard}] replicate {replicate} done in {time.time()-t0:.1f}s "
            f"-> {out_path} ({i+1}/{len(my_tasks)})",
            flush=True,
        )
    print(f"[worker {shard}] all {len(my_tasks)} replicates done in {time.time()-started:.1f}s",
          flush=True)


def main() -> None:
    args = parse_args()
    if args.worker_shard is None:
        run_orchestrator(args)
    else:
        run_worker(args)


if __name__ == "__main__":
    main()
