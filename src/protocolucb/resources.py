"""What this computer offers, and the settings ProtocolUCB uses on it.

``describe()`` reports the accelerator (JAX backend and devices, with memory where JAX reports it), the CPU cores and
the main memory. ``choose_settings()`` turns that into the number of particles and the chunk size.

The policy in ``choose_settings`` is PROVISIONAL (to be decided): GPU -> the paper's 16,384 particles; CPU -> 1,024
particles; chunk size 2,048 on a GPU and 256 on a CPU, reduced if the estimated memory does not fit. Every value can
be overridden on the command line or in ``ProtocolUCB(...)``.
"""
from __future__ import annotations

import os
import platform
from dataclasses import dataclass, asdict


def limit_cpu_threads(max_cores: int = 32) -> None:
    """On machines with more than 64 cores, OpenBLAS inside JAX can fail; restrict this process to ``max_cores``
    cores. Call before JAX runs (no effect elsewhere)."""
    if hasattr(os, "sched_getaffinity") and len(os.sched_getaffinity(0)) > 64:
        cores = sorted(os.sched_getaffinity(0))[:max_cores]
        os.sched_setaffinity(0, cores)
        os.environ.setdefault("OPENBLAS_NUM_THREADS", str(max_cores))


@dataclass
class Machine:
    backend: str
    devices: list
    device_memory_gb: list
    cpu_cores: int
    memory_gb: float
    system: str


def describe() -> Machine:
    import jax

    devices = jax.devices()
    mem = []
    for d in devices:
        try:
            stats = d.memory_stats() or {}
            mem.append(round(stats.get("bytes_limit", 0) / 2**30, 1) or None)
        except Exception:
            mem.append(None)
    try:
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        memory = float("nan")
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return Machine(jax.default_backend(), [str(d) for d in devices], mem, cores, round(memory, 1), platform.system())


def bytes_per_particle(library, n_observations: int) -> float:
    """Rough working memory of one particle in one likelihood evaluation (float64): the kernel matrices of every
    hidden type, the terminal inputs, and the observation and cross-covariance matrices."""
    c = library.compiled
    hidden = sum((c.segment[t][1] - c.segment[t][0]) ** 2 for t in c.hidden_types)
    n_pad = max(8, 1 << (max(n_observations, 1) - 1).bit_length())
    return 8.0 * (3 * hidden + c.n_candidates * (c.terminal_input_dim + n_pad + 2) + 2 * n_pad**2)


@dataclass
class Settings:
    n_particles: int
    chunk_size: int
    reason: str


def choose_settings(library, n_observations: int = 40, machine: Machine | None = None) -> Settings:
    """PROVISIONAL policy (see the module docstring)."""
    m = machine or describe()
    gpu = m.backend in ("gpu", "cuda", "rocm", "tpu")
    particles, chunk = (16384, 2048) if gpu else (1024, 256)
    budget_gb = (m.device_memory_gb[0] if gpu and m.device_memory_gb and m.device_memory_gb[0] else
                 (m.memory_gb if m.memory_gb == m.memory_gb else 8.0)) * 0.5
    per = bytes_per_particle(library, n_observations)
    while chunk > 16 and per * chunk * 4 > budget_gb * 2**30:  # x4: proposal, gradients of XLA temporaries
        chunk //= 2
    particles = max(chunk, (particles // chunk) * chunk)
    reason = (f"{'GPU' if gpu else 'CPU'}: {particles} particles, chunk {chunk} "
              f"(~{per * chunk * 4 / 2**20:.0f} MB per chunk of a {budget_gb:.1f} GB budget) [provisional policy]")
    return Settings(particles, chunk, reason)


def as_dict(m: Machine) -> dict:
    return asdict(m)
