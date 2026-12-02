"""ProtocolUCB: sequential choice of protocol-condition pairs with a shared Gaussian-process network.

The posterior over the hidden operation maps is represented by weighted particles (whitened latent vectors). After
each observation the weights are updated with the exact (Rao-Blackwellised) likelihood; when the effective sample
size falls below ``ess_fraction`` of the particles, the particles are resampled and moved by blocked
preconditioned Crank-Nicolson (pCN) Metropolis steps, one block per hidden operation type, with the step size of each
block adapted every ``pcn_segment_length`` steps toward an acceptance rate of 0.23. The next pair maximises
``mean + c_n * sd`` with ``c_n = sqrt(log(n + 2))`` (``n`` observations so far) among the pairs not yet observed, and
the recommendation is the pair with the largest posterior mean. These are the settings of the paper (Section 2 and
Appendix B; ``pcn_mode="segment-blocked"``, 48 pCN steps, ESS fraction 0.65).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .gpn import GPNetwork
from .library import ProtocolLibrary

TARGET_ACCEPTANCE = 0.23
BETA_MIN, BETA_MAX = 0.002, 0.5


@dataclass(frozen=True)
class Suggestion:
    """A protocol-condition pair."""

    protocol: str
    index: int
    conditions: dict[str, float]
    mean: float
    sd: float


def c_schedule(n_observations: int) -> float:
    """UCB coefficient of the paper, ``sqrt(log(n + 2))``."""
    return math.sqrt(math.log(n_observations + 2.0))


class ProtocolUCB:
    """Bayesian optimization over a protocol library.

    Parameters
    ----------
    library: the protocol library (operation types, protocols, candidate conditions).
    noise_std: standard deviation of the Gaussian observation noise of the terminal output.
    n_particles: number of particles (the paper used 16,384 on one GPU).
    pcn_steps, pcn_segment_length, ess_fraction, initial_beta: settings of the particle approximation.
    chunk_size: particles processed at once (memory); ``n_particles`` must be a multiple of it.
    seed: seed of the particle approximation.
    """

    def __init__(self, library: ProtocolLibrary, *, noise_std: float = 0.1, n_particles: int = 4096,
                 pcn_steps: int = 48, pcn_segment_length: int = 8, ess_fraction: float = 0.65,
                 initial_beta: float = 0.3, jitter: float = 1e-8, chunk_size: int | None = None, seed: int = 0,
                 intermediate_noise_std: float | None = None):
        if pcn_steps % pcn_segment_length:
            raise ValueError("pcn_steps must be a multiple of pcn_segment_length")
        self.library = library
        self.net = GPNetwork(library.compiled, noise_std=noise_std, jitter=jitter,
                             intermediate_noise_std=intermediate_noise_std)
        c = library.compiled
        self.exact = c.latent_dim == 0
        self.n_particles = 1 if self.exact else int(n_particles)
        self.chunk = min(self.n_particles, chunk_size or 1024)
        if self.n_particles % self.chunk:
            raise ValueError(f"n_particles={self.n_particles} must be a multiple of chunk_size={self.chunk}")
        self.pcn_steps, self.segment_length, self.ess_fraction = pcn_steps, pcn_segment_length, ess_fraction
        self.rng = np.random.default_rng(seed)
        self.key = jax.random.PRNGKey(int(self.rng.integers(2**31)))
        self.particles = jnp.asarray(self.rng.normal(size=(self.n_particles, c.latent_dim)))
        self.logw = np.zeros(self.n_particles)
        self.loglik = np.zeros(self.n_particles)
        self.blocks = [c.segment[t] for t in c.hidden_types]
        self.betas = np.full(len(self.blocks), float(initial_beta))
        self.obs_idx: list[int] = []
        self.obs_y: list[float] = []
        self.int_idx: list[int] = []  # observed intermediate values (index into the hidden vector)
        self.int_y: list[float] = []
        self.n_resample = 0
        self.last_acceptance: np.ndarray | None = None
        self._compiled: dict[tuple[str, int], object] = {}

    # ------------------------------------------------------------------ public API
    @property
    def n_observations(self) -> int:
        return len(self.obs_idx)

    def observe(self, protocol: str, condition: int | Mapping[str, float], y: float, node: str | None = None) -> None:
        """Add the measured terminal output ``y`` of ``protocol`` at ``condition`` (candidate index or dict).

        With ``node``, ``y`` is a measurement of that intermediate (non-terminal) operation's output instead, with
        noise s.d. ``intermediate_noise_std`` (default ``noise_std``); it informs the shared operation models. Only
        the terminal output is optimised.
        """
        self.observe_many([(protocol, condition, y, node)])

    def observe_many(self, data) -> None:
        """Add several observations ``[(protocol, condition, y[, node]), ...]`` and update the posterior once."""
        for item in data:
            protocol, condition, y = item[:3]
            node = item[3] if len(item) > 3 else None
            if node is None or node == self.library.protocol(protocol).output:
                self.obs_idx.append(self.library.flat_index(protocol, condition))
                self.obs_y.append(float(y))
            else:
                self.int_idx.append(self.library.hidden_point(protocol, condition, node))
                self.int_y.append(float(y))
        self._update()

    def posterior(self) -> tuple[np.ndarray, np.ndarray]:
        """Posterior mean and standard deviation of the noiseless terminal output at every flat candidate."""
        obs = self._padded()
        mean_i, var_i = self._call("moments", obs)(self.particles, *obs)
        mean_i, var_i = np.asarray(mean_i), np.asarray(var_i)
        w = self._weights()
        mean = w @ mean_i
        var = w @ (var_i + mean_i**2) - mean**2
        return mean, np.sqrt(np.maximum(var, 0.0))

    def posterior_by_protocol(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        mean, sd = self.posterior()
        out, off = {}, self.library.compiled.protocol_offsets
        for k, p in enumerate(self.library.protocols):
            out[p.name] = (mean[off[k]: off[k] + p.n_candidates], sd[off[k]: off[k] + p.n_candidates])
        return out

    def suggest(self, protocols: list[str] | None = None) -> Suggestion:
        """Next pair: the largest ``mean + c_n * sd`` among the pairs not yet observed (optionally within ``protocols``)."""
        mean, sd = self.posterior()
        ucb = mean + c_schedule(self.n_observations) * sd
        allowed = self._mask(protocols)
        allowed[np.asarray(self.obs_idx, dtype=int)] = False
        if not allowed.any():
            raise RuntimeError("every candidate pair has been observed")
        flat = int(np.flatnonzero(allowed)[np.argmax(ucb[allowed])])
        return self._suggestion(flat, mean, sd)

    def recommend(self, protocol: str | None = None) -> Suggestion:
        """The pair with the largest posterior mean (within ``protocol`` if given)."""
        mean, sd = self.posterior()
        allowed = self._mask([protocol] if protocol else None)
        flat = int(np.flatnonzero(allowed)[np.argmax(mean[allowed])])
        return self._suggestion(flat, mean, sd)

    # ------------------------------------------------------------------ particle approximation
    def _update(self) -> None:
        if self.exact:
            return
        obs = self._padded()
        new_ll = np.asarray(self._call("loglik", obs)(self.particles, *obs))
        self.logw = self.logw + new_ll - self.loglik
        self.loglik = new_ll
        w = self._weights()
        ess = 1.0 / np.sum(w**2)
        if ess < self.ess_fraction * self.n_particles:
            self._resample(w)
            self._rejuvenate(obs)

    def _resample(self, w: np.ndarray) -> None:
        n = self.n_particles
        positions = (self.rng.random() + np.arange(n)) / n
        index = np.minimum(np.searchsorted(np.cumsum(w), positions), n - 1)
        self.particles = self.particles[index]
        self.loglik = self.loglik[index]
        self.logw = np.zeros(n)
        self.n_resample += 1

    def _rejuvenate(self, obs) -> None:
        segment = self._call("segment", obs)
        acc_all = []
        ll = jnp.asarray(self.loglik)
        for _ in range(self.pcn_steps // self.segment_length):
            self.key, sub = jax.random.split(self.key)
            self.particles, ll, acc = segment(self.particles, ll, sub, jnp.asarray(self.betas), *obs)
            acc = np.asarray(acc)
            acc_all.append(acc)
            self.betas = np.clip(self.betas * np.exp(0.5 * (acc - TARGET_ACCEPTANCE)), BETA_MIN, BETA_MAX)
        self.loglik = np.asarray(ll)
        self.last_acceptance = np.mean(acc_all, axis=0)

    # ------------------------------------------------------------------ jitted kernels
    def _call(self, name: str, obs):
        key = (name,) + tuple(a.shape[0] for a in obs)
        if key not in self._compiled:
            self._compiled[key] = getattr(self, f"_build_{name}")()
        return self._compiled[key]

    def _chunked(self, fn):
        """Apply a per-particle function to all particles, ``chunk`` particles at a time."""
        P, chunk = self.n_particles, self.chunk

        def run(X, *args):
            Xc = X.reshape(P // chunk, chunk, X.shape[-1])
            out = jax.lax.map(lambda xc: jax.vmap(lambda x: fn(x, *args))(xc), Xc)
            return jax.tree_util.tree_map(lambda a: a.reshape((P,) + a.shape[2:]), out)

        return run

    def _build_loglik(self):
        return jax.jit(self._chunked(self.net.loglik))

    def _build_moments(self):
        return jax.jit(self._chunked(self.net.moments))

    def _build_segment(self):
        """``pcn_segment_length`` blocked pCN sweeps at fixed step sizes; returns the acceptance rate of each block."""
        loglik_all = self._chunked(self.net.loglik)
        blocks, P, length = self.blocks, self.n_particles, self.segment_length

        def segment(X, ll, key, betas, *obs):
            def sweep(carry, step_key):
                X, ll = carry
                accs = []
                for k, (a, b) in enumerate(blocks):
                    step_key, k1, k2 = jax.random.split(step_key, 3)
                    beta = betas[k]
                    moved = jnp.sqrt(1.0 - beta**2) * X[:, a:b] + beta * jax.random.normal(k1, (P, b - a))
                    prop = X.at[:, a:b].set(moved)
                    ll_prop = loglik_all(prop, *obs)
                    accept = jnp.log(jax.random.uniform(k2, (P,))) < ll_prop - ll
                    X = jnp.where(accept[:, None], prop, X)
                    ll = jnp.where(accept, ll_prop, ll)
                    accs.append(jnp.mean(accept))
                return (X, ll), jnp.stack(accs)

            (X, ll), accs = jax.lax.scan(sweep, (X, ll), jax.random.split(key, length))
            return X, ll, jnp.mean(accs, axis=0)

        return jax.jit(segment)

    # ------------------------------------------------------------------ helpers
    def _padded(self):
        def pad(ix, vals):
            n, cap = len(ix), 8
            while cap < n:
                cap *= 2
            idx, y, mask = np.zeros(cap, dtype=np.int64), np.zeros(cap), np.zeros(cap, dtype=bool)
            idx[:n], y[:n], mask[:n] = ix, vals, True
            return jnp.asarray(idx), jnp.asarray(y), jnp.asarray(mask)

        return pad(self.obs_idx, self.obs_y) + pad(self.int_idx, self.int_y)

    def _weights(self) -> np.ndarray:
        lw = self.logw - np.max(self.logw)
        w = np.exp(lw)
        return w / w.sum()

    def _mask(self, protocols) -> np.ndarray:
        allowed = np.zeros(self.library.n_candidates, dtype=bool)
        names = protocols or [p.name for p in self.library.protocols]
        off = self.library.compiled.protocol_offsets
        for name in names:
            k = self.library.protocol_index(name)
            allowed[off[k]: off[k] + self.library.protocols[k].n_candidates] = True
        return allowed

    def _suggestion(self, flat: int, mean: np.ndarray, sd: np.ndarray) -> Suggestion:
        name, i = self.library.unflatten(flat)
        return Suggestion(name, i, self.library.protocol(name).candidate(i), float(mean[flat]), float(sd[flat]))
