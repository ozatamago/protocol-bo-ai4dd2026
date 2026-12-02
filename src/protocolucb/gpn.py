"""Gaussian-process network of a compiled protocol library (JAX).

One particle is a whitened latent vector ``xi`` (standard normal under the prior) that holds the values of every
hidden (non-terminal) operation type at the input points where the library evaluates it. The values of a hidden type
are ``L @ xi_segment``, where ``L`` is the Cholesky factor of the type's kernel matrix over all its input points; the
points are added block by block in topological order, so that a block whose inputs depend on upstream values is
factorised incrementally, which is exactly the Cholesky factor of the full matrix. The terminal operations are not
part of the particle: given the hidden values, the terminal outputs are a Gaussian process, and the likelihood of the
observations and the posterior moments of every candidate are computed exactly (Rao-Blackwellisation), as in the
paper.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular

from .library import CompiledLibrary

jax.config.update("jax_enable_x64", True)


def _rbf(x1: jnp.ndarray, x2: jnp.ndarray, amplitude: float, lengthscales: np.ndarray) -> jnp.ndarray:
    a = x1 / lengthscales
    b = x2 / lengthscales
    sq = jnp.sum(a * a, 1)[:, None] + jnp.sum(b * b, 1)[None, :] - 2.0 * a @ b.T
    return amplitude**2 * jnp.exp(-0.5 * jnp.maximum(sq, 0.0))


def _rbf_np(x1: np.ndarray, x2: np.ndarray, amplitude: float, lengthscales: np.ndarray) -> np.ndarray:
    d = (x1[:, None, :] - x2[None, :, :]) / lengthscales
    return amplitude**2 * np.exp(-0.5 * np.sum(d * d, axis=-1))


class GPNetwork:
    """Pure functions of one particle for a compiled library (vectorise them with ``jax.vmap``)."""

    def __init__(self, compiled: CompiledLibrary, noise_std: float, jitter: float = 1e-8,
                 intermediate_noise_std: float | None = None):
        self.c = compiled
        self.noise_variance = float(noise_std) ** 2
        self.intermediate_variance = float(noise_std if intermediate_noise_std is None else intermediate_noise_std) ** 2
        self.jitter = float(jitter)
        c = compiled
        self.lengthscales = [t.lengthscales(c.type_input_dim[i]) for i, t in enumerate(c.types)]
        # Static prefix of each hidden type: the blocks whose inputs are conditions only, factorised once.
        self.static_chol: dict[int, np.ndarray] = {}
        self.static_inputs: dict[int, np.ndarray] = {}
        for ti in c.hidden_types:
            static_blocks = [b for b in c.blocks_of_type[ti] if c.blocks[b].static]
            if static_blocks:
                x = np.concatenate([c.blocks[b].conditions for b in static_blocks], axis=0)
                k = _rbf_np(x, x, c.types[ti].amplitude, self.lengthscales[ti]) + self.jitter * np.eye(len(x))
                self.static_chol[ti] = np.linalg.cholesky(k)
                self.static_inputs[ti] = x
        # Terminal kernel parameters, one row per flat candidate (padded to the largest terminal input dimension).
        dmax = c.terminal_input_dim
        self.term_amp = np.array([c.types[t].amplitude for t in c.terminal_type])
        ls = np.ones((c.n_rows, dmax))
        for t in np.unique(c.terminal_type):
            d = c.type_input_dim[t]
            ls[c.terminal_type == t, :d] = self.lengthscales[t]
        self.term_ls = ls

    # ------------------------------------------------------------------ prior pushforward
    def hidden_values(self, xi: jnp.ndarray) -> list[jnp.ndarray]:
        """Values of every block (list indexed by block) for one particle."""
        c = self.c
        values: list[jnp.ndarray | None] = [None] * len(c.blocks)
        # running state per hidden type: inputs so far, Cholesky factor so far, whitened values so far
        state: dict[int, tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, int]] = {}
        for ti in c.hidden_types:
            start, _ = c.segment[ti]
            if ti in self.static_chol:
                L = jnp.asarray(self.static_chol[ti])
                n = L.shape[0]
                seg = xi[start : start + n]
                state[ti] = (jnp.asarray(self.static_inputs[ti]), L, seg, start + n)
            else:
                state[ti] = (None, None, None, start)
        static_seen: dict[int, int] = {ti: 0 for ti in c.hidden_types}
        for b, blk in enumerate(c.blocks):
            ti = blk.type_index
            x_old, L_old, xi_old, cursor = state[ti]
            if blk.static:
                Lfull = jnp.asarray(self.static_chol[ti])
                lo = static_seen[ti]
                hi = lo + blk.n_points
                start = c.segment[ti][0]
                values[b] = Lfull[lo:hi, :hi] @ xi[start : start + hi]
                static_seen[ti] = hi
                continue
            parent_vals = [values[q][blk.parent_index[:, j]][:, None] for j, q in enumerate(blk.parents)]
            x_new = jnp.concatenate(parent_vals + [jnp.asarray(blk.conditions)], axis=1)
            xi_new = xi[cursor : cursor + blk.n_points]
            amp, ls = c.types[ti].amplitude, self.lengthscales[ti]
            k_nn = _rbf(x_new, x_new, amp, ls) + self.jitter * jnp.eye(blk.n_points)
            if x_old is None:
                L_new = jnp.linalg.cholesky(k_nn)
                v = L_new @ xi_new
                state[ti] = (x_new, L_new, xi_new, cursor + blk.n_points)
            else:
                k_on = _rbf(x_old, x_new, amp, ls)
                l21t = solve_triangular(L_old, k_on, lower=True)  # (n_old, n_new)
                L22 = jnp.linalg.cholesky(k_nn - l21t.T @ l21t)
                v = l21t.T @ xi_old + L22 @ xi_new
                n_old = L_old.shape[0]
                top = jnp.concatenate([L_old, jnp.zeros((n_old, blk.n_points))], axis=1)
                bottom = jnp.concatenate([l21t.T, L22], axis=1)
                state[ti] = (jnp.concatenate([x_old, x_new], 0), jnp.concatenate([top, bottom], 0),
                             jnp.concatenate([xi_old, xi_new]), cursor + blk.n_points)
            values[b] = v
        return values

    def terminal_inputs(self, xi: jnp.ndarray, values=None) -> jnp.ndarray:
        """Input of the terminal operation at every terminal row (pair and objective), ``(n_rows, terminal_input_dim)``."""
        c = self.c
        if values is None:
            values = self.hidden_values(xi) if c.latent_dim else []
        rows = []
        for k, parents in enumerate(c.terminal_parent_blocks):
            pidx = c.terminal_parent_index[k]
            cols = [values[q][pidx[:, j]][:, None] for j, q in enumerate(parents)] + [jnp.asarray(c.terminal_conditions[k])]
            z = jnp.concatenate(cols, axis=1) if cols else jnp.zeros((0, 0))
            pad = c.terminal_input_dim - z.shape[1]
            if pad:
                z = jnp.concatenate([z, jnp.zeros((z.shape[0], pad))], axis=1)
            rows.append(z)
        return jnp.concatenate(rows, axis=0)

    # ------------------------------------------------------------------ terminal layer (exact given xi)
    def _observation_factor(self, z, obs_idx, y, mask):
        """Cholesky factor of the noisy kernel at the observations (masked rows are identity) and alpha."""
        zo = z[obs_idx]
        k = self._terminal_kernel(zo, zo, obs_idx, obs_idx)
        m = mask[:, None] & mask[None, :]
        k = jnp.where(m, k, 0.0) + jnp.diag(jnp.where(mask, self.noise_variance + self.jitter, 1.0))
        L = jnp.linalg.cholesky(k)
        alpha = solve_triangular(L, jnp.where(mask, y, 0.0), lower=True)
        return L, alpha

    def _terminal_kernel(self, z1, z2, i1, i2):
        """Terminal kernel between candidates ``i1`` (inputs ``z1``) and ``i2`` (inputs ``z2``); different terminal
        types are independent."""
        ls = jnp.asarray(self.term_ls)[i1]  # equal for both arguments whenever their types are equal
        t = jnp.asarray(self.c.terminal_type)
        amp = jnp.asarray(self.term_amp)
        sq = jnp.sum((z1[:, None, :] - z2[None, :, :]) ** 2 / (ls[:, None, :] ** 2), axis=-1)
        k = amp[i1][:, None] * amp[i2][None, :] * jnp.exp(-0.5 * sq)
        return jnp.where(t[i1][:, None] == t[i2][None, :], k, 0.0)

    def hidden_vector(self, values) -> jnp.ndarray:
        """All hidden block values concatenated (indexed by ``ProtocolLibrary.hidden_point``)."""
        return jnp.concatenate(values) if values else jnp.zeros(0)

    def loglik(self, xi, obs_idx, y, mask, int_idx=None, int_y=None, int_mask=None):
        """Log likelihood of the observations given the hidden values (up to a constant): the exact marginal
        likelihood of the terminal observations, plus Gaussian terms for observed intermediate (hidden) values
        (``int_*``: index into ``hidden_vector``, value, mask; noise variance ``intermediate_noise_std**2``)."""
        values = self.hidden_values(xi) if self.c.latent_dim else []
        z = self.terminal_inputs(xi, values)
        L, alpha = self._observation_factor(z, obs_idx, y, mask)
        ll = -0.5 * jnp.sum(alpha * alpha) - jnp.sum(jnp.log(jnp.diag(L)))
        if int_idx is not None and self.c.latent_dim:
            h = self.hidden_vector(values)[int_idx]
            ll = ll - 0.5 * jnp.sum(jnp.where(int_mask, (int_y - h) ** 2, 0.0)) / self.intermediate_variance
        return jnp.where(jnp.isfinite(ll), ll, -jnp.inf)

    def moments(self, xi, obs_idx, y, mask, *unused):
        """Posterior mean and variance of the noiseless terminal output at every flat candidate, given xi.
        (Intermediate observations act through the particle weights only.)"""
        z = self.terminal_inputs(xi)
        L, alpha = self._observation_factor(z, obs_idx, y, mask)
        all_idx = jnp.arange(self.c.n_rows)
        k_co = self._terminal_kernel(z, z[obs_idx], all_idx, obs_idx)
        k_co = jnp.where(mask[None, :], k_co, 0.0)
        v = solve_triangular(L, k_co.T, lower=True)  # (n_obs, n_candidates)
        mean = v.T @ alpha
        var = jnp.asarray(self.term_amp) ** 2 - jnp.sum(v * v, axis=0)
        return mean, jnp.maximum(var, 0.0)

    def sample_prior(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """One draw of the whole network from the prior: ``(xi, f)`` with ``f`` the terminal output at every terminal
        row (``library.compiled.row_of`` maps pairs and objectives to rows; with one objective, rows are pairs)."""
        xi = rng.normal(size=self.c.latent_dim)
        z = np.asarray(self.terminal_inputs(jnp.asarray(xi)))
        idx = np.arange(self.c.n_rows)
        k = np.asarray(self._terminal_kernel(jnp.asarray(z), jnp.asarray(z), idx, idx))
        f = np.linalg.cholesky(k + self.jitter * np.eye(len(k))) @ rng.normal(size=len(k))
        return xi, f
