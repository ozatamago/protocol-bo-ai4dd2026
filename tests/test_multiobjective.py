"""Several objectives: observations per objective, posterior shape, RS-UCB / EHVI suggestions, Pareto utilities."""
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "validation"))
from multiobjective import library  # noqa: E402

from protocolucb import ProtocolUCB  # noqa: E402
from protocolucb.optimizer import hypervolume, hypervolume_improvement, non_dominated  # noqa: E402


def test_pareto_utilities():
    p = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.4, 0.4]])
    assert non_dominated(p).tolist() == [True, True, True, False]
    assert hypervolume(p, np.zeros(2)) == pytest.approx(0.25)  # points on the reference boundary add nothing
    assert hypervolume(p, -np.ones(2)) == pytest.approx(3.25)
    y = np.array([[0.6, 0.6], [0.2, 0.2], [2.0, 0.1]])
    hvi = hypervolume_improvement(y, p, np.zeros(2))
    brute = [hypervolume(np.vstack([p, yy]), np.zeros(2)) - 0.25 for yy in y]
    assert np.allclose(hvi, brute)
    p3 = np.array([[1.0, 1.0, 1.0]])
    assert hypervolume(p3, np.zeros(3)) == pytest.approx(1.0)


@pytest.fixture(scope="module")
def lib():
    return library()


def test_rows(lib):
    assert lib.objectives == ("yield", "purity")
    c = lib.compiled
    assert c.row_of.shape == (lib.n_candidates, 2) and c.n_rows == 2 * lib.n_candidates
    assert len(np.unique(c.row_of)) == c.n_rows


@pytest.mark.parametrize("acq", ["rs-ucb", "ehvi"])
def test_suggest(lib, acq):
    opt = ProtocolUCB(lib, noise_std=0.1, n_particles=128, pcn_steps=8, seed=0)
    opt.observe("diamond", 7, {"yield": 0.3, "purity": -0.2})
    opt.observe("chain", 7, [0.1, 0.4])
    opt.observe("chain", 3, {"yield": 0.0})  # one objective missing
    opt.observe("diamond", 2, 0.5, node="heat")  # intermediate
    assert opt.n_observations == 3
    mean, sd = opt.posterior()
    assert mean.shape == (lib.n_candidates, 2) and np.all(sd >= 0)
    s = opt.suggest(acquisition=acq)
    assert lib.flat_index(s.protocol, s.index) not in opt.obs_pairs
    assert len(s.mean) == 2
    front = opt.pareto_set()
    assert front and all(len(f.mean) == 2 for f in front)
    with pytest.raises(ValueError):
        opt.recommend()
    with pytest.raises(ValueError):
        opt.observe("chain", 1, 0.3)  # a scalar with two objectives
