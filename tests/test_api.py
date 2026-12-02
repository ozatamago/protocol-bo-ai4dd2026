"""Tests of the protocolucb API (CPU)."""
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax.numpy as jnp
import numpy as np
import pytest

from protocolucb import Node, OperationType, Protocol, ProtocolLibrary, ProtocolUCB, grid, load_labcode
from protocolucb.gpn import GPNetwork

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))
sys.path.insert(0, str(ROOT / "experiments"))


def chain(name, *types, x=np.linspace(-1, 1, 6)):
    nodes = [Node("n0", types[0], conditions=("x",))]
    for k, t in enumerate(types[1:], start=1):
        nodes.append(Node(f"n{k}", t, parents=(f"n{k - 1}",)))
    return Protocol(name, nodes, nodes[-1].id, {"x": x})


# ---------------------------------------------------------------------------- library
def test_validation_errors():
    with pytest.raises(ValueError, match="both as terminal and as non-terminal"):
        ProtocolLibrary([chain("p", "A", "R"), chain("q", "R", "S")])
    with pytest.raises(ValueError, match="input dimensions"):
        ProtocolLibrary([chain("p", "A", "R"), Protocol("q", [Node("a", "A", conditions=("x", "y")), Node("r", "R", parents=("a",))],
                                                       "r", {"x": [0, 1], "y": [0, 1]})])
    with pytest.raises(ValueError, match="cycle"):
        ProtocolLibrary([Protocol("p", [Node("a", "A", parents=("b",), conditions=("x",)), Node("b", "B", parents=("a",)),
                                        Node("r", "R", parents=("b",))], "r", {"x": [0.0]})])
    with pytest.raises(ValueError, match="without candidates"):
        ProtocolLibrary([Protocol("p", [Node("a", "A", conditions=("z",)), Node("r", "R", parents=("a",))], "r", {"x": [0.0]})])


def test_shared_points_are_evaluated_once():
    x = np.linspace(-1, 1, 5)
    lib = ProtocolLibrary([chain("p1", "A", "B", "R", x=x), chain("p2", "A", "C", "R", x=x)])
    c = lib.compiled
    sizes = {c.types[t].name: c.segment[t][1] - c.segment[t][0] for t in c.hidden_types}
    assert sizes == {"A": 5, "B": 5, "C": 5}  # A is shared by both protocols at the same conditions
    assert lib.n_candidates == 10 and lib.flat_index("p2", 3) == 8 and lib.unflatten(8) == ("p2", 3)


def test_duplicate_condition_rows_are_merged():
    cand = grid(x=[0.0, 1.0], y=[0.0, 1.0, 2.0])  # 6 rows; node A only uses x -> 2 distinct points
    p = Protocol("p", [Node("a", "A", conditions=("x",)), Node("r", "R", parents=("a",), conditions=("y",))], "r", cand)
    c = ProtocolLibrary([p]).compiled
    assert c.latent_dim == 2


def test_labcode_loader():
    candidates = {name: grid(insert_vector_ratio=[1.0, 3.0], **{k: [1.0, 2.0]}, voltage_kv=[1.5, 1.8])
                  for name, k in [("golden_gate", "cycles"), ("gibson", "incubation_min"), ("yeast_assembly", "recovery_h")]}
    lib = load_labcode(sorted(p for p in (ROOT / "examples" / "dna_assembly").glob("*.yaml") if not p.name.endswith(".conditions.yaml")), candidates)
    p = lib.protocol("gibson")
    assert [n.id for n in p.nodes] == ["mix", "assembly", "electroporation", "culture", "sequencing"]  # labware handling removed
    by_id = {n.id: n for n in p.nodes}
    assert by_id["mix"].parents == () and by_id["mix"].conditions == ("insert_vector_ratio",)
    assert by_id["electroporation"].parents == ("assembly",) and by_id["electroporation"].conditions == ("voltage_kv",)
    assert p.output == "sequencing"
    names = {t.name for t in lib.compiled.types}
    assert {"Mix", "Electroporation", "Culture", "Sequencing", "GibsonAssembly"} <= names
    mix = [t for t in lib.compiled.hidden_types if lib.compiled.types[t].name == "Mix"][0]
    assert lib.compiled.segment[mix][1] - lib.compiled.segment[mix][0] == 2  # one Mix map, shared by the 3 protocols


# ---------------------------------------------------------------------------- inference
def test_exact_gaussian_process_without_hidden_operations():
    x = np.linspace(-1, 1, 7)
    lib = ProtocolLibrary([Protocol("p", [Node("r", "R", conditions=("x",))], "r", {"x": x})], [OperationType("R", 0.8, 0.4)])
    opt = ProtocolUCB(lib, noise_std=0.1)
    data = [(1, 0.3), (4, -0.2), (6, 0.5)]
    opt.observe_many([("p", i, y) for i, y in data])
    mean, sd = opt.posterior()
    k = lambda a, b: 0.8**2 * np.exp(-0.5 * (a[:, None] - b[None, :]) ** 2 / 0.4**2)
    xo, yo = x[[i for i, _ in data]], np.array([y for _, y in data])
    kinv = np.linalg.inv(k(xo, xo) + 0.01 * np.eye(3))
    ref_mean = k(x, xo) @ kinv @ yo
    ref_var = 0.64 - np.einsum("ij,jk,ik->i", k(x, xo), kinv, k(x, xo))
    np.testing.assert_allclose(mean, ref_mean, atol=1e-7)
    np.testing.assert_allclose(sd, np.sqrt(ref_var), atol=1e-6)


def test_particle_posterior_matches_importance_sampling():
    """Posterior means of the particle approximation (with resampling and pCN moves) agree with importance
    sampling from the prior with many particles."""
    x = np.linspace(-1, 1, 6)
    lib = ProtocolLibrary([chain("p1", "A", "B", "R", x=x), chain("p2", "A", "C", "R", x=x)],
                          [OperationType("A", 0.7, 1.0), OperationType("B"), OperationType("C"), OperationType("R")])
    net = GPNetwork(lib.compiled, noise_std=0.1)
    rng = np.random.default_rng(0)
    _, truth = net.sample_prior(rng)
    obs = [("p1", 1), ("p1", 4), ("p2", 2), ("p2", 5), ("p1", 2)]
    data = [(p, i, truth[lib.flat_index(p, i)] + 0.1 * rng.normal()) for p, i in obs]
    opt = ProtocolUCB(lib, noise_std=0.1, n_particles=4096, seed=1)
    for d in data:
        opt.observe(*d)
    assert opt.n_resample >= 1
    mean, sd = opt.posterior()
    # reference: self-normalised importance sampling with 2**17 prior particles
    ref = ProtocolUCB(lib, noise_std=0.1, n_particles=2**17, chunk_size=4096, ess_fraction=0.0, seed=2)
    ref.observe_many(data)
    ref_mean, ref_sd = ref.posterior()
    w = ref._weights()
    assert 1.0 / np.sum(w**2) > 500  # enough effective particles for a reference
    np.testing.assert_allclose(mean, ref_mean, atol=0.05)
    np.testing.assert_allclose(sd, ref_sd, atol=0.05)


def test_ucb_rule_and_recommendation():
    x = np.linspace(-1, 1, 5)
    lib = ProtocolLibrary([Protocol("p", [Node("r", "R", conditions=("x",))], "r", {"x": x})])
    opt = ProtocolUCB(lib, noise_std=0.1)
    opt.observe("p", 2, 1.0)
    mean, sd = opt.posterior()
    ucb = mean + np.sqrt(np.log(1 + 2.0)) * sd
    ucb[2] = -np.inf  # observed pairs are not proposed again
    assert opt.suggest().index == int(np.argmax(ucb))
    assert opt.recommend().index == int(np.argmax(mean)) == 2


# ---------------------------------------------------------------------------- the paper's model
def test_pbw16_generative_model_equals_the_paper():
    """With the same standard-normal draws, the API's network reproduces the paper's PB-W16 objective draw
    (u15_protocol_bandits.draw_pbw16_teacher): the hidden-layer outputs and the terminal objective of all 1,024
    protocol-condition pairs."""
    from pbw16 import pbw16_library, warped_grid
    import u11_exact_gpn_ucb_initial_design as base
    import u15_protocol_bandits as bandits
    import u15_protocol_backend as backend

    x = warped_grid()
    lib = pbw16_library(x)
    assert lib.compiled.latent_dim == 2 * 64 + 8 * 128  # the paper's state width for M10 (18 G)
    seed = 41000000 + 100000 * 106 + 10 * 3  # replicate 3 of PB-W16 (seed_protocol of run_config.json)
    truth, noise, penultimate, _ = bandits.draw_pbw16_teacher(base, x, backend.ProtocolLibrarySpec(), 1e-8, seed, seed + 1, 0.1)
    rng = np.random.default_rng(seed)
    xi = rng.normal(size=lib.compiled.latent_dim)  # same stream: f_A, f_B, then C1..C8 (128 each)
    net = GPNetwork(lib.compiled, noise_std=0.1)
    z = np.asarray(net.terminal_inputs(jnp.asarray(xi)))[:, 0]
    np.testing.assert_allclose(z, penultimate, rtol=0, atol=1e-7)  # rounding: blockwise vs one-shot Cholesky
    idx = np.arange(lib.n_candidates)
    k = np.asarray(net._terminal_kernel(jnp.asarray(z[:, None]), jnp.asarray(z[:, None]), idx, idx))
    f = base.stable_cholesky(k, 1e-8)[0] @ rng.normal(size=lib.n_candidates)
    np.testing.assert_allclose(f, truth, rtol=0, atol=1e-7)


def test_readme_example():
    """The Python example of the README runs (with a simulated laboratory and few particles)."""
    readme = (ROOT / "README.md").read_text()
    code = readme.split("**In Python:**\n\n```python\n", 1)[1].split("```", 1)[0]
    code = code.replace("n_particles=4096", "n_particles=64, pcn_steps=8").replace("range(20)", "range(3)")
    rng = np.random.default_rng(0)
    namespace = {"run_in_the_lab": lambda protocol, conditions: float(rng.normal())}
    exec(code, namespace)
    assert namespace["optimizer"].n_observations == 4
    assert namespace["best"].protocol in ("golden_gate", "gibson")


# ---------------------------------------------------------------------------- intermediate observations
def diamond_library():
    sys.path.insert(0, str(ROOT / "validation"))
    from branch_merge import library

    return library()


def test_hidden_point_addresses_the_node_value():
    lib = diamond_library()
    net = GPNetwork(lib.compiled, noise_std=0.1)
    xi = np.random.default_rng(0).normal(size=lib.compiled.latent_dim)
    values = net.hidden_values(jnp.asarray(xi))
    h = np.asarray(net.hidden_vector(values))
    c = lib.compiled
    # Prep depends on x only: candidates with the same x (different t) share one value
    p = lib.protocol("diamond")
    same_x = [i for i in range(p.n_candidates) if p.candidates["x"][i] == p.candidates["x"][0]]
    assert len({h[lib.hidden_point("diamond", i, "prep")] for i in same_x}) == 1
    # the chain's Prep is the same block as the diamond's Prep (shared operation, same conditions)
    assert lib.hidden_point("chain", 4, "prep") == lib.hidden_point("diamond", 4, "prep")
    with pytest.raises(ValueError):
        lib.hidden_point("diamond", 0, "measure")  # the terminal node is observed without node=


def test_intermediate_observations_match_importance_sampling_and_inform():
    lib = diamond_library()
    net = GPNetwork(lib.compiled, noise_std=0.1)
    rng = np.random.default_rng(3)
    xi, truth = net.sample_prior(rng)
    h = np.asarray(net.hidden_vector(net.hidden_values(jnp.asarray(xi))))
    terminal = [("diamond", 1, truth[lib.flat_index("diamond", 1)] + 0.1 * rng.normal()),
                ("chain", 7, truth[lib.flat_index("chain", 7)] + 0.1 * rng.normal())]
    inter = [("diamond", i, h[lib.hidden_point("diamond", i, "heat")] + 0.1 * rng.normal(), "heat") for i in (4, 10)]
    inter += [("diamond", 13, h[lib.hidden_point("diamond", 13, "wash")] + 0.1 * rng.normal(), "wash")]
    opt = ProtocolUCB(lib, noise_std=0.1, n_particles=4096, seed=1)
    for d in terminal + inter:
        opt.observe(*d)
    ref = ProtocolUCB(lib, noise_std=0.1, n_particles=2**17, chunk_size=4096, ess_fraction=0.0, seed=2)
    ref.observe_many(terminal + inter)
    assert 1.0 / np.sum(ref._weights() ** 2) > 300
    (m, s), (rm, rs) = opt.posterior(), ref.posterior()
    np.testing.assert_allclose(m, rm, atol=0.06)
    np.testing.assert_allclose(s, rs, atol=0.06)
    only_terminal = ProtocolUCB(lib, noise_std=0.1, n_particles=4096, seed=1)
    only_terminal.observe_many(terminal)
    assert s.mean() < only_terminal.posterior()[1].mean()  # intermediate data reduce the uncertainty
