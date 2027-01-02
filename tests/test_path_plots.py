"""Path figures: the rollout that keeps all states, and noise paths that share the inputs of A0."""

import json
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from sigssfm import evaluate
from sigssfm.config import ROOT, resolve
from sigssfm.flowmap import Correction, make_map
from sigssfm.inputs import ARMS, N_LEGENDRE, draw, n_inputs
from sigssfm.keys import derive
from sigssfm.nets import split
from sigssfm.problems import make_problem
from sigssfm.signature import strat
from sigssfm.train import build_problem

sys.path.insert(0, str(ROOT / "scripts"))
from path_plots import Map, load_map, main, map_states, redraw, same_inputs  # noqa: E402


@pytest.mark.parametrize("name", ["A0", "A0p", "B"])
def test_map_states_end_where_the_evaluation_ends(name):
    problem, arm = make_problem("vehicle", c=1.0), ARMS[name]
    q = n_inputs(arm, 2)
    net = Correction.create(problem, np.zeros(q), np.ones(q), width=8, depth=1, last_scale=1.0, key=derive(0, "test", 1))
    psi = make_map(problem)[1]
    w = jax.random.normal(derive(0, "test", 2), (32 * 8, 64, 2), jnp.float64) / 8
    raw = draw("legendre", w, N_LEGENDRE).reshape(32, 8, -1).astype(jnp.float32)
    x0 = problem.start(derive(0, "test", 3), 32)
    ends = evaluate.make_rollout(problem, arm, psi)(net, x0, raw)
    for K in (1, 2, 4, 8):
        X = map_states(Map(problem, arm, net, psi, {}), x0, raw, K)
        assert X.shape == (32, K + 1, 3)
        np.testing.assert_allclose(X[:, 0], x0)
        np.testing.assert_allclose(X[:, -1], ends[K], atol=1e-6)


def test_redraw_keeps_the_inputs_and_varies_the_area():
    """Averaged over paths, the area that N coefficients miss has variance 1 / (2N - 1)."""
    w = jax.random.normal(derive(0, "test", 4), (200, 256, 2), jnp.float64) / 16
    new = eqx.filter_vmap(lambda k, x: redraw(k, x, 3, 200))(jax.random.split(derive(0, "test", 5), 200), w)
    np.testing.assert_allclose(strat.legendre(new[7], 3), jnp.broadcast_to(strat.legendre(w[7:8], 3), (200, 3, 2)), atol=1e-12)
    var = jnp.var(strat.area_of_polygon(new), axis=1, ddof=1).mean()
    assert abs(float(var) - 1 / 5) < 0.015


def test_same_inputs_gives_every_arm_the_same_noise_paths():
    """With networks that return zero only the known step is left. It reads the area in B and in E, which store the noise in
    different forms, so their end points agree path by path. A0 puts its estimate in place of the area: one point for all."""
    problem, maps = make_problem("vehicle", c=1.0), {}
    for name in ("A0", "B", "E"):
        q = n_inputs(ARMS[name], 2)
        net = Correction.create(problem, np.zeros(q), np.ones(q), width=8, depth=1, key=derive(0, "test", 7))
        net = jax.tree.map(lambda v: jnp.zeros_like(v) if eqx.is_array(v) else v, net)
        maps[1.0, name] = Map(problem, ARMS[name], net, make_map(problem)[1], {})
    w = jax.random.normal(derive(0, "test", 8), (8, 64, 2), jnp.float64) / 8
    data = {1.0: (np.asarray(problem.start(derive(0, "test", 9), 1)), np.asarray(draw("legendre", w, N_LEGENDRE))[None], None)}
    D = same_inputs(maps, data, 1.0, derive(0, "test", 10), 50, m=128, arms=("A0", "B", "E"))
    np.testing.assert_allclose(D["A0"], np.broadcast_to(D["A0"][:1], (50, 2)), atol=1e-6)
    assert np.std(D["B"], axis=0).max() > 0.01
    np.testing.assert_allclose(D["E"], D["B"], atol=1e-5)


@pytest.mark.parametrize("args,folder", [([], "vehicle-odd_even-h__A0"), (["--runs", "vehicle-odd_even"], "vehicle-odd_even__A0")])
def test_missing_runs_are_named(tmp_path, args, folder):
    """The figures show the main protocol unless told otherwise, and say which runs they need."""
    with pytest.raises(SystemExit, match=folder):
        main(["--results", str(tmp_path), *args])


@pytest.mark.parametrize("over,seen", [([], "h"), (["net.step_input=null"], "sqrt_log")], ids=["main protocol", "stages 1 to 3"])
def test_a_run_is_loaded_with_its_own_network_settings(tmp_path, over, seen):
    """The networks are rebuilt from the config of the run. Without the key step_input they see sqrt h and log h."""
    small = ["net.width=8", "net.depth=1", "noise.n_paths=512", "noise.small_steps=32", *over]
    cfg = resolve([ROOT / "configs" / "base.yaml", ROOT / "configs" / "vehicle" / "default.yaml"], small)
    q = n_inputs(ARMS["B"], 2)
    net = Correction.create(build_problem(cfg), np.zeros(q), np.ones(q), 8, 1, step_input=seen, key=derive(0, "test", 6))
    (tmp_path / "ckpt").mkdir()
    eqx.tree_serialise_leaves(tmp_path / "ckpt" / "teacher.eqx", split(net)[0])
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    (tmp_path / "final.json").write_text(json.dumps({"K": {"4": {"error": 0.1}}}))
    m = load_map(tmp_path, {})
    assert m.net.step_input == seen and m.stored == {4: 0.1}
    np.testing.assert_array_equal(m.net.f.layers[0].weight, net.f.layers[0].weight)
