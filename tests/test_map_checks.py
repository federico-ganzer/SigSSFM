"""Checks on trained maps: what each change puts in place of the noise of the own path, and what is measured."""

import csv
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
from sigssfm.flowmap import Correction, map_from_config
from sigssfm.inputs import ARMS, N_LEGENDRE, draw, n_inputs, n_pairs
from sigssfm.keys import derive
from sigssfm.nets import split
from sigssfm.problems import make_problem
from sigssfm.signature import strat
from sigssfm.train import build_problem, standardisation

sys.path.insert(0, str(ROOT / "scripts"))
import map_checks as mc  # noqa: E402
from path_plots import N_SCALE, Map  # noqa: E402

MAIN = {"small_step": "second_order", "split": "odd_even"}
N = 48


def _map(name, system="vehicle", scale=1.0):
    """A map with random networks. scale 0: networks that return zero, which leaves the known step."""
    problem, arm = make_problem(system), ARMS[name]
    q = n_inputs(arm, problem.d)
    net = Correction.create(problem, np.zeros(q), np.ones(q), width=8, depth=1, last_scale=1.0, step_input="h", key=derive(0, "test", 1))
    net = jax.tree.map(lambda v: scale * v if eqx.is_array(v) else v, net)
    return Map(problem, arm, net, map_from_config(problem, arm, MAIN)[1], {})


def _noise(m, family=None, seed=2):
    """Start states and raw inputs of the 8 finest steps of N paths."""
    d = m.problem.d
    w = jax.random.normal(derive(0, "test", seed), (N * 8, 64, d), jnp.float64) / 8
    return m.problem.start(derive(0, "test", 3), N), np.asarray(draw(family or m.arm.family, w, N_LEGENDRE).reshape(N, 8, -1).astype(jnp.float32))


def _ends(m, x0, raw, change="own"):
    return mc.rollout(m, x0, raw, mc.CHANGES[change], derive(0, "test", 4), batch=20)


def _same(a, b, atol=1e-6):
    return all(np.allclose(a[K], b[K], atol=atol) for K in evaluate.KS)


@pytest.mark.parametrize("name,system", [("A0", "vehicle"), ("B", "magnet"), ("D", "vehicle"), ("E", "magnet")])
def test_own_noise_gives_the_end_points_of_the_evaluation(name, system):
    m = _map(name, system)
    x0, raw = _noise(m)
    assert _same(_ends(m, x0, raw), evaluate.make_rollout(m.problem, m.arm, m.psi)(m.net, x0, raw))


def test_other_path_means_all_steps_of_one_other_path():
    """Path i keeps its start state and takes the noise of the path before it, at every number of steps."""
    m = _map("B", "magnet")
    x0, raw = _noise(m)
    shifted = np.concatenate([np.roll(raw[i : i + 20], 1, axis=0) for i in range(0, N, 20)])  # within each batch
    assert _same(_ends(m, x0, raw, "other path"), _ends(m, x0, shifted))
    assert not _same(_ends(m, x0, raw, "other path"), _ends(m, x0, raw), atol=1e-2)


def test_other_path_in_the_networks_leaves_the_known_step():
    silent, m = _map("B", scale=0.0), _map("B")
    x0, raw = _noise(m)
    assert _same(_ends(silent, x0, raw, "other path, networks"), _ends(silent, x0, raw))
    assert not _same(_ends(m, x0, raw, "other path, networks"), _ends(m, x0, raw), atol=1e-2)


@pytest.mark.parametrize("system", ["vehicle", "magnet"])
def test_estimate_replaces_the_area_everywhere(system):
    """With the estimate, B no longer depends on the area of the path. With silent networks it is A0's known step."""
    m = _map("B", system)
    x0, raw = _noise(m)
    p = n_pairs(m.problem.d)
    wrong = raw.copy()
    wrong[..., -p:] += 1.0
    assert _same(_ends(m, x0, raw, "estimate"), _ends(m, x0, wrong, "estimate"))
    assert not _same(_ends(m, x0, raw), _ends(m, x0, wrong), atol=1e-2)
    assert _same(_ends(_map("B", system, 0.0), x0, raw, "estimate"), _ends(_map("A0", system, 0.0), x0, raw))


def test_estimate_in_one_place_only():
    """With silent networks, the estimate in the known step is the whole change, and the estimate in the networks is none."""
    silent, m = _map("B", scale=0.0), _map("B")
    x0, raw = _noise(m)
    assert _same(_ends(silent, x0, raw, "estimate, known step"), _ends(silent, x0, raw, "estimate"))
    assert _same(_ends(silent, x0, raw, "estimate, networks"), _ends(silent, x0, raw))
    ends = [_ends(m, x0, raw, c)[4] for c in ("own", "estimate", "estimate, known step", "estimate, networks")]
    assert min(np.abs(a - b).max() for i, a in enumerate(ends) for b in ends[:i]) > 1e-4


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("rule", ["redrawn", "drawn"])
def test_new_areas_have_the_law_of_the_area(rule, d):
    """Same variance, same best estimate, and nothing in common with the own path beyond its coefficients."""
    n = 40_000
    w = jax.random.normal(derive(0, "test", 5), (n, 64, d), jnp.float64) / 8
    raw = draw("legendre", w, N_LEGENDRE)
    own, est, new = (mc.RULES[k](derive(0, "test", 6), raw, d) for k in ("own", "estimate", rule))
    assert float(jnp.var(new)) == pytest.approx(1.0, abs=0.04)
    missed = 1 / 5 - (1 / 64 if rule == "redrawn" else 0)  # a path of m straight pieces has 1 / m less
    assert float(jnp.mean((new - est) ** 2)) == pytest.approx(missed, abs=0.006)
    assert abs(float(jnp.mean((new - est) * (own - est)))) < 0.005


def test_law_of_the_end_points():
    """Two end points per start. Moved by a vector: the distance is its length along each direction, averaged, and the variance stays.
    Stretched: the variance changes by the square."""
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(5000, 2)), rng.normal(size=(5000, 2))
    step, angles = np.array([0.3, 0.4]), np.pi * np.arange(4) / 4
    want = np.abs(np.cos(angles) * step[0] + np.sin(angles) * step[1]).mean()
    got = mc.law(X + step, Y + step, X, Y, 2.0)
    assert got["distance_pct"] == pytest.approx(100 * want / 2.0, rel=1e-9) and got["variance_pct"] == pytest.approx(0.0, abs=1e-9)
    assert mc.law(1.1 * X, 1.1 * Y, X, Y, 2.0)["variance_pct"] == pytest.approx(21.0)
    assert mc.law(rng.permutation(X), Y, X, Y, 2.0)["distance_pct"] == 0
    assert len(mc.directions(3)) == 13 and np.allclose(np.linalg.norm(mc.directions(3), axis=1), 1)


def test_second_true_end_points_pair_the_own_start_with_the_noise_of_another_path():
    """The known step with the same start states and the same shifted noise must come close to them."""
    m = _map("B", "magnet", 0.0)
    test = evaluate.TestSet(m.problem, 2000, 256)
    true = mc.other_ends(m.problem, test, 2000)
    near = mc.rollout(m, test.x0, np.roll(test.raw(m.arm), evaluate.BLOCK, axis=0), mc.CHANGES["own"], derive(0, "test", 4))[8]
    rms = lambda gap: float((gap**2).sum(1).mean() ** 0.5)  # noqa: E731
    assert rms(near - true) < 0.35 * test.spread < 0.5 * rms(test.xT - true)


@pytest.fixture
def results(tmp_path):
    """One finished run of B with random networks, its errors stored as a run stores them, on the small cached test set."""
    small = ["arm=B", "net.width=8", "net.depth=1", "noise.n_paths=512", "noise.small_steps=32", "test.n_paths=2000", "test.fine_steps=256"]
    cfg = resolve([ROOT / "configs" / "base.yaml", ROOT / "configs" / "vehicle" / "default.yaml"], [*small, "problem.c=1.0"])
    problem, arm = build_problem(cfg), ARMS["B"]
    from sigssfm.noise import noise_bank

    scaling = standardisation(arm, noise_bank(0, arm.family, arm.N, min(N_SCALE, 512), 32, 2), 2)
    net = Correction.create(problem, *scaling, **cfg["net"], key=derive(0, "test", 7))
    test = evaluate.TestSet(problem, 2000, 256, cfg["test"]["seed"])
    err = evaluate.path_errors(evaluate.end_states(evaluate.make_rollout(problem, arm, map_from_config(problem, arm, cfg["map"])[1]), net, test, arm), test)
    run = tmp_path / "vehicle-odd_even-h__B" / "c1" / "seed0"
    (run / "ckpt").mkdir(parents=True)
    eqx.tree_serialise_leaves(run / "ckpt" / "teacher.eqx", split(net)[0])
    (run / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    K = {str(k): {"error": e, "error_pct": 100 * e / test.spread, "floor_pct": 1.0} for k, e in err.items()}
    (run / "final.json").write_text(json.dumps({"K": K, "spread": test.spread, "status": "done"}), encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("check,changes", [("noise", 3), ("area", 4), ("draw", 4)])
def test_a_check_writes_one_row_per_change_and_number_of_steps(results, check, changes):
    assert mc.main([check, "--results", str(results), "--systems", "vehicle c=1", "--arms", "B", "--seeds", "0", "--paths", "2000"]) == 0
    with open(results / "checks" / f"{check}_vehicle-c1.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 * changes and {r["change"] for r in rows} == set(mc.CHECKS[check])


def test_a_map_that_misses_its_stored_error_is_refused(results):
    f = results / "vehicle-odd_even-h__B" / "c1" / "seed0" / "final.json"
    rec = json.loads(f.read_text(encoding="utf-8"))
    rec["K"]["4"]["error_pct"] *= 1.2
    f.write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(SystemExit, match="reloaded map"):
        mc.main(["noise", "--results", str(results), "--systems", "vehicle c=1", "--arms", "B", "--seeds", "0", "--paths", "2000"])
    assert not (results / "checks").exists()


def test_price_of_a_path():
    """4 map steps against 24 solver steps. Extra cost per drift evaluation at which both cost the same: the map has 4 of them, the solver 24."""
    t = {"map step B": 2.0, "solver step": 0.1, "3 coefficients, area by the short rule": 0.5, "increments, area by the short rule": 0.3}
    given, drawn = mc.price({k: (0.0, v, 9.9) for k, v in t.items()}, 4, 24.0)
    assert given == pytest.approx((8.0, 2.4, 5.6 / 20)) and drawn == pytest.approx((10.0, 9.6, 0.4 / 20))


def test_every_part_is_timed():
    """Map steps, solver step, drift, network and drawing, for one system, in microseconds per path."""
    m = _map("B")
    t = mc.timings({"B": m}, n=256, rounds=3)
    assert set(t) == {"map step B", "network call B", "solver step", "drift", *mc.DRAWINGS}
    assert all(0 < low <= mid <= high for low, mid, high in t.values())


@pytest.mark.parametrize("d", [2, 3])
def test_drawings_have_the_inputs_of_a_step(d):
    """The short rule and the finely simulated path give the same numbers of inputs: 3 coefficients per channel and the areas.
    The solver needs the increments and the areas only."""
    shapes = {k: f(derive(0, "test", 8), 16, d).shape for k, f in mc.DRAWINGS.items()}
    q = 3 * d + n_pairs(d)
    assert shapes["3 coefficients"] == (16, 3 * d) and shapes["increments, area by the short rule"] == (16, d + n_pairs(d))
    assert shapes["3 coefficients, area by the short rule"] == shapes["3 coefficients, area of a fine path"] == (16, q)
    assert shapes["words to level 3 of a fine path"] == (16, strat.n_words(d))
