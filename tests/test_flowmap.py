"""The map: its small-step limit, its constraint, and the loss."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sigssfm.config import ROOT, resolve
from sigssfm.flowmap import Correction, make_map, map_from_config
from sigssfm.inputs import ARMS, draw, n_inputs, read
from sigssfm.problems import Magnet, Vehicle
from sigssfm.train import make_loss, state_pool

BASE = resolve([ROOT / "configs" / "base.yaml"])


def _setup(problem, arm, n=64, seed=0, sign=1.0):
    q = n_inputs(arm, problem.d)
    net = Correction.create(problem, np.zeros(q), np.ones(q), last_scale=1.0, key=jax.random.key(seed))
    w = jax.random.normal(jax.random.key(seed + 1), (n, 64, problem.d), jnp.float64) / 8
    raw = draw(arm.family, sign * w, arm.N)
    x = problem.start(jax.random.key(seed + 2), n)
    return net, raw, x, read(arm, raw, problem.d)


@pytest.mark.parametrize("small_step,power", [("second_order", 1.5), ("euler", 1.0)])
def test_correction_vanishes_with_the_step(small_step, power):
    """Psi - Phi = h^power (f + G zeta_0), so the known step is the small-step limit."""
    p, arm = Vehicle(), ARMS["B"]
    net, raw, x, (zeta0, alpha, z) = _setup(p, arm)
    phi, psi = make_map(p, small_step)
    size = []
    for h in (1e-2, 1e-4):
        hh = jnp.full((x.shape[0],), h)
        size.append(float(jnp.linalg.norm(psi(net, x, hh, zeta0, alpha, z) - phi(x, hh, zeta0, alpha))))
    assert np.log10(size[0] / size[1]) / 2 == pytest.approx(power, abs=0.1)


def test_magnet_map_keeps_unit_length():
    p, arm = Magnet(), ARMS["E"]
    net, raw, x, (zeta0, alpha, z) = _setup(p, arm)
    _, psi = make_map(p)
    out = psi(net, x, jnp.full((x.shape[0],), 4.0), zeta0, alpha, z)
    np.testing.assert_allclose(jnp.linalg.norm(out, axis=1), 1.0, atol=1e-13)


def test_no_gradient_through_the_teacher():
    p, arm = Vehicle(), ARMS["B"]
    cfg = {**BASE, "arm": "B"}
    cfg["optim"] = {**cfg["optim"], "batch": 64}
    net, raw, _, _ = _setup(p, arm, n=256)
    pool = state_pool(p, 0, 256, 4, 32)
    loss, _ = make_loss(p, arm, cfg)
    g_net, g_teacher = eqx.filter_grad(lambda nets: loss(*nets, jax.random.key(9), raw, pool)[0])((net, net))
    size = lambda t: sum(float(jnp.abs(a).sum()) for a in jax.tree.leaves(eqx.filter(t, eqx.is_array)))  # noqa: E731
    assert size(g_net) > 0 and size(g_teacher) == 0


def _parts(p, arm, cfg_map, h):
    """Odd and even part, under reversal of the noise, of what the map adds to the known step."""
    net, raw, x, (zeta0, alpha, z) = _setup(p, arm)
    _, _, _, (zeta0_r, alpha_r, z_r) = _setup(p, arm, sign=-1.0)
    phi, psi = map_from_config(p, arm, cfg_map)
    hh = jnp.full((x.shape[0],), h)
    a = psi(net, x, hh, zeta0, alpha, z) - phi(x, hh, zeta0, alpha)
    b = psi(net, x, hh, zeta0_r, alpha_r, z_r) - phi(x, hh, zeta0_r, alpha_r)
    return (a - b) / 2, (a + b) / 2


@pytest.mark.parametrize("name", list(ARMS))
def test_odd_even_split_moves_only_the_even_part_to_second_order(name):
    """Same network: the odd part keeps the factor h^(3/2), the even part gets h^2."""
    h = 0.01
    plain, split = (_parts(Vehicle(), ARMS[name], {"small_step": "second_order", **m}, h) for m in ({}, {"split": "odd_even"}))
    assert float(jnp.abs(plain[0]).max()) > 1e-6 and float(jnp.abs(plain[1]).max()) > 1e-6
    np.testing.assert_allclose(split[0], plain[0], atol=1e-9)
    np.testing.assert_allclose(split[1], h**0.5 * plain[1], atol=1e-9)


def test_unknown_or_undefined_splits_are_refused():
    p, arm = Vehicle(), ARMS["B"]
    with pytest.raises(ValueError, match="split"):
        map_from_config(p, arm, {"small_step": "second_order", "split": "odd"})
    with pytest.raises(ValueError, match="split"):
        map_from_config(p, arm, {"small_step": "euler", "split": "odd_even"})


def test_split_map_keeps_unit_length_and_gets_gradients():
    p, arm = Magnet(), ARMS["B"]
    net, raw, x, (zeta0, alpha, z) = _setup(p, arm, n=256)
    cfg = {**BASE, "arm": "B", "map": {"small_step": "second_order", "split": "odd_even"}, "optim": {**BASE["optim"], "batch": 64}}
    loss, psi = make_loss(p, arm, cfg)
    out = psi(net, x, jnp.full((x.shape[0],), 4.0), zeta0, alpha, z)
    np.testing.assert_allclose(jnp.linalg.norm(out, axis=1), 1.0, atol=1e-13)
    plain = make_map(p)[1](net, x, jnp.full((x.shape[0],), 4.0), zeta0, alpha, z)
    assert float(jnp.abs(out - plain).max()) > 1e-3  # make_loss reads the switch
    g = eqx.filter_grad(lambda n: loss(n, net, jax.random.key(9), raw, state_pool(p, 0, 256, 4, 32))[0])(net)
    assert all(bool(jnp.isfinite(a).all()) for a in jax.tree.leaves(eqx.filter(g, eqx.is_array)))


@pytest.mark.parametrize("option,features", [({}, lambda h: [h**0.5, np.log(h) / 3]), ({"step_input": "h"}, lambda h: [h])], ids=["without the key", "h"])
def test_what_the_networks_see_of_the_step_length(option, features):
    """h itself with step_input = "h", the main protocol. sqrt(h) and log(h) / 3 without the key, as in stages 1 to 3. The state comes before it, the noise inputs after it."""
    p, h, x, z = Vehicle(), 0.01, np.array([0.3, -0.2, 1.1]), np.array([0.5, -1.0, 2.0])
    net = Correction.create(p, np.zeros(3), np.ones(3), **option, key=jax.random.key(0))
    seen = jnp.array([*x[list(p.net)], *features(h), *z], jnp.float32)
    np.testing.assert_allclose(net(jnp.asarray(x), jnp.asarray(h), jnp.zeros(p.d), jnp.asarray(z)), net.f(seen), rtol=1e-6)


def test_unknown_step_inputs_are_refused():
    with pytest.raises(ValueError, match="step_input"):
        Correction.create(Vehicle(), np.zeros(3), np.ones(3), step_input="log", key=jax.random.key(0))
