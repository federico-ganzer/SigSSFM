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


def test_even_part_starts_at_first_order_after_an_euler_step():
    """An Euler step leaves out the terms with two noise factors, which are even and of order h. The odd part keeps h^(3/2)."""
    h, p, arm = 0.01, Vehicle(), ARMS["B"]
    plain, split = (_parts(p, arm, {"small_step": "euler", **m}, h) for m in ({}, {"split": "odd_even"}))  # the plain one has h for both
    assert float(jnp.abs(plain[0]).max()) > 1e-6 and float(jnp.abs(plain[1]).max()) > 1e-6
    np.testing.assert_allclose(split[0], h**0.5 * plain[0], atol=1e-9)
    np.testing.assert_allclose(split[1], plain[1], atol=1e-9)


def test_unknown_map_options_are_refused():
    p, arm = Vehicle(), ARMS["B"]
    for option, value in (("split", "odd"), ("form", "free"), ("small_step", "heun")):
        with pytest.raises(ValueError, match=value):
            phi, _ = map_from_config(p, arm, {"small_step": "second_order", option: value})
            phi(jnp.zeros((1, 3)), jnp.ones(1), jnp.zeros((1, 2)), jnp.zeros((1, 1)))
    with pytest.raises(ValueError, match="split"):  # SSFM's map has no odd and even part
        map_from_config(p, arm, {"small_step": "euler", "form": "ssfm", "split": "odd_even"})


SSFM = {"small_step": "euler", "form": "ssfm"}


@pytest.mark.parametrize("p", [Vehicle(), Magnet()], ids=lambda p: p.name)
def test_ssfm_map_has_nothing_written_in(p):
    """Psi moves x by h f + sqrt(h) G zeta_0, with f and G from the networks alone. Silent networks leave x where it is."""
    arm = ARMS["A0"]
    net, _, x, (zeta0, alpha, z) = _setup(p, arm)
    _, psi = map_from_config(p, arm, SSFM)
    for h in (0.01, 1.0):
        f, G = jax.vmap(net.parts)(x, jnp.full((len(x),), h), z)
        move = h * f + h**0.5 * jnp.einsum("nij,nj->ni", G, zeta0)
        assert float(jnp.abs(f).max()) > 1e-3 and float(jnp.abs(G).max()) > 1e-3
        np.testing.assert_allclose(psi(net, x, jnp.full((len(x),), h), zeta0, alpha, z), jax.vmap(p.compose)(x, move), atol=1e-12)
    silent = jax.tree.map(lambda v: 0 * v if eqx.is_array(v) else v, net)
    np.testing.assert_allclose(psi(silent, x, jnp.ones(len(x)), zeta0, alpha, z), x, atol=1e-15)


def test_ssfm_map_is_matched_to_the_euler_step_without_the_area():
    p, arm = Vehicle(), ARMS["A0"]
    _, _, x, (zeta0, alpha, _) = _setup(p, arm)
    phi, _ = map_from_config(p, arm, SSFM)
    x = x + 0.3
    want = x + 0.01 * jax.vmap(p.V0)(x) + 0.1 * jnp.einsum("nij,nj->ni", jax.vmap(p.V)(x), zeta0)  # Ito and Stratonovich agree here
    np.testing.assert_allclose(phi(x, jnp.full((len(x),), 0.01), zeta0, alpha), want, atol=1e-14)
    np.testing.assert_array_equal(phi(x, jnp.ones(len(x)), zeta0, alpha), phi(x, jnp.ones(len(x)), zeta0, alpha + 1))


def test_ssfm_map_learns_the_step_it_is_matched_to():
    """Matching alone, some hundred updates at a fixed state, with nothing written in. Only the whole increment is determined: for given z the
    loss sees G zeta_0 and not G."""
    import optax

    p, arm, n = Magnet(), ARMS["A0"], 256
    net, _, _, _ = _setup(p, arm)
    phi, psi = map_from_config(p, arm, SSFM)
    x, h = jnp.broadcast_to(p.start(jax.random.key(5), 1), (n, 3)), jnp.full((n,), 1e-3)
    opt = optax.adam(3e-3)
    state = opt.init(eqx.filter(net, eqx.is_array))

    def loss(net, zeta):
        a = (x, h, zeta[:, 0], jnp.zeros((n, 3)))
        return jnp.mean(jnp.sum((psi(net, *a, zeta.reshape(n, -1)) - phi(*a)) ** 2, axis=1) / h)

    @eqx.filter_jit
    def update(net, state, key):
        value, g = eqx.filter_value_and_grad(loss)(net, jax.random.normal(key, (n, 3, 3), jnp.float64))
        step, state = opt.update(g, state)
        return eqx.apply_updates(net, step), state, value

    values = []
    for k in jax.random.split(jax.random.key(6), 300):
        net, state, value = update(net, state, k)
        values.append(float(value))
    assert np.mean(values[-10:]) < 0.01 * values[0]
