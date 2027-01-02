"""Benchmark systems: brackets, constraints, and the order of the known step."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sigssfm.flowmap import make_map
from sigssfm.problems import Magnet, Pilot, SDE, Vehicle, make_problem, problem_key
from sigssfm.sde.simulate import heun_path
from sigssfm.signature import strat as st

X = jnp.asarray(np.random.default_rng(0).standard_normal((50, 3)))


def _bracket_norms(p, x):
    return jax.vmap(lambda y: sum(jnp.sum(p.bracket(y, i, j) ** 2) for i, j in st.pairs(p.d)) ** 0.5)(x)


@pytest.mark.parametrize("c", [0.0, 0.5, 1.0])
def test_vehicle_bracket(c):
    p = Vehicle(c=c)
    np.testing.assert_allclose(_bracket_norms(p, X), c * p.sigma_v * p.sigma_w, atol=1e-12)
    np.testing.assert_allclose(jax.vmap(lambda y: jnp.linalg.norm(p.V(y)[:, 0]))(X), p.sigma_v)  # noise size does not depend on c


def test_magnet_bracket_and_length():
    p = Magnet()
    m = p.start(jax.random.key(0), 50)
    np.testing.assert_allclose(_bracket_norms(p, m), 2**0.5 * p.nu**2, rtol=1e-12)
    z, a = X, X[::-1]
    out = jax.vmap(lambda x, z, a: p.compose(x, p.small_step(x, 1.0, z, a)))(m, z, a)
    np.testing.assert_allclose(jnp.linalg.norm(out, axis=1), 1.0, atol=1e-14)


def test_magnet_start_is_equilibrium():
    """The solver leaves the start distribution unchanged: E m_z^2 = int z^2 e^{z^2} / int e^{z^2} = 0.4292."""
    p = Magnet()
    m0 = p.start(jax.random.key(1), 20_000)
    dW = jax.random.normal(jax.random.key(2), (20_000, 64, 3), jnp.float64) * (p.T / 64) ** 0.5
    m1 = heun_path(p, m0, dW, p.T / 64)
    assert float(jnp.mean(m0[:, 2] ** 2)) == pytest.approx(0.4292, abs=0.008)
    assert float(jnp.mean(m1[:, 2] ** 2)) == pytest.approx(0.4292, abs=0.010)


def test_pilot_brackets():
    curl, grad = Pilot(), Pilot(field="gradient")
    want = 1 / jnp.cosh(X[:, 0]) ** 2 + 1 / jnp.cosh(X[:, 1]) ** 2
    np.testing.assert_allclose(jax.vmap(lambda y: curl.bracket(y, 1, 2))(X)[:, 2], want, rtol=1e-12)
    np.testing.assert_allclose(_bracket_norms(grad, X), 0.0, atol=1e-12)


def test_magnet_rotation_equals_the_generic_step():
    """One rotation and the generic second-order step differ by O(h^{3/2})."""
    p = Magnet()
    m = p.start(jax.random.key(3), 50)
    gap = []
    for h in (1e-2, 1e-4):
        a = jax.vmap(lambda x, z, al: p.compose(x, p.small_step(x, h, z, al)))(m, X, X[::-1])
        b = jax.vmap(lambda x, z, al: x + SDE.small_step(p, x, h, z, al))(m, X, X[::-1])
        gap.append(float(jnp.sqrt(jnp.mean(jnp.sum((a - b) ** 2, axis=1)))))
    assert np.log10(gap[0] / gap[1]) / 2 == pytest.approx(1.5, abs=0.05)


@pytest.mark.parametrize("problem", [Vehicle(), Magnet(), Pilot()], ids=lambda p: p.name)
def test_order_of_the_known_step(problem):
    """One-step error against a fine solver on the same noise: order 3/2 with the area, order 1 without."""
    phi, _ = make_map(problem)
    n, m = 4000, 128
    w = jax.random.normal(jax.random.key(4), (n, m, problem.d), jnp.float64) / m**0.5
    x0 = problem.start(jax.random.key(5), n)
    zeta0, alpha = w.sum(axis=1), st.area_of_polygon(w)
    e = jnp.asarray(problem.err)
    err = {}
    for h in (0.04, 0.0025):
        ref = heun_path(problem, x0, w * h**0.5, h / m)
        for name, a in (("area", alpha), ("none", 0 * alpha)):
            gap = (phi(x0, jnp.full((n,), h), zeta0, a) - ref)[:, e]
            err[name, h] = float(jnp.sqrt(jnp.mean(jnp.sum(gap**2, axis=1))))
    order = {k: np.log(err[k, 0.04] / err[k, 0.0025]) / np.log(16) for k in ("area", "none")}
    assert order["area"] == pytest.approx(1.5, abs=0.12)
    assert order["none"] == pytest.approx(1.0, abs=0.08)


@pytest.mark.parametrize("problem", [Vehicle(), Magnet(), Pilot()], ids=lambda p: p.name)
def test_order_of_the_euler_step(problem):
    """One-step error of order h, so strong order 1/2 over a path: the area is missing, and no area is read."""
    phi, _ = make_map(problem, "euler")
    n, m = 4000, 128
    w = jax.random.normal(jax.random.key(6), (n, m, problem.d), jnp.float64) / m**0.5
    x0 = problem.start(jax.random.key(7), n)
    zeta0, alpha, e = w.sum(axis=1), st.area_of_polygon(w), jnp.asarray(problem.err)
    err = []
    for h in (0.04, 0.0025):
        hh = jnp.full((n,), h)
        gap = (phi(x0, hh, zeta0, alpha) - heun_path(problem, x0, w * h**0.5, h / m))[:, e]
        err.append(float(jnp.sqrt(jnp.mean(jnp.sum(gap**2, axis=1)))))
        np.testing.assert_array_equal(phi(x0, hh, zeta0, alpha), phi(x0, hh, zeta0, alpha + 1))
    assert np.log(err[0] / err[1]) / np.log(16) == pytest.approx(1.0, abs=0.08)


def test_euler_step_of_the_magnet_is_a_rotation():
    """By h times the angular velocity of the drift plus nu times the increments of the noise. The length stays 1."""
    p = Magnet()
    m = p.start(jax.random.key(8), 50)
    out = jax.vmap(lambda x, z: p.compose(x, p.euler_step(x, 2.0, z)))(m, X)
    np.testing.assert_allclose(jnp.linalg.norm(out, axis=1), 1.0, atol=1e-14)
    np.testing.assert_allclose(jax.vmap(lambda x, z: p.euler_step(x, 2.0, z) - 2.0 * p.spin(x))(m, X), p.nu * 2**0.5 * X, atol=1e-13)


def test_registry_and_key():
    assert make_problem("vehicle", c=0.5) == Vehicle(c=0.5)
    assert problem_key(Vehicle(c=1)) == problem_key(Vehicle(c=1.0)) == "vehicle(T=1, c=1, sigma_v=0.5, sigma_w=1.0472)"
