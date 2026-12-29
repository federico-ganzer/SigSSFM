"""Path simulation: block structure of the random stream (carried over), Euler-Maruyama with
state-dependent noise, and the Stratonovich solver against it."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sigssfm.keys import derive
from sigssfm.problems import Vehicle
from sigssfm.sde.simulate import euler_scan, heun_path, simulate_paths, uniform_grid, zero_drift


def _paths(M, block):
    x0 = jnp.zeros(1, jnp.float64)
    return simulate_paths(zero_drift, 1.0, x0, 0.1, 10, derive(0, "test", 0), M, block=block)


@pytest.mark.parametrize("M", [100, 125, 250])
def test_fewer_paths_are_prefix(M):
    """M paths are the first M of the block stream, also when M is not a multiple of the block."""
    big, p = _paths(500, 100), _paths(M, 100)
    assert p.X.shape[0] == p.XT.shape[0] == M
    assert jnp.array_equal(p.dW, big.dW[:M]) and jnp.array_equal(p.XT, big.XT[:M])


def test_euler_and_heun_agree_on_state_dependent_noise():
    """Euler-Maruyama of the Ito form and Heun of the Stratonovich form converge to the same path."""
    p, M = Vehicle(), 2000
    ito = lambda x: p.V0(x) + 0.5 * p.second_order(x, jnp.eye(2))  # noqa: E731
    gaps = []
    for n in (64, 1024):
        XT, _, dW = euler_scan(lambda X, s: jax.vmap(ito)(X), lambda X, s: jax.vmap(p.V)(X), jnp.zeros((M, 3)),
                               uniform_grid(1.0, n), derive(0, "test", 1), M, emit=lambda X, s, ds, w: w, channels=2)  # fmt: skip
        ref = heun_path(p, jnp.zeros((M, 3)), jnp.swapaxes(dW, 0, 1), 1.0 / n)
        gaps.append(float(jnp.sqrt(jnp.mean(jnp.sum((XT - ref) ** 2, axis=1)))))
    assert gaps[1] < 0.03  # spread of the end point is about 1
    assert np.log(gaps[0] / gaps[1]) / np.log(16) == pytest.approx(0.5, abs=0.15)  # Euler has strong order 1/2


def test_heun_path_records_states():
    p = Vehicle()
    dW = jax.random.normal(jax.random.key(0), (5, 16, 2), jnp.float64) / 4
    XT, X = heun_path(p, jnp.zeros((5, 3)), dW, 1 / 16, every=4)
    assert X.shape == (5, 5, 3)
    np.testing.assert_allclose(X[:, 0], 0.0)
    np.testing.assert_allclose(X[:, -1], XT)
    np.testing.assert_allclose(X[:, 2], heun_path(p, jnp.zeros((5, 3)), dW[:, :8], 1 / 16))
