"""The map: its small-step limit, its constraint, and the loss."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sigssfm.config import ROOT, resolve
from sigssfm.flowmap import Correction, make_map
from sigssfm.inputs import ARMS, draw, n_inputs, read
from sigssfm.problems import Magnet, Vehicle
from sigssfm.train import make_loss, state_pool

BASE = resolve([ROOT / "configs" / "base.yaml"])


def _setup(problem, arm, n=64, seed=0):
    q = n_inputs(arm, problem.d)
    net = Correction.create(problem, np.zeros(q), np.ones(q), last_scale=1.0, key=jax.random.key(seed))
    w = jax.random.normal(jax.random.key(seed + 1), (n, 64, problem.d), jnp.float64) / 8
    raw = draw(arm.family, w, arm.N)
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
