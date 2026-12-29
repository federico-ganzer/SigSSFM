"""The signature-input flow map.

    Psi(x, h, z) = Phi(x, h, z) + h^(3/2) [ f(x, h, z) + G(x, h, z) zeta_0 ]
    Phi(x, h, z) = x + h V0 + sqrt(h) sum_i V_i zeta_0^i + h/2 sum_ij (DV_j V_i) zeta_0^i zeta_0^j
                     + h/2 sum_{i<j} alpha^ij [V_i, V_j]

Phi is the known second-order step, f and G are networks on (x, sqrt h, log h, z). For the magnet the
increments add up to one rotation vector, so |m| = 1 holds exactly (problems/magnet.py).

small_step = "euler" replaces Phi by the Euler-Maruyama step, whose error is of order h, and the factor
h^(3/2) by h. This is SSFM's own small step, kept for the target ablation.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from sigssfm.nets import make_mlp

SMALL_STEPS = ("second_order", "euler")


def known_increment(problem, x, h, zeta0, alpha, small_step: str = "second_order"):
    """Increment of the known step for one sample."""
    if small_step == "second_order":
        return problem.small_step(x, h, zeta0, alpha)
    if small_step == "euler":
        return problem.euler_step(x, h, zeta0)
    raise ValueError(f"unknown small step {small_step!r}; have {SMALL_STEPS}")


class Correction(eqx.Module):
    """f + G zeta_0 for one sample. z is standardised here, with constants that are not trained."""

    f: eqx.nn.MLP
    G: eqx.nn.MLP
    mean: tuple[float, ...] = eqx.field(static=True)
    std: tuple[float, ...] = eqx.field(static=True)
    see: tuple[int, ...] = eqx.field(static=True)  # state components shown to the networks
    m: int = eqx.field(static=True)
    d: int = eqx.field(static=True)

    @classmethod
    def create(cls, problem, mean, std, width=64, depth=3, activation="silu", last_scale=0.1, *, key) -> "Correction":
        n_in = len(problem.net) + 2 + len(mean)
        kf, kG = jax.random.split(key)
        return cls(
            make_mlp(n_in, problem.m, width, depth, activation, last_scale, key=kf),
            make_mlp(n_in, problem.m * problem.d, width, depth, activation, last_scale, key=kG),
            tuple(float(v) for v in mean), tuple(float(v) for v in std), tuple(problem.net), problem.m, problem.d,
        )  # fmt: skip

    def __call__(self, x, h, zeta0, z):
        s = (z.astype(jnp.float32) - jnp.asarray(self.mean, jnp.float32)) / jnp.asarray(self.std, jnp.float32)
        head = jnp.stack([jnp.sqrt(h), jnp.log(h) / 3.0])
        inp = jnp.concatenate([x[jnp.asarray(self.see)], head]).astype(jnp.float32)
        inp = jnp.concatenate([inp, s])
        G = self.G(inp).reshape(self.m, self.d).astype(x.dtype)
        return self.f(inp).astype(x.dtype) + G @ zeta0


def make_map(problem, small_step: str = "second_order"):
    """(phi, psi), both batched over samples.

    phi(x, h, zeta0, alpha)          the known step
    psi(net, x, h, zeta0, alpha, z)  the flow map
    Shapes: x (n, m), h (n,), zeta0 (n, d), alpha (n, d(d-1)/2), z (n, q)."""
    power = 1.5 if small_step == "second_order" else 1.0

    def phi1(x, h, zeta0, alpha):
        return problem.compose(x, known_increment(problem, x, h, zeta0, alpha, small_step))

    def psi1(net, x, h, zeta0, alpha, z):
        v = known_increment(problem, x, h, zeta0, alpha, small_step)
        return problem.compose(x, v + h**power * net(x, h, zeta0, z))

    return jax.vmap(phi1), jax.vmap(psi1, in_axes=(None, 0, 0, 0, 0, 0))
