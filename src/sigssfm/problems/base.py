"""Benchmark systems in Stratonovich form.

    dX = V0(X) dt + sum_i V_i(X) o dW^i,    X in R^m,  i = 1..d,  t in [0, T].

Methods act on one state x (m,); vmap outside. A system defines V0, V and `start`. Everything the
flow map needs beyond that has a default here:

    small_step(x, h, zeta0, alpha)   increment of the known second-order step
    euler_step(x, h, zeta0)          increment of the Euler-Maruyama step, which needs no area
    compose(x, v)                    x moved by an increment v (x + v, or a rotation of a unit vector)
    project(x)                       puts a solver state back on the constraint set
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp

from sigssfm.signature.strat import pairs


def antisymmetric(alpha: jax.Array, d: int) -> jax.Array:
    """(d, d) matrix with alpha^ij above the diagonal and -alpha^ij below. alpha (d(d-1)/2,)."""
    A = jnp.zeros((d, d), alpha.dtype)
    for k, (i, j) in enumerate(pairs(d)):
        A = A.at[i - 1, j - 1].set(alpha[k]).at[j - 1, i - 1].set(-alpha[k])
    return A


@dataclass(frozen=True)
class SDE:
    m: int = 0  # state dimension
    d: int = 0  # noise channels
    T: float = 1.0
    err: tuple[int, ...] = ()  # state components that count in the path error
    net: tuple[int, ...] = ()  # state components the networks see
    name: str = field(default="sde", compare=False)

    # --- to be defined by each system ------------------------------------------------------------

    def V0(self, x: jax.Array) -> jax.Array:
        """Stratonovich drift, (m,)."""
        raise NotImplementedError

    def V(self, x: jax.Array) -> jax.Array:
        """Noise fields as columns, (m, d)."""
        raise NotImplementedError

    def start(self, key: jax.Array, n: int) -> jax.Array:
        """n start states, (n, m)."""
        raise NotImplementedError

    # --- defaults --------------------------------------------------------------------------------

    def compose(self, x, v):
        return x + v

    def project(self, x):
        return x

    def step_drift(self, x, h):
        """Drift used in the known step. May differ from V0 by O(h), e.g. damped so that it stays finite."""
        return self.V0(x)

    def second_order(self, x, M):
        """sum_ij M_ij DV_j(x) V_i(x) for a (d, d) matrix M."""
        V = self.V(x)
        out = jnp.zeros_like(x)
        for i in range(self.d):
            out = out + jax.jvp(lambda y, i=i: self.V(y) @ M[i], (x,), (V[:, i],))[1]
        return out

    def small_step(self, x, h, zeta0, alpha):
        """h V0 + sqrt(h) V zeta0 + h/2 sum_ij (zeta0_i zeta0_j + alpha_ij) DV_j V_i.
        The fields V are differentiated, the drift never is."""
        M = zeta0[:, None] * zeta0[None, :] + antisymmetric(alpha, self.d)
        return h * self.step_drift(x, h) + jnp.sqrt(h) * self.V(x) @ zeta0 + 0.5 * h * self.second_order(x, M)

    def euler_step(self, x, h, zeta0):
        """Increment of the Euler-Maruyama step for the same SDE in Ito form (strong order 1/2 only)."""
        ito = 0.5 * self.second_order(x, jnp.eye(self.d, dtype=x.dtype))
        return h * (self.step_drift(x, h) + ito) + jnp.sqrt(h) * self.V(x) @ zeta0

    def bracket(self, x, i: int, j: int):
        """[V_i, V_j] = DV_j V_i - DV_i V_j, channels numbered from 1."""
        E = jnp.zeros((self.d, self.d), x.dtype).at[i - 1, j - 1].set(1.0).at[j - 1, i - 1].set(-1.0)
        return self.second_order(x, E)
