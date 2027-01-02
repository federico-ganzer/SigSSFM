"""Unit magnetic moment with thermal noise (stochastic Landau-Lifshitz-Gilbert equation).

    dm = -m x (H dt + nu o dW) - lam m x (m x H) dt,    H = (0, 0, m_z),    nu^2 = lam / delta

delta is the energy barrier in units of kT. Written as dm = Omega x m, every step is a rotation of m by
the vector  h (H + lam m x H) + nu sqrt(h) zeta0 - nu^2 h/2 (alpha23, -alpha13, alpha12), so |m| = 1 holds
exactly. An increment v is a rotation vector here. The moment starts in equilibrium.

The Euler step is the same rotation without the area. The rotation itself supplies the products of two noise increments, so no Ito
correction is needed. Like Euler-Maruyama it has strong order 1/2 only, because of the missing area.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from sigssfm.problems.base import SDE


def rotate(x, v):
    """Unit vector x turned by the rotation vector v (axis times angle). Smooth at v = 0."""
    t2 = jnp.dot(v, v)
    small = t2 < 1e-12
    t = jnp.sqrt(jnp.where(small, 1.0, t2))
    s = jnp.where(small, 1.0 - t2 / 6.0, jnp.sin(t) / t)
    c = jnp.where(small, 0.5 - t2 / 24.0, (1.0 - jnp.cos(t)) / t**2)
    u = jnp.cross(v, x)
    return x + s * u + c * jnp.cross(v, u)


@dataclass(frozen=True)
class Magnet(SDE):
    lam: float = 0.1
    delta: float = 1.0
    T: float = 4.0
    m: int = 3
    d: int = 3
    err: tuple[int, ...] = (0, 1, 2)
    net: tuple[int, ...] = (0, 1, 2)
    name: str = "magnet"

    @property
    def nu(self) -> float:
        return float(np.sqrt(self.lam / self.delta))

    def spin(self, x):
        """Angular velocity of the drift, H + lam m x H."""
        H = jnp.zeros_like(x).at[2].set(x[2])
        return H + self.lam * jnp.cross(x, H)

    def V0(self, x):
        return jnp.cross(self.spin(x), x)

    def V(self, x):
        return self.nu * jnp.stack([jnp.cross(e, x) for e in jnp.eye(3, dtype=x.dtype)], axis=1)

    def small_step(self, x, h, zeta0, alpha):
        area = jnp.stack([alpha[2], -alpha[1], alpha[0]])  # pairs are (12), (13), (23)
        return h * self.spin(x) + self.nu * jnp.sqrt(h) * zeta0 - self.nu**2 * h / 2 * area

    def euler_step(self, x, h, zeta0):
        return h * self.spin(x) + self.nu * jnp.sqrt(h) * zeta0

    def compose(self, x, v):
        return rotate(x, v)

    def project(self, x):
        return x / jnp.linalg.norm(x)

    def start(self, key, n):
        """Equilibrium density proportional to exp(delta m_z^2) on the sphere, by inverse transform."""
        k1, k2 = jax.random.split(key)
        grid = np.linspace(-1.0, 1.0, 20001)
        p = np.exp(self.delta * (grid**2 - 1.0))
        cdf = np.concatenate([[0.0], np.cumsum((p[1:] + p[:-1]) / 2)])
        z = jnp.interp(jax.random.uniform(k1, (n,), jnp.float64), jnp.asarray(cdf / cdf[-1]), jnp.asarray(grid))
        a = 2 * jnp.pi * jax.random.uniform(k2, (n,), jnp.float64)
        r = jnp.sqrt(jnp.maximum(1.0 - z**2, 0.0))
        return jnp.stack([r * jnp.cos(a), r * jnp.sin(a), z], axis=1)
