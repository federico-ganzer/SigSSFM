"""Wheeled robot at unit speed that steers back to the axis y = 0.

    dx = cos(th) dt + sigma_v cos(c th) o dW1
    dy = sin(th) dt + sigma_v sin(c th) o dW1
    dth = -(th + y) dt + sigma_w dW2

c = 1: the first noise acts along the heading (wheel noise). c = 0: along a fixed axis (a gust), and the
noise is additive. The bracket [V1, V2] has length c sigma_v sigma_w; the size of the noise does not
depend on c. The robot starts at the origin, and the path error is that of the position (x, y).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from sigssfm.problems.base import SDE


@dataclass(frozen=True)
class Vehicle(SDE):
    c: float = 1.0
    sigma_v: float = 0.5
    sigma_w: float = float(np.pi / 3)
    m: int = 3
    d: int = 2
    err: tuple[int, ...] = (0, 1)
    net: tuple[int, ...] = (0, 1, 2)
    name: str = "vehicle"

    def V0(self, x):
        return jnp.stack([jnp.cos(x[2]), jnp.sin(x[2]), -(x[2] + x[1])])

    def V(self, x):
        o = jnp.zeros_like(x[0])
        a = self.c * x[2]
        return jnp.stack([jnp.stack([self.sigma_v * jnp.cos(a), o]), jnp.stack([self.sigma_v * jnp.sin(a), o]),
                          jnp.stack([o, o + self.sigma_w])])  # fmt: skip

    def start(self, key, n):
        return jnp.zeros((n, 3), jnp.float64)
