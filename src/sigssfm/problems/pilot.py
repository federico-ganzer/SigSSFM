"""The pilot problem: SSFM's toy drift in two coordinates, with a Feynman-Kac log-weight as third component.

    dX = (X - X^3) dt + dW,   X in R^2,   X_0 ~ N(0, I)
    dw = b(X) . dW - |b(X)|^2 / 2 dt   (Ito),   w_0 = 0

field "curl":      b = (-tanh x2, tanh x1), bracket [V1, V2] = (0, 0, sech^2 x1 + sech^2 x2)
field "gradient":  b = ( tanh x1, tanh x2), bracket zero (the control)

The noise on X is additive and the noise on w depends on X. The path error is that of w, and the
networks see X only, since nothing depends on w. A unit test of the code, not evidence.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from sigssfm.problems.base import SDE


@dataclass(frozen=True)
class Pilot(SDE):
    field: str = "curl"
    m: int = 3
    d: int = 2
    err: tuple[int, ...] = (2,)
    net: tuple[int, ...] = (0, 1)
    name: str = "pilot"

    def b(self, x):
        t = jnp.tanh(x[:2])
        return jnp.stack([-t[1], t[0]]) if self.field == "curl" else t

    def _weight_drift(self, x):
        out = -0.5 * jnp.sum(self.b(x) ** 2)
        if self.field == "gradient":  # Stratonovich form: minus half the divergence of b
            out = out - 0.5 * jnp.sum(1.0 / jnp.cosh(x[:2]) ** 2)
        return out

    def V0(self, x):
        return jnp.concatenate([x[:2] - x[:2] ** 3, self._weight_drift(x)[None]])

    def V(self, x):
        return jnp.concatenate([jnp.eye(2, dtype=x.dtype), self.b(x)[None, :]])

    def step_drift(self, x, h):
        """The cubic drift is damped by 1 + h x^2, so that long steps from large |x| stay finite."""
        return jnp.concatenate([(x[:2] - x[:2] ** 3) / (1.0 + h * x[:2] ** 2), self._weight_drift(x)[None]])

    def start(self, key, n):
        return jnp.concatenate([jax.random.normal(key, (n, 2), jnp.float64), jnp.zeros((n, 1), jnp.float64)], axis=1)
