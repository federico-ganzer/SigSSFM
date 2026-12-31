"""The signature-input flow map.

    Psi(x, h, z) = Phi(x, h, z) + h^(3/2) N_odd(x, h, z) + h^2 N_even(x, h, z)
    N(x, h, z)   = f(x, h, z) + G(x, h, z) zeta_0,    N_odd, N_even = [N(z) -+ N(z of the path -W)] / 2
    Phi(x, h, z) = x + h V0 + sqrt(h) sum_i V_i zeta_0^i + h/2 sum_ij (DV_j V_i) zeta_0^i zeta_0^j
                     + h/2 sum_{i<j} alpha^ij [V_i, V_j]

Phi is the known second-order step, f and G are networks on (x, h, z). N_odd is the part of their output that
changes sign with the noise, N_even the part that does not. In the expansion of the true map in sqrt(h), the term of order
h^(k/2) has the parity of k, so after the known step the odd part starts at h^(3/2) and the even part at h^2. Each map
step calls the networks twice. For the magnet the increments add up to one rotation vector, so |m| = 1 holds exactly
(problems/magnet.py).

Without the key `split` in the config the map is the plain one, Psi = Phi + h^(3/2) N, with one call per step. It was the
map of the protocol until 30 December 2026 (stages 1 and 2). Its even part has a mean over the noise, which is a drift
error of order sqrt(h).

small_step = "euler" replaces Phi in the plain map by the Euler-Maruyama step, whose error is of order h, and the factor
h^(3/2) by h. This is SSFM's own small step, kept for the target ablation.

The networks see the step length h itself, in units of time. For fixed z the exact N_odd and N_even are power series in h, so they
settle as h goes to 0. Without the key `step_input` in the config the networks see sqrt h and log h in place of h, as in the protocol
until 31 December 2026 (stages 1 to 3). log h does not settle, and the learned correction drifts with it at short steps.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from sigssfm.inputs import noise_signs
from sigssfm.nets import make_mlp

SMALL_STEPS = ("second_order", "euler")
SPLITS = (None, "odd_even")
STEP_INPUTS = {"sqrt_log": (jnp.sqrt, lambda h: jnp.log(h) / 3.0), "h": (lambda h: h,)}  # what the networks see of the step length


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
    step_input: str = eqx.field(static=True)

    @classmethod
    def create(cls, problem, mean, std, width=64, depth=3, activation="silu", last_scale=0.1, step_input="sqrt_log", *, key) -> "Correction":
        """The keywords are the keys of the `net` section of a config."""
        if step_input not in STEP_INPUTS:
            raise ValueError(f"unknown step_input {step_input!r}; have {[*STEP_INPUTS]}")
        n_in = len(problem.net) + len(STEP_INPUTS[step_input]) + len(mean)
        kf, kG = jax.random.split(key)
        return cls(
            make_mlp(n_in, problem.m, width, depth, activation, last_scale, key=kf),
            make_mlp(n_in, problem.m * problem.d, width, depth, activation, last_scale, key=kG),
            tuple(float(v) for v in mean), tuple(float(v) for v in std), tuple(problem.net), problem.m, problem.d, step_input,
        )  # fmt: skip

    def __call__(self, x, h, zeta0, z):
        s = (z.astype(jnp.float32) - jnp.asarray(self.mean, jnp.float32)) / jnp.asarray(self.std, jnp.float32)
        head = jnp.stack([g(h) for g in STEP_INPUTS[self.step_input]])
        inp = jnp.concatenate([x[jnp.asarray(self.see)], head]).astype(jnp.float32)
        inp = jnp.concatenate([inp, s])
        G = self.G(inp).reshape(self.m, self.d).astype(x.dtype)
        return self.f(inp).astype(x.dtype) + G @ zeta0


def make_map(problem, small_step: str = "second_order", signs=None):
    """(phi, psi), both batched over samples.

    phi(x, h, zeta0, alpha)          the known step
    psi(net, x, h, zeta0, alpha, z)  the flow map
    Shapes: x (n, m), h (n,), zeta0 (n, d), alpha (n, d(d-1)/2), z (n, q).
    signs (q,): the inputs of the path -W are signs * z, which splits the network output into its odd and even part.
    None: the plain map."""
    if signs is not None and small_step != "second_order":
        raise ValueError(f"the odd/even split is defined for the second-order step only, not for {small_step!r}")
    power = 1.5 if small_step == "second_order" else 1.0

    def phi1(x, h, zeta0, alpha):
        return problem.compose(x, known_increment(problem, x, h, zeta0, alpha, small_step))

    def psi1(net, x, h, zeta0, alpha, z):
        v = known_increment(problem, x, h, zeta0, alpha, small_step)
        if signs is None:
            return problem.compose(x, v + h**power * net(x, h, zeta0, z))
        a, b = net(x, h, zeta0, z), net(x, h, -zeta0, jnp.asarray(signs, z.dtype) * z)
        return problem.compose(x, v + h**1.5 * (a - b) / 2 + h**2 * (a + b) / 2)

    return jax.vmap(phi1), jax.vmap(psi1, in_axes=(None, 0, 0, 0, 0, 0))


def map_from_config(problem, arm, cfg_map: dict):
    """(phi, psi) of a run, from the `map` section of its config."""
    split = cfg_map.get("split")
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; have {SPLITS}")
    return make_map(problem, cfg_map["small_step"], noise_signs(arm, problem.d) if split else None)
