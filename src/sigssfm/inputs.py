"""Noise inputs of the arms.

An arm is a set of numbers z that describes the noise over one map step. All arms use the same map and
differ only here. Config name, name in the brief, and count for d = 2 / d = 3 channels:

    A0   A0    zeta_0..zeta_2 per channel                              6 / 9     SSFM's inputs
    A0p  A0+   zeta_0..zeta_3                                          8 / 12
    B    B     zeta_0..zeta_2 and the areas alpha                      7 / 12    method under test
    C    C     zeta_0..zeta_15                                        32 / 48
    D    D     16 increments of the path                              32 / 48
    E    E     B and the free level-3 coordinates                     13 / 29
    F2   F_2   raw signature words to level 2 only                    10 / 18
    F3   F_3   raw signature words to level 3 only                    36 / 81
    A0w  A0_w  the raw words i, 0i, 00i                                6 / 9     A0 in raw words
    Bw   B_w   raw words to level 2, and 00i                          12 / 21    B in raw words

(S, the solver without a network, is in solver.py.) The words i, 0i and 00i are fixed linear combinations of zeta_0, zeta_1 and zeta_2,
and alpha^ij = S(ij) - S(ji). So A0w holds the information of A0 and Bw that of B, and they share their floors. F3 and E are the third
such pair.

Each arm belongs to a family with one stored form ("raw", float32) and one joining rule:

    legendre    [zeta_0, .., zeta_{N-1}, alpha]   linear rule for zeta, Chen's rule for alpha
    increments  16 increments, unit variance      pairs of neighbours are added
    words       signature words to level 3        Chen's rule

`read` turns raw into what the map needs: zeta_0, the area used in the known step, and z. An arm without
the area never reads it: it puts its own best estimate into the known step instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from sigssfm.signature import strat

N_PIECES = 16  # increments of arm D
N_LEGENDRE = 16  # coefficients of arm C; the stored test noise holds this many


@dataclass(frozen=True)
class Arm:
    name: str
    label: str
    family: str
    N: int = 3  # Legendre coefficients per channel
    area: bool = False  # does the arm see the areas?
    z: str = "legendre"  # legendre | increments | log3, or a set of raw words: linear | words2 | words2_00i | words3


ARMS: dict[str, Arm] = {
    a.name: a
    for a in (
        Arm("A0", "A0", "legendre", N=3),
        Arm("A0p", "A0+", "legendre", N=4),
        Arm("B", "B", "legendre", N=3, area=True),
        Arm("C", "C", "legendre", N=N_LEGENDRE),
        Arm("D", "D", "increments", z="increments"),
        Arm("E", "E", "words", area=True, z="log3"),
        Arm("F2", "F2", "words", area=True, z="words2"),
        Arm("F3", "F3", "words", area=True, z="words3"),
        Arm("A0w", "A0w", "words", z="linear"),
        Arm("Bw", "Bw", "words", area=True, z="words2_00i"),
    )
}


def n_pairs(d: int) -> int:
    return d * (d - 1) // 2


# ---- from a noise path to raw -------------------------------------------------------------------------


def draw(family: str, w: jax.Array, N: int = N_LEGENDRE) -> jax.Array:
    """Raw form of one map step. w (n, m, d): increments of m equal small steps in units of sqrt(h)."""
    n, m, d = w.shape
    if family == "legendre":
        zeta = strat.legendre(w, N)
        return jnp.concatenate([zeta.reshape(n, N * d), strat.area_of_polygon(w)], axis=1)
    if family == "increments":
        return (w.reshape(n, N_PIECES, m // N_PIECES, d).sum(axis=2) * N_PIECES**0.5).reshape(n, -1)
    if family == "words":
        return strat.step_words(w)
    raise ValueError(f"unknown family {family!r}")


# ---- joining two halves --------------------------------------------------------------------------------


def join(family: str, L: jax.Array, R: jax.Array, d: int) -> jax.Array:
    """Raw form of a step from the raw forms of its two halves. Exact, with no information from outside."""
    if family == "words":
        return strat.chen(L, R, d)
    if family == "increments":
        both = jnp.concatenate([L, R], axis=-1).reshape(*L.shape[:-1], N_PIECES, 2, d)
        return (both.sum(axis=-2) * 0.5**0.5).reshape(L.shape)
    p = n_pairs(d)
    zl, zr = (a[..., :-p].reshape(*a.shape[:-1], -1, d) for a in (L, R))
    cross = [zl[..., 0, i - 1] * zr[..., 0, j - 1] - zl[..., 0, j - 1] * zr[..., 0, i - 1] for i, j in strat.pairs(d)]
    alpha = 0.5 * (L[..., -p:] + R[..., -p:] + jnp.stack(cross, axis=-1))
    zeta = strat.join_legendre(zl, zr)
    return jnp.concatenate([zeta.reshape(*L.shape[:-1], -1), alpha], axis=-1)


def first_coefficients(raw: jax.Array, N: int, d: int) -> jax.Array:
    """Legendre raw with more coefficients -> the same with N. The first N join among themselves."""
    return jnp.concatenate([raw[..., : N * d], raw[..., -n_pairs(d) :]], axis=-1)


# ---- what the map sees ---------------------------------------------------------------------------------


def words_seen(arm: Arm, d: int) -> list[tuple[int, ...]]:
    """The raw words in z, in order, for an arm that sees raw words."""
    linear = [(0,) * n + (i,) for n in range(3) for i in range(1, d + 1)]  # i, 0i, 00i: linear in the noise path
    return {"linear": linear, "words2": strat.noise_words(d, 2), "words2_00i": strat.noise_words(d, 2) + linear[2 * d :],
            "words3": strat.noise_words(d, 3)}[arm.z]  # fmt: skip


def read(arm: Arm, raw: jax.Array, d: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """(zeta_0 (..., d), area used in the known step (..., d(d-1)/2), z (..., q)), z not yet standardised."""
    lead = raw.shape[:-1]
    if arm.family == "legendre":
        p = n_pairs(d)
        zeta = raw[..., :-p].reshape(*lead, arm.N, d)
        flat = zeta.reshape(*lead, -1)
        if arm.area:
            alpha = raw[..., -p:]
            return zeta[..., 0, :], alpha, jnp.concatenate([flat, alpha], axis=-1)
        return zeta[..., 0, :], strat.area_estimate(zeta), flat
    if arm.family == "increments":
        w = raw.reshape(*lead, N_PIECES, d) / N_PIECES**0.5
        return w.sum(axis=-2), strat.area_of_polygon(w), raw
    zeta0, zeta = raw[..., 1 : d + 1], strat.legendre_from_words(raw, d)
    alpha = strat.area_from_words(raw, d) if arm.area else strat.area_estimate(zeta)
    if arm.z == "log3":
        return zeta0, alpha, jnp.concatenate([zeta.reshape(*lead, -1), alpha, strat.level3_from_words(raw, d)], axis=-1)
    return zeta0, alpha, raw[..., jnp.asarray([strat.word_index(w, d) for w in words_seen(arm, d)])]


def n_inputs(arm: Arm, d: int) -> int:
    """Length of z."""
    raw = jax.eval_shape(lambda w: draw(arm.family, w, arm.N), jnp.zeros((1, N_PIECES, d)))
    return jax.eval_shape(lambda r: read(arm, r, d)[2], raw).shape[-1]


def noise_signs(arm: Arm, d: int) -> np.ndarray:
    """(q,) of +1 and -1: the inputs of the reversed noise path -W are z times these signs. An input made of k
    noise factors has the sign (-1)^k, so Legendre coefficients and increments flip and areas do not."""
    parity = lambda words: [(-1) ** sum(letter > 0 for letter in w) for w in words]  # noqa: E731
    if arm.z == "increments":
        signs = [-1] * (N_PIECES * d)
    elif arm.z not in ("legendre", "log3"):
        signs = parity(words_seen(arm, d))
    else:  # both start with the coefficients
        signs = [-1] * (arm.N * d) + [1] * (n_pairs(d) if arm.area else 0)
        if arm.z == "log3":
            signs += parity(strat.free_level3_words(d))
    return np.asarray(signs, dtype=np.float64)
