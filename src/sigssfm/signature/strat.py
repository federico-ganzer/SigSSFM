"""Stratonovich signature words of the noise over one map step, and the coordinates built from them.

A map step has length h. Its noise path is scaled to order one:  (t / h, W / sqrt(h)) on [0, 1].
Letters: 0 = time, 1..d = noise channels, D = d + 1. The words are stored to level 3 in Signax's flat
layout: level 1 (D words), level 2 (D^2), level 3 (D^3), each in C order. Every path here is
piecewise linear, so its words are exact and equal `signax.signature` (tests/test_strat.py).

Coordinates (all of order one):
    zeta_n^i   Legendre coefficients, zeta_n = sqrt((2n+1)/h) int P_n dW^i, standard normal
    alpha^ij   Levy areas, alpha = 2 A / h = S(ij) - S(ji), pairs i < j in lexicographic order
    lambda     level-3 coordinates of the log-signature that zeta_0..zeta_2 and alpha leave free
"""

from __future__ import annotations

import itertools
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial import legendre as npleg

# ---- words ------------------------------------------------------------------------------------


def n_words(d: int, depth: int = 3) -> int:
    """Number of words of levels 1..depth over the letters 0..d."""
    return sum((d + 1) ** k for k in range(1, depth + 1))


def split_levels(S: jax.Array, d: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Flat words (..., D + D^2 + D^3) -> tensors S1 (..., D), S2 (..., D, D), S3 (..., D, D, D)."""
    D = d + 1
    lead = S.shape[:-1]
    return S[..., :D], S[..., D : D + D * D].reshape(*lead, D, D), S[..., D + D * D :].reshape(*lead, D, D, D)


def join_levels(S1, S2, S3) -> jax.Array:
    lead = S1.shape[:-1]
    return jnp.concatenate([S1, S2.reshape(*lead, -1), S3.reshape(*lead, -1)], axis=-1)


def _append(state, e):
    """Signature of a path extended by one straight segment e (..., D):  S (x) exp(e), levels 1..3."""
    S1, S2, S3 = state
    u = S2 + (0.5 * S1 + e / 6.0)[..., :, None] * e[..., None, :]  # S2 + S1 e / 2 + e e / 6
    S3 = S3 + u[..., :, :, None] * e[..., None, None, :]
    S2 = S2 + (S1 + 0.5 * e)[..., :, None] * e[..., None, :]
    return S1 + e, S2, S3


def zero_state(lead: tuple[int, ...], d: int, dtype=jnp.float64):
    D = d + 1
    return jnp.zeros((*lead, D), dtype), jnp.zeros((*lead, D, D), dtype), jnp.zeros((*lead, D, D, D), dtype)


def append_increment(state, w: jax.Array, m: int):
    """Extend the step's words by one of its m equal small steps. w (..., d) = dW / sqrt(h)."""
    dt = jnp.full((*w.shape[:-1], 1), 1.0 / m, w.dtype)
    return _append(state, jnp.concatenate([dt, w], axis=-1))


def step_words(w: jax.Array) -> jax.Array:
    """Words to level 3 of one map step. w (n, m, d): increments of m equal small steps over sqrt(h)."""
    n, m, d = w.shape
    state = zero_state((n,), d, w.dtype)
    state, _ = jax.lax.scan(lambda s, wk: (append_increment(s, wk, m), None), state, jnp.swapaxes(w, 0, 1))
    return join_levels(*state)


def chen(L: jax.Array, R: jax.Array, d: int) -> jax.Array:
    """Chen's rule: words of a step from the words of its two equal halves, each scaled to its own
    length. A half step's time letter counts 1/2 of the full step, a noise letter 1/sqrt(2)."""
    s = jnp.concatenate([jnp.full((1,), 0.5, L.dtype), jnp.full((d,), 2.0**-0.5, L.dtype)])
    a1, a2, a3 = split_levels(L, d)
    b1, b2, b3 = split_levels(R, d)
    c1 = a1 + b1
    c2 = a2 + b2 + a1[..., :, None] * b1[..., None, :]
    c3 = a3 + b3 + a2[..., :, :, None] * b1[..., None, None, :] + a1[..., :, None, None] * b2[..., None, :, :]
    return join_levels(c1 * s, c2 * (s[:, None] * s), c3 * (s[:, None, None] * s[:, None] * s))


def word_index(w: tuple[int, ...], d: int) -> int:
    """Column of word w in the flat layout."""
    D = d + 1
    return sum(D**k for k in range(1, len(w))) + int(np.ravel_multi_index(w, (D,) * len(w)))


def noise_words(d: int, depth: int) -> list[tuple[int, ...]]:
    """All words of levels 1..depth that contain a noise letter (words in time alone are constants)."""
    return [w for k in range(1, depth + 1) for w in itertools.product(range(d + 1), repeat=k) if any(w)]


# ---- Legendre coefficients ----------------------------------------------------------------------


@lru_cache(maxsize=None)
def _legendre_means(N: int, m: int) -> np.ndarray:
    """(N, m): sqrt(2n+1) times the mean of the shifted Legendre polynomial P_n over each of m equal cells."""
    edges = 2.0 * np.arange(m + 1) / m - 1.0
    out = [np.diff(npleg.legval(edges, npleg.legint(np.eye(N)[n]))) * m / 2.0 * np.sqrt(2 * n + 1) for n in range(N)]
    return np.stack(out)


def legendre(w: jax.Array, N: int) -> jax.Array:
    """zeta_0..zeta_{N-1} of one map step, (n, N, d). w (n, m, d) as in step_words. Exact for the
    piecewise linear path, so it agrees with the words and with the joining rule."""
    return jnp.einsum("kl,nld->nkd", jnp.asarray(_legendre_means(N, w.shape[1]), w.dtype), w)


def legendre_from_words(S: jax.Array, d: int) -> jax.Array:
    """zeta_0, zeta_1, zeta_2 (..., 3, d) from the words i, 0i, 00i."""
    S1, S2, S3 = split_levels(S, d)
    a, b, c = S1[..., 1:], S2[..., 0, 1:], S3[..., 0, 0, 1:]
    return jnp.stack([a, 3**0.5 * (2 * b - a), 5**0.5 * (12 * c - 6 * b + a)], axis=-2)


@lru_cache(maxsize=None)
def join_matrices(N: int) -> tuple[np.ndarray, np.ndarray]:
    """(CL, CR), each (N, N): zeta(step) = CL zeta(left half) + CR zeta(right half)."""
    x, q = npleg.leggauss(2 * N)
    r = np.sqrt(2 * np.arange(N) + 1.0)
    P = lambda u: np.stack([npleg.legval(u, np.eye(N)[n]) for n in range(N)])  # noqa: E731
    out = [(r[:, None] * P((x + s) / 2)) @ (q[:, None] * (r[:, None] * P(x)).T) / 2 / 2**0.5 for s in (-1, 1)]
    return out[0], out[1]


def join_legendre(L: jax.Array, R: jax.Array) -> jax.Array:
    """Coefficients (..., N, d) of a step from those of its two halves. The rule is linear."""
    CL, CR = join_matrices(L.shape[-2])
    return jnp.einsum("kn,...nd->...kd", jnp.asarray(CL, L.dtype), L) + jnp.einsum(
        "kn,...nd->...kd", jnp.asarray(CR, R.dtype), R
    )


# ---- areas --------------------------------------------------------------------------------------


def pairs(d: int) -> list[tuple[int, int]]:
    """Channel pairs i < j, numbered from 1."""
    return [(i, j) for i in range(1, d + 1) for j in range(i + 1, d + 1)]


def area_from_words(S: jax.Array, d: int) -> jax.Array:
    """alpha (..., d(d-1)/2) = S(ij) - S(ji)."""
    _, S2, _ = split_levels(S, d)
    return jnp.stack([S2[..., i, j] - S2[..., j, i] for i, j in pairs(d)], axis=-1)


def area_estimate(zeta: jax.Array) -> jax.Array:
    """Best estimate of alpha from N Legendre coefficients per channel, zeta (..., N, d):
    sum_{n=1}^{N-1} (zeta_{n-1}^i zeta_n^j - zeta_n^i zeta_{n-1}^j) / sqrt(4 n^2 - 1).
    What it misses has variance 1 / (2N - 1)."""
    N, d = zeta.shape[-2:]
    n = np.arange(1, N)
    c = jnp.asarray(1.0 / np.sqrt(4.0 * n * n - 1.0), zeta.dtype)
    lo, hi = zeta[..., :-1, :], zeta[..., 1:, :]
    cols = [(c * (lo[..., i - 1] * hi[..., j - 1] - hi[..., i - 1] * lo[..., j - 1])).sum(-1) for i, j in pairs(d)]
    return jnp.stack(cols, axis=-1)


def draw_area(key: jax.Array, zeta: jax.Array) -> jax.Array:
    """Random alpha for given Legendre coefficients zeta (..., N, d), from one new normal number xi per pair.

    Best estimate plus a normal vector with the covariance that alpha has given zeta. With z = zeta_{N-1}:
        z ^ zeta_N / sqrt(4 N^2 - 1)    the next term of the series. Its variance is |z|^2 / (4 N^2 - 1) in the planes that contain z
        all later terms                 variance 1 / (2 N + 1) for every pair, uncorrelated
    For d = 2 this is alpha = estimate + (|z|^2 / (4 N^2 - 1) + 1 / (2 N + 1))^(1/2) xi.
    Mean and covariance given zeta are exact. The true remainder is not normal, so its shape is approximate."""
    N, d = zeta.shape[-2:]
    z, rest = zeta[..., -1, :], 1.0 / (2 * N + 1)
    xi = jax.random.normal(key, (*zeta.shape[:-2], len(pairs(d))), zeta.dtype)
    r2 = jnp.sum(z * z, axis=-1, keepdims=True)
    # u = Xi z / |z|^2 for the antisymmetric matrix Xi of xi; u ^ z is the part of xi in the planes that contain z
    u = jnp.zeros_like(z)
    for k, (i, j) in enumerate(pairs(d)):
        u = u.at[..., i - 1].add(xi[..., k] * z[..., j - 1]).at[..., j - 1].add(-xi[..., k] * z[..., i - 1])
    u = u / r2
    inside = jnp.stack([u[..., i - 1] * z[..., j - 1] - z[..., i - 1] * u[..., j - 1] for i, j in pairs(d)], axis=-1)
    gain = jnp.sqrt(r2 / (4 * N * N - 1) + rest) - rest**0.5
    return area_estimate(zeta) + rest**0.5 * xi + gain * inside


def area_of_polygon(w: jax.Array) -> jax.Array:
    """alpha of the polygon through the end points of the pieces w (..., m, d), in units of sqrt(h).
    It is the best estimate of alpha from these increments."""
    d = w.shape[-1]

    def add(carry, x):
        W, a = carry
        cols = [W[..., i - 1] * x[..., j - 1] - W[..., j - 1] * x[..., i - 1] for i, j in pairs(d)]
        return (W + x, a + jnp.stack(cols, axis=-1)), None

    lead = w.shape[:-2]
    zero = (jnp.zeros((*lead, d), w.dtype), jnp.zeros((*lead, len(pairs(d))), w.dtype))
    return jax.lax.scan(add, zero, jnp.moveaxis(w, -2, 0))[0][1]


# ---- free level-3 coordinates ---------------------------------------------------------------------


def free_level3_words(d: int) -> list[tuple[int, int, int]]:
    """Lyndon words of length 3 over 0..d, without 00i (those are fixed by zeta_0..zeta_2).
    The log-signature's entries at Lyndon words are coordinates of its level-3 part."""
    out = []
    for w in itertools.product(range(d + 1), repeat=3):
        if w < w[1:] + w[:1] and w < w[2:] + w[:2] and w[:2] != (0, 0):
            out.append(w)
    return out


def level3_from_words(S: jax.Array, d: int) -> jax.Array:
    """Level-3 entries of the log-signature at the free Lyndon words, (..., 6) for d = 2, (..., 17) for d = 3."""
    S1, S2, S3 = split_levels(S, d)
    cols = []
    for a, b, c in free_level3_words(d):
        cols.append(S3[..., a, b, c] - 0.5 * (S1[..., a] * S2[..., b, c] + S2[..., a, b] * S1[..., c])
                    + S1[..., a] * S1[..., b] * S1[..., c] / 3.0)  # fmt: skip
    return jnp.stack(cols, axis=-1)
