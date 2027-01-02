"""Words of one map step: exact values, Chen's rule, Legendre coefficients, areas, level-3 coordinates."""

from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import signax

from sigssfm.keys import derive
from sigssfm.signature import norm2, orthogonal_basis
from sigssfm.signature import strat as st
from sigssfm.signature.words import dense_index

M = 32  # small steps per half


def _noise(d, n=6, m=2 * M, seed=0):
    return jnp.asarray(np.random.default_rng(seed).standard_normal((n, m, d)) / np.sqrt(m))


@pytest.mark.parametrize("d", [2, 3])
def test_words_equal_signax(d):
    """The recursion gives the signature of the piecewise linear path (t / h, W / sqrt h)."""
    w = _noise(d)
    n, m, _ = w.shape
    path = jnp.cumsum(jnp.concatenate([jnp.full((n, m, 1), 1 / m), w], axis=-1), axis=1)
    path = jnp.concatenate([jnp.zeros((n, 1, d + 1)), path], axis=1)
    np.testing.assert_allclose(st.step_words(w), signax.signature(path, 3), rtol=0, atol=1e-13)
    assert all(st.word_index(v, d) == dense_index(v, d) for v in st.noise_words(d, 3))


@pytest.mark.parametrize("d", [2, 3])
def test_halves_join_to_the_whole(d):
    """Chen's rule for the words and the linear rule for 16 Legendre coefficients are exact."""
    w = _noise(d, seed=1)
    left, right = w[:, :M] * 2**0.5, w[:, M:] * 2**0.5  # each half in its own units
    np.testing.assert_allclose(st.chen(st.step_words(left), st.step_words(right), d), st.step_words(w), atol=1e-12)
    np.testing.assert_allclose(st.join_legendre(st.legendre(left, 16), st.legendre(right, 16)), st.legendre(w, 16), atol=1e-11)


@pytest.mark.parametrize("d", [2, 3])
def test_coordinates_from_words(d):
    w = _noise(d, seed=2)
    S = st.step_words(w)
    np.testing.assert_allclose(st.legendre_from_words(S, d), st.legendre(w, 3), atol=1e-12)
    np.testing.assert_allclose(st.area_from_words(S, d), st.area_of_polygon(w), atol=1e-12)


def test_legendre_is_gram_schmidt_of_the_words():
    """zeta_n is the orthogonal basis element of the words i, 0i, 00i, scaled to unit variance."""
    B = orthogonal_basis([(1,), (0, 1), (0, 0, 1)])
    S = st.step_words(_noise(2, seed=3))
    zeta = st.legendre_from_words(S, 2)[..., 0]
    for n, w in enumerate([(1,), (0, 1), (0, 0, 1)]):
        phi = sum(float(c) * S[:, st.word_index(v, 2)] for v, c in B[w].items())
        assert norm2(B[w]) == [Fraction(1), Fraction(1, 12), Fraction(1, 720)][n]
        np.testing.assert_allclose(phi / float(norm2(B[w])) ** 0.5, zeta[:, n], atol=1e-12)


def test_area_sign():
    """First channel 1, then channel 2: S(12) = 1, S(21) = 0, so alpha = +1 (counterclockwise, positive)."""
    w = jnp.asarray([[[1.0, 0.0], [0.0, 1.0]]])
    assert float(st.area_of_polygon(w)[0, 0]) == 1.0


@pytest.mark.parametrize("N", [2, 3, 4, 8])
def test_area_estimate_error(N):
    """What N coefficients leave open has variance 1 / (2N - 1) of alpha, less 1 / m for m straight pieces."""
    m, n = 64, 40_000
    w = _noise(2, n=n, m=m, seed=4)
    left = st.area_of_polygon(w) - st.area_estimate(st.legendre(w, N))
    want = 1 / (2 * N - 1) - 1 / m
    assert float(jnp.mean(left**2)) == pytest.approx(want, rel=0.06)


def test_area_draw_for_two_channels():
    """Three coefficients: alpha = best estimate + (|zeta_2|^2 / 35 + 1 / 7)^(1/2) xi, with one new normal number per step."""
    key, zeta = derive(0, "test", 1), jnp.asarray(np.random.default_rng(6).standard_normal((5, 3, 2)))
    xi = jax.random.normal(key, (5, 1), jnp.float64)
    want = st.area_estimate(zeta) + jnp.sqrt((zeta[:, 2] ** 2).sum(-1, keepdims=True) / 35 + 1 / 7) * xi
    np.testing.assert_allclose(st.draw_area(key, zeta), want, atol=1e-12)


@pytest.mark.parametrize("d", [2, 3])
def test_area_draw_has_the_mean_and_covariance_of_the_true_area(d):
    """Given three coefficients per channel. The true law comes from noise paths that share them, with m straight pieces."""
    n, m, rng = 20_000, 64, np.random.default_rng(7)
    zeta = np.array([[0.5, -1.0, 0.3], [1.2, 0.4, -0.7], [1.5, -2.0, 1.0]])[:, :d]
    P = st._legendre_means(3, m)
    new = rng.standard_normal((n, m, d)) / m**0.5
    w = new + np.einsum("lk,nkc->nlc", P.T @ np.linalg.inv(P @ P.T), zeta - np.einsum("kl,nlc->nkc", P, new))
    true = np.asarray(st.area_of_polygon(jnp.asarray(w)))
    drawn = np.asarray(st.draw_area(derive(0, "test", 2), jnp.broadcast_to(jnp.asarray(zeta), (n, 3, d))))
    np.testing.assert_allclose(drawn.mean(0), true.mean(0), atol=0.025)
    np.testing.assert_allclose(np.cov(drawn.T), np.cov(true.T), atol=1 / m + 0.015)


def test_free_level3_words():
    assert st.free_level3_words(2) == [(0, 1, 1), (0, 1, 2), (0, 2, 1), (0, 2, 2), (1, 1, 2), (1, 2, 2)]
    assert len(st.free_level3_words(3)) == 17


def test_level3_coordinates_fix_the_signature():
    """zeta_0..zeta_2, alpha and the free level-3 coordinates determine every word to level 3: a change of
    the path that keeps them all keeps the words. Checked by rank: words are smooth functions of 13 numbers."""
    d = 2
    w = _noise(d, n=1, m=16, seed=5)
    coords = lambda u: jnp.concatenate([  # noqa: E731
        st.legendre(u, 3).ravel(), st.area_of_polygon(u).ravel(), st.level3_from_words(st.step_words(u), d).ravel()])  # fmt: skip
    J = np.asarray(jax.jacobian(coords)(w)).reshape(13, -1)
    W = np.asarray(jax.jacobian(lambda u: st.step_words(u).ravel())(w)).reshape(39, -1)
    assert np.linalg.matrix_rank(J, tol=1e-8) == 13
    assert np.linalg.matrix_rank(np.vstack([J, W]), tol=1e-8) == 13
