"""Arms: number of inputs, joining, and what each arm may read."""

import jax.numpy as jnp
import numpy as np
import pytest

from sigssfm.inputs import ARMS, draw, first_coefficients, join, n_inputs, n_pairs, noise_signs, read, words_seen
from sigssfm.signature import strat as st

COUNTS = {"A0": (6, 9), "A0p": (8, 12), "B": (7, 12), "C": (32, 48), "D": (32, 48), "E": (13, 29), "F2": (10, 18), "F3": (36, 81),
          "A0w": (6, 9), "Bw": (12, 21)}  # fmt: skip


def _noise(d, n=200, m=64, seed=0):
    return jnp.asarray(np.random.default_rng(seed).standard_normal((n, m, d)) / np.sqrt(m))


@pytest.mark.parametrize("name", list(ARMS))
def test_number_of_inputs(name):
    assert (n_inputs(ARMS[name], 2), n_inputs(ARMS[name], 3)) == COUNTS[name]


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("name", list(ARMS))
def test_joined_inputs_equal_those_of_the_whole_step(name, d):
    """Self-distillation compares one step with two halves: joining must lose nothing."""
    a, w = ARMS[name], _noise(d)
    halves = [draw(a.family, w[:, s] * 2**0.5, a.N) for s in (slice(0, 32), slice(32, 64))]
    whole = draw(a.family, w, a.N)
    for got, want in zip(read(a, join(a.family, *halves, d), d), read(a, whole, d)):
        np.testing.assert_allclose(got, want, atol=1e-10)


@pytest.mark.parametrize("d", [2, 3])
def test_only_arms_with_the_area_see_it(d):
    w = _noise(d, seed=1)
    true = st.area_of_polygon(w)
    for a in ARMS.values():
        raw = draw(a.family, w, a.N)
        zeta0, alpha, z = read(a, raw, d)
        np.testing.assert_allclose(zeta0, w.sum(axis=1), atol=1e-12)
        assert np.allclose(alpha, true, atol=1e-10) == a.area
        if a.family == "legendre" and not a.area:  # changing the stored area changes nothing the arm reads
            other = read(a, raw.at[:, -n_pairs(d) :].add(1.0), d)
            assert all(jnp.array_equal(p, q) for p, q in zip((zeta0, alpha, z), other))
        if a.family == "words" and not a.area:  # it reads the words i, 0i, 00i and nothing else
            keep = [st.word_index((0,) * n + (i,), d) for n in range(3) for i in range(1, d + 1)]
            other = read(a, raw.at[:, jnp.asarray([k for k in range(raw.shape[1]) if k not in keep])].add(1.0), d)
            assert all(jnp.array_equal(p, q) for p, q in zip((zeta0, alpha, z), other))


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("words,twin", [("A0w", "A0"), ("Bw", "B")])
def test_raw_words_hold_the_information_of_the_twin(words, twin, d):
    """The inputs of A0 and of B follow from the words of A0w and Bw alone, and the known step gets the same numbers."""
    a, b, w = ARMS[words], ARMS[twin], _noise(d, seed=4)
    zeta0, alpha, z = read(a, draw("words", w), d)
    want = read(b, draw("legendre", w, 3), d)
    seen = dict(zip(words_seen(a, d), jnp.moveaxis(z, -1, 0)))
    s = [jnp.stack([seen[(0,) * n + (i,)] for i in range(1, d + 1)], axis=-1) for n in range(3)]
    flat = [s[0], 3**0.5 * (2 * s[1] - s[0]), 5**0.5 * (12 * s[2] - 6 * s[1] + s[0])]
    if b.area:
        flat.append(jnp.stack([seen[i, j] - seen[j, i] for i, j in st.pairs(d)], axis=-1))
    for got, value in zip((zeta0, alpha, jnp.concatenate(flat, axis=-1)), want):
        np.testing.assert_allclose(got, value, atol=1e-11)


def test_first_coefficients_are_a_prefix():
    w = _noise(3, seed=2)
    np.testing.assert_allclose(first_coefficients(draw("legendre", w, 16), 3, 3), draw("legendre", w, 3), atol=1e-12)


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("name", list(ARMS))
def test_signs_of_the_reversed_noise(name, d):
    """The inputs of the path -W are those of W times fixed signs. The area used in the known step stays."""
    a, w = ARMS[name], _noise(d, seed=3)
    zeta0, alpha, z = read(a, draw(a.family, w, a.N), d)
    zeta0_r, alpha_r, z_r = read(a, draw(a.family, -w, a.N), d)
    np.testing.assert_allclose(z_r, noise_signs(a, d) * z, atol=1e-12)
    np.testing.assert_allclose(zeta0_r, -zeta0, atol=1e-12)
    np.testing.assert_allclose(alpha_r, alpha, atol=1e-12)
