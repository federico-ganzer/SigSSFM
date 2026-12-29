"""Ito features carried over from the FK-PINN code: Signax backend vs the sparse recursion, Signax
layout, and the exact discrete Ito-Stratonovich identity."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import signax
from signax import utils as sxu

from sigssfm.signature import dense_index, ito_signature, time_augmented_increments, word_tables


def _increments(d, n=300, M=32, dt=1e-3, seed=0):
    dW = jax.random.normal(jax.random.key(seed), (n, M, d), jnp.float64) * np.sqrt(dt)
    return time_augmented_increments(dW, dt)


@pytest.mark.parametrize("d,N,N0", [(1, 3, 2), (2, 2, 2), (3, 2, 1)])
def test_signax_equals_sparse(d, N, N0):
    T = word_tables(d, N, N0)
    dWh = _increments(d)
    S_dense, S_sparse = ito_signature(dWh, T, "signax"), ito_signature(dWh, T, "sparse")
    assert S_dense.dtype == jnp.float64
    np.testing.assert_allclose(S_dense, S_sparse, rtol=0, atol=1e-12)


@pytest.mark.parametrize("d,depth", [(1, 4), (2, 3)])
def test_dense_index_matches_signax_layout(d, depth):
    n = d + 1
    flat = jnp.arange(sum(n**k for k in range(1, depth + 1)), dtype=jnp.float64)
    levels = sxu.unravel_signature(flat, n, depth)
    for k in range(1, depth + 1):
        for w in itertools.product(range(n), repeat=k):
            assert int(levels[k - 1][w]) == dense_index(w, d)


def test_ito_stratonovich_identity_word_11():
    """Strat S^{11} = W_t^2 / 2, left-point Ito S^{11} = (W_t^2 - sum dW^2) / 2, per path."""
    n, M, dt = 200, 16, 1e-3
    dWh = _increments(1, n=n, M=M, dt=dt, seed=3)
    T = word_tables(1, 2, 0)  # words 1, 11
    S_ito = ito_signature(dWh, T, "signax")
    j11 = 1 + T.closure.index((1, 1))
    path = jnp.concatenate([jnp.zeros((M, 1, 2)), jnp.cumsum(jnp.moveaxis(dWh, 0, 1), axis=1)], axis=1)
    strat11 = signax.signature(path, 2)[:, dense_index((1, 1), 1)]
    np.testing.assert_allclose(strat11 - S_ito[:, j11], 0.5 * jnp.sum(dWh[..., 1] ** 2, axis=0), rtol=1e-10, atol=1e-13)
