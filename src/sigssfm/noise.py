"""Noise banks. Offline, once per seed.

Training bank: `n` independent noise paths of one map step, each of `m` equal small steps, stored in the
raw form of one arm family (inputs.py) as float32. Block j of the bank uses key derive(seed, "bank", j),
so every arm of a seed reads its inputs from the same paths. The scaled path does not depend on h.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from sigssfm.inputs import draw
from sigssfm.keys import derive, fold

BLOCK = 2048


@partial(jax.jit, static_argnames=("family", "N", "n_blocks", "m", "d", "block"))
def _bank(key, family: str, N: int, n_blocks: int, m: int, d: int, block: int):
    def one(j):
        w = jax.random.normal(fold(key, j), (block, m, d), jnp.float64) / m**0.5
        return draw(family, w, N).astype(jnp.float32)

    return jax.lax.map(one, jnp.arange(n_blocks))


def noise_bank(seed: int, family: str, N: int, n: int, m: int, d: int, block: int = BLOCK) -> jax.Array:
    """(n, raw) float32. n is rounded up to whole blocks and then cut, so a smaller bank is a prefix."""
    n_blocks = -(-n // block)
    out = _bank(derive(seed, "bank"), family, N, n_blocks, m, d, block)
    return out.reshape(n_blocks * block, -1)[:n]
