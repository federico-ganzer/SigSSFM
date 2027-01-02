"""Counter-based random keys.

Every random draw comes from a key derived as  seed -> purpose -> index -> index ...  with
`jax.random.fold_in`, so any noise path can be regenerated from (seed, purpose, block) without
storing it, and all arms of a seed read their inputs from the same noise paths.

    k = derive(seed, "bank", block_index)
"""

from __future__ import annotations

import jax

# Fixed purpose codes. Never renumber: changing a code changes every stored result.
PURPOSES: dict[str, int] = {
    "init": 0,  # network initialisation
    "bank": 1,  # noise paths of the training bank
    "pool_start": 2,  # start states of the pool paths
    "pool": 3,  # noise of the pool paths
    "pairs": 4,  # which two half steps are joined
    "train": 5,  # per-update draws: step lengths, states, noise indices
    "test_start": 6,  # start states of the test paths
    "test_noise": 7,  # noise of the test paths
    "floors": 8,  # nested simulation
    "solver": 9,  # solver runs of arm S
    "checks": 10,  # checks on trained maps
    "test": 100,  # unit tests
}


def root(seed: int) -> jax.Array:
    return jax.random.key(seed)


def fold(key: jax.Array, *indices) -> jax.Array:
    """Fold integer indices (Python ints or traced int arrays) into a key, in order."""
    for i in indices:
        key = jax.random.fold_in(key, i)
    return key


def derive(seed: int, purpose: str, *indices) -> jax.Array:
    if purpose not in PURPOSES:
        raise KeyError(f"unknown purpose {purpose!r}; have {sorted(PURPOSES)}")
    return fold(root(seed), PURPOSES[purpose], *indices)
