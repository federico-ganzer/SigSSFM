"""Precision policy.

float64: noise paths, signature words, Legendre coefficients, areas, states, small steps, path errors.
float32: network parameters and network inputs, and the stored noise bank (the networks read it),
with full-precision float32 matrix products (`jax_default_matmul_precision = "highest"`; the GPU
default would be TF32).

The package enables `jax_enable_x64` on import, so jnp defaults to float64. Always pass a dtype.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

F32 = jnp.float32
F64 = jnp.float64


def f64(x) -> jax.Array:
    return jnp.asarray(x, dtype=F64)


def f32(x) -> jax.Array:
    return jnp.asarray(x, dtype=F32)
