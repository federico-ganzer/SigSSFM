"""Networks: MLPs with SiLU units (Equinox), float32 parameters and inputs.

Initialisation: weights uniform on (-1, 1) / sqrt(fan_in), zero biases, and the last layer's weights
times `last_scale`, so that a new map starts close to the known step.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

ACTIVATIONS = {"silu": jax.nn.silu, "tanh": jnp.tanh, "gelu": jax.nn.gelu}


def make_mlp(n_in: int, n_out: int, width: int, depth: int, activation: str, last_scale: float, *, key) -> eqx.nn.MLP:
    """`depth` counts hidden layers."""
    k_net, k_init = jax.random.split(key)
    mlp = eqx.nn.MLP(n_in, n_out, width, depth, activation=ACTIVATIONS[activation], dtype=jnp.float32, key=k_net)
    keys = jax.random.split(k_init, len(mlp.layers))
    W, b = [], []
    for i, (k, layer) in enumerate(zip(keys, mlp.layers)):
        fan_in = layer.weight.shape[1]
        w = jax.random.uniform(k, layer.weight.shape, jnp.float32, -1.0, 1.0) / fan_in**0.5
        W.append(w * (last_scale if i == len(mlp.layers) - 1 else 1.0))
        b.append(jnp.zeros_like(layer.bias))
    mlp = eqx.tree_at(lambda m: [lay.weight for lay in m.layers], mlp, W)
    return eqx.tree_at(lambda m: [lay.bias for lay in m.layers], mlp, b)


def split(net: eqx.Module):
    """(params, static) with params = the trainable float arrays."""
    return eqx.partition(net, eqx.is_inexact_array)


def count_params(net: eqx.Module) -> int:
    return sum(a.size for a in jax.tree.leaves(split(net)[0]))
