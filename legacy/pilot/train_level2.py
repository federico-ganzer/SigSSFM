"""Same training as train_fast.py, with one more input set: the raw signature to level 2 alone (10 words that hold noise, no Legendre coefficients)."""
import os, runpy, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import train_sig as T, jax.numpy as jnp
T.ARMS["SIG2"] = (10, lambda z: z[:, jnp.array([1, 2]+list(range(4, 12)))])
runpy.run_path(os.path.join(HERE, "train_fast.py"), run_name="__main__")
