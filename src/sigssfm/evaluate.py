"""Test paths and path errors.

Test set: n paths of `fine` small steps from t = 0 to T, the same for every arm and seed. A map with K
steps reads its inputs from these paths, and the reference is the solver run on the same paths.

    noise      raw inputs of the 8 finest map steps, one file per arm family and number of channels.
               They do not depend on the system, so all systems with d channels share them. Coarser map
               steps are joined from them.
    reference  start and end states of every path, one file per system, and the spread of the end point
               given the start (from second, independent paths of the first n_pairs starts)

Both are built on first use from counter-based keys and cached under results/cache/ (delete the folder
at any time). Error of a map after K steps:  eps_K = (E |X_T - X_T^map|^2)^(1/2) over problem.err.
"""

from __future__ import annotations

import os
import re
import time
from functools import partial
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from sigssfm.config import ROOT
from sigssfm.inputs import N_LEGENDRE, Arm, draw, first_coefficients, join, read
from sigssfm.keys import derive, fold
from sigssfm.problems import problem_key
from sigssfm.sde.simulate import heun_path

K_MAX = 8
KS = (1, 2, 4, 8)
BLOCK = 1000
_SECOND = 10**6  # block offset of the second paths used for the spread


def _save(path: Path, writer) -> None:
    """Write to a temporary file, then rename: parallel runs never read a half-written cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp{path.suffix}")
    writer(tmp)
    os.replace(tmp, path)


@partial(jax.jit, static_argnames=("d", "fine"))
def _fine_noise(key, d: int, fine: int):
    """(BLOCK, K_MAX, fine / K_MAX, d) increments in units of sqrt(T / K_MAX)."""
    m = fine // K_MAX
    return jax.random.normal(key, (BLOCK, K_MAX, m, d), jnp.float64) / m**0.5


@partial(jax.jit, static_argnames=("family", "d", "fine"))
def _raw_block(key, family: str, d: int, fine: int):
    w = _fine_noise(key, d, fine)
    return draw(family, w.reshape(-1, fine // K_MAX, d), N_LEGENDRE).reshape(BLOCK, K_MAX, -1).astype(jnp.float32)


@partial(jax.jit, static_argnames=("problem", "fine"))
def _end_block(problem, key, x0, fine: int):
    dW = _fine_noise(key, problem.d, fine).reshape(BLOCK, fine, problem.d) * (problem.T / K_MAX) ** 0.5
    return heun_path(problem, x0, dW, problem.T / fine)


class TestSet:
    __test__ = False  # not a pytest class

    def __init__(self, problem, n: int = 200_000, fine: int = 4096, seed: int = 4242, n_pairs: int = 50_000,
                 cache: Path | None = None):  # fmt: skip
        if n % BLOCK or fine % (16 * K_MAX):
            raise ValueError(f"n must be a multiple of {BLOCK} and fine a multiple of {16 * K_MAX}")
        self.problem, self.n, self.fine, self.seed = problem, n, fine, seed
        self.n_pairs = min(n_pairs, n)
        self.cache = Path(cache or ROOT / "results" / "cache")
        self._raw: dict[str, np.ndarray] = {}
        self.x0, self.xT, self.spread = self._reference()

    def _tag(self) -> str:
        return f"n{self.n}_f{self.fine}_s{self.seed}"

    def _reference(self):
        slug = re.sub(r"[^A-Za-z0-9.=_-]+", "_", problem_key(self.problem)).strip("_")
        path = self.cache / f"reference_{slug}_{self._tag()}.npz"
        if not path.exists():
            p, root = self.problem, derive(self.seed, "test_noise")
            x0 = p.start(derive(self.seed, "test_start"), self.n)
            blocks = range(self.n // BLOCK)
            xT = np.concatenate([np.asarray(_end_block(p, fold(root, j), x0[j * BLOCK : (j + 1) * BLOCK], self.fine)) for j in blocks])
            pairs = range(-(-self.n_pairs // BLOCK))
            x2 = np.concatenate([np.asarray(_end_block(p, fold(root, _SECOND + j), x0[j * BLOCK : (j + 1) * BLOCK], self.fine)) for j in pairs])
            e = list(p.err)
            var = 0.5 * ((xT[: len(x2)][:, e] - x2[:, e]) ** 2).sum(1)
            _save(path, lambda f: np.savez(f, x0=np.asarray(x0), xT=xT, spread=np.sqrt(var.mean())))
        with np.load(path) as f:
            return f["x0"], f["xT"], float(f["spread"])

    def raw(self, arm: Arm) -> np.ndarray:
        """(n, K_MAX, raw) float32, read from disk on demand."""
        if arm.family not in self._raw:
            path = self.cache / f"noise_{arm.family}_d{self.problem.d}_{self._tag()}.npy"
            if not path.exists():
                root = derive(self.seed, "test_noise")
                out = np.concatenate([np.asarray(_raw_block(fold(root, j), arm.family, self.problem.d, self.fine))
                                      for j in range(self.n // BLOCK)])  # fmt: skip
                _save(path, lambda f: np.save(f, out))
            self._raw[arm.family] = np.load(path, mmap_mode="r")
        return self._raw[arm.family]


# ---- rolling out a map -----------------------------------------------------------------------------------


def make_rollout(problem, arm: Arm, psi):
    """rollout(net, x0 (n, m), raw (n, 8, raw)) -> {K: end states (n, m)} for K = 8, 4, 2, 1."""
    d = problem.d

    def run(net, x, raw):
        K = raw.shape[1]
        h = jnp.full((x.shape[0],), problem.T / K, jnp.float64)
        for j in range(K):
            zeta0, alpha, z = read(arm, raw[:, j], d)
            x = psi(net, x, h, zeta0.astype(jnp.float64), alpha.astype(jnp.float64), z)
        return x

    def rollout(net, x0, raw):
        if arm.family == "legendre":
            raw = first_coefficients(raw, arm.N, d)
        out, K = {}, raw.shape[1]
        while K >= 1:
            out[K] = run(net, x0, raw)
            if K > 1:
                raw = join(arm.family, raw[:, 0::2], raw[:, 1::2], d)
            K //= 2
        return out

    return eqx.filter_jit(rollout)


def end_states(rollout, net, test: TestSet, arm: Arm, n: int | None = None, batch: int = 20_000) -> dict[int, np.ndarray]:
    n = n or test.n
    raw, parts = test.raw(arm), []
    for i in range(0, n, batch):
        s = slice(i, min(i + batch, n))
        parts.append({K: np.asarray(v) for K, v in rollout(net, jnp.asarray(test.x0[s]), jnp.asarray(np.asarray(raw[s]))).items()})
    return {K: np.concatenate([p[K] for p in parts]) for K in KS}


def seconds_per_map_step(rollout, net, test: TestSet, arm: Arm, n: int = 20_000) -> float:
    """Wall-clock of one map step for one path: reading the inputs, joining them, and the network. The rollout
    must be compiled already. One call takes 8 + 4 + 2 + 1 steps."""
    n = min(n, test.n)
    end_states(rollout, net, test, arm, n)
    t0 = time.time()
    end_states(rollout, net, test, arm, n)
    return (time.time() - t0) / (n * sum(KS))


def path_errors(ends: dict[int, np.ndarray], test: TestSet) -> dict[int, float]:
    e = list(test.problem.err)
    return {K: float(np.sqrt(((X[:, e] - test.xT[: len(X)][:, e]) ** 2).sum(1).mean())) for K, X in ends.items()}


def law(ends: dict[int, np.ndarray], test: TestSet) -> dict[int, dict]:
    """Mean and covariance of the end point against the reference, over all state components.
    mean_error: length of the difference of the means. cov_error: Frobenius norm, relative to the reference."""
    out, ref = {}, test.xT
    c0 = np.cov(ref, rowvar=False)
    for K, X in ends.items():
        c = np.cov(X, rowvar=False)
        out[K] = {"mean_error": float(np.linalg.norm(X.mean(0) - ref.mean(0))),
                  "cov_error": float(np.linalg.norm(c - c0) / np.linalg.norm(c0))}  # fmt: skip
    return out


def report(errors: dict[int, float], floors: dict, arm: str, spread: float) -> dict:
    """Errors, floors and learning errors per K. eps^2 = floor^2 + learning^2 holds exactly for the true
    floor; `learning` is nan where the measured error lies below the stored floor (sampling error)."""
    out = {}
    for K, e in errors.items():
        f = (floors.get(arm) or {}).get(str(K), [float("nan")])[0]
        out[str(K)] = {"error": e, "floor": f, "learning": float(np.sqrt(e * e - f * f)) if e >= f else float("nan"),
                       "error_pct": 100 * e / spread, "floor_pct": 100 * f / spread}  # fmt: skip
    return out


def slopes(errors: dict[int, float]) -> dict[str, float]:
    """Local order of the path error in the step length, between K and 2K steps."""
    Ks = sorted(errors)
    return {f"{a}-{b}": float(np.log(errors[a] / errors[b]) / np.log(b / a)) for a, b in zip(Ks, Ks[1:])}
