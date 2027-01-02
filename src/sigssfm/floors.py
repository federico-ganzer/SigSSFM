"""Smallest path error a set of noise inputs allows, before any network is trained.

Nested simulation: fix the inputs of all K map steps, draw the rest of the noise again M times, and
measure how much the end point still varies. The root mean square of that conditional spread is the
error of the best possible map, E[X_T | inputs].

    linear inputs (A0, A0p, C, D)   fixed exactly, by Gaussian conditioning of the noise path
    words (B, E, F2, F3)            zeta_0.. are fixed exactly; a regression on the areas (and on the
                                    level-3 coordinates) of all K steps removes the rest. Regression can
                                    only leave too much, so these values are upper bounds.

For one short step of length h and N coefficients per channel, the floor of linear inputs is known:
    floor^2 = h^2 / (4 (2N - 1)) * sum_{i<j} |[V_i, V_j]|^2 + O(h^{5/2})            (`floor_formula`)

data/floors.json holds the floors of the planned benchmarks (absolute, with standard errors) and the
spread of the end point given the start. scripts/floors.py adds others under results/floors/.
"""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as sla

from sigssfm.config import ROOT
from sigssfm.inputs import ARMS, N_PIECES
from sigssfm.keys import derive, fold
from sigssfm.problems import problem_key
from sigssfm.sde.simulate import heun_step
from sigssfm.signature import strat

DATA = Path(__file__).parent / "data" / "floors.json"
TWINS = {"A0w": "A0", "Bw": "B"}  # the same information in another basis, so the same floor


# ---- nested simulation -----------------------------------------------------------------------------------


def _conditioning(base, m: int):
    """(P, Q): the fixed numbers are P w, and w + Q (target - P w) has them equal to the target."""
    if base is None:
        return None
    kind, N = base
    P = strat._legendre_means(N, m) if kind == "legendre" else np.repeat(np.eye(N), m // N, axis=1)
    return P, P.T @ np.linalg.inv(P @ P.T)


@partial(jax.jit, static_argnames=("problem", "K", "M", "m", "base", "words"))
def _nested_one(problem, key, x0, K: int, M: int, m: int, base, words: bool):
    """One start x0 (m_state,): end points (M, n_err) and, if asked, the words of every step (M, K, n_words)."""
    h, d = problem.T / K, problem.d
    cond = _conditioning(base, m)
    dt = h / m

    def one_step(X, j):
        k1, k2 = jax.random.split(fold(key, j))
        w = jax.random.normal(k1, (M, m, d), jnp.float64) / m**0.5
        if cond is not None:
            P, Q = (jnp.asarray(a, jnp.float64) for a in cond)
            target = P @ (jax.random.normal(k2, (m, d), jnp.float64) / m**0.5)
            w = w + jnp.einsum("lk,nkc->nlc", Q, target - jnp.einsum("kl,nlc->nkc", P, w))
        state = strat.zero_state((M,), d) if words else None

        def small(c, wl):
            X, s = c
            X = heun_step(problem, X, wl * h**0.5, dt)
            return (X, strat.append_increment(s, wl, m) if words else None), None

        (X, state), _ = jax.lax.scan(small, (X, state), jnp.swapaxes(w, 0, 1))
        return X, strat.join_levels(*state) if words else None

    X, S = jax.lax.scan(one_step, jnp.broadcast_to(x0, (M, problem.m)), jnp.arange(K))
    return X[:, jnp.asarray(problem.err)], jnp.swapaxes(S, 0, 1) if words else None


def _summary(v) -> tuple[float, float]:
    """Root of the mean conditional variance over the starts, and its standard error."""
    v = np.asarray(v)
    r = float(np.sqrt(v.mean()))
    return r, float(0.5 * v.std(ddof=1) / np.sqrt(len(v)) / max(r, 1e-300))


def commutes(problem, x) -> bool:
    """True if every bracket vanishes in the error components at the states x (n, m)."""
    e = jnp.asarray(problem.err)
    return all(float(jnp.abs(jax.vmap(lambda y: problem.bracket(y, i, j)[e])(x)).max()) < 1e-12 for i, j in strat.pairs(problem.d))


def linear_floor(problem, K: int, base, *, n: int = 400, M: int = 400, m: int = 128, seed: int = 0) -> tuple[float, float]:
    """Floor when only linear numbers of the path are known. base = ("legendre", N), ("increments", N),
    or None: nothing is known, which gives the total spread.

    m straight pieces per map step miss a share (2N - 1) / m of the area that N coefficients leave open
    (16 / m for 16 increments). The result is scaled up for it, unless the noise fields commute."""
    x0 = problem.start(derive(seed, "floors", 0), n)
    v = []
    for i in range(n):
        X, _ = _nested_one(problem, derive(seed, "floors", 1, i), x0[i], K, M, m, base, False)
        v.append(float(jnp.var(X, axis=0, ddof=1).sum()))
    f, se = _summary(v)
    if base is not None and not commutes(problem, x0 + 0.1):
        r = 2 * base[1] - 1 if base[0] == "legendre" else base[1]
        f, se = f / np.sqrt(1 - r / m), se / np.sqrt(1 - r / m)
    return float(f), float(se)


def _left(B: np.ndarray, Y: np.ndarray) -> float:
    """Variance of Y (summed over its columns) that a linear fit on the columns of B leaves."""
    B = B - B.mean(0)
    s = B.std(0)
    B = B[:, s > 1e-9 * (1 + np.abs(s).max())]
    B = B / B.std(0)
    Y = Y - Y.mean(0)
    G = B.T @ B
    G[np.diag_indices_from(G)] += 1e-9 * len(B)
    c = sla.cho_solve(sla.cho_factor(G), B.T @ Y)
    return float(((Y - B @ c) ** 2).sum() / (len(B) - 1 - B.shape[1]))


def _quadratic(X):
    i, j = np.triu_indices(X.shape[1])
    return np.column_stack([X, X[:, i] * X[:, j]])


def _products(U, V):
    """Products within each map step, U (M, K, p), V (M, K, q) -> (M, K p q)."""
    return (U[:, :, :, None] * V[:, :, None, :]).reshape(len(U), -1)


def word_floor(problem, K: int, level: int, *, N: int = 3, n: int = 96, M: int = 3000, m: int = 128, seed: int = 0):
    """Floor with zeta_0..zeta_{N-1} fixed and the areas known (level 2), or the areas and the free level-3
    coordinates (level 3)."""
    d = problem.d
    x0 = problem.start(derive(seed, "floors", 0), n)
    unit = lambda U: (U - U.mean(0)) / (U.std(0) + 1e-12)  # noqa: E731
    flat = lambda U: U.reshape(len(U), -1)  # noqa: E731
    v = []
    for i in range(n):
        X, S = _nested_one(problem, derive(seed, "floors", 1, i), x0[i], K, M, m, ("legendre", N), True)
        Y, A = np.asarray(X), unit(np.asarray(strat.area_from_words(S, d)))
        if level == 2:
            v.append(_left(_quadratic(flat(A)), Y))
            continue
        L3 = unit(np.asarray(strat.level3_from_words(S, d)))
        lean = np.column_stack([_quadratic(flat(A)), flat(L3)])
        mid = np.column_stack([lean, _products(A, L3)])
        fits = [_left(lean, Y), _left(mid, Y)]
        if d == 2 or K <= 2:
            fits.append(_left(np.column_stack([mid, _products(L3, L3)]), Y))
        v.append(min(fits))
    return _summary(v)


def floor(problem, arm: str, K: int, **kw) -> tuple[float, float]:
    """(floor, standard error) of an arm by nested simulation."""
    a = ARMS[TWINS.get(arm, arm)]
    if a.family == "increments":
        return linear_floor(problem, K, ("increments", N_PIECES), **kw)
    if not a.area:
        return linear_floor(problem, K, ("legendre", a.N), **kw)
    if a.z == "words2":  # the words to level 2 hold zeta_0, zeta_1 and the areas
        return word_floor(problem, K, 2, N=2, **kw)
    return word_floor(problem, K, 2 if a.name == "B" else 3, **kw)


def spread(problem, **kw) -> tuple[float, float]:
    """Standard deviation of the end point (error components) given the start."""
    return linear_floor(problem, 4, None, **kw)


def floor_formula(problem, x, h: float, N: int) -> float:
    """Leading term of the one-step floor at state x."""
    total = sum(jnp.sum(problem.bracket(x, i, j)[jnp.asarray(problem.err)] ** 2) for i, j in strat.pairs(problem.d))
    return float(h * jnp.sqrt(total / (4 * (2 * N - 1))))


# ---- stored floors ---------------------------------------------------------------------------------------


def stored(problem, root: Path = ROOT) -> dict:
    """{"spread": [value, se], "<arm>": {"<K>": [value, se]}} from data/floors.json and results/floors/."""
    key = problem_key(problem)
    out = dict(json.loads(DATA.read_text(encoding="utf-8")).get(key, {})) if DATA.exists() else {}
    for f in sorted((root / "results" / "floors").glob("*.json")):
        for k, v in json.loads(f.read_text(encoding="utf-8")).get(key, {}).items():
            if isinstance(v, dict):
                out[k] = {**v, **out.get(k, {})}  # data/floors.json wins
            else:
                out.setdefault(k, v)
    return out | {new: out[old] for new, old in TWINS.items() if old in out}
