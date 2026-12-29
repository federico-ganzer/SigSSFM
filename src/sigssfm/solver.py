"""Arm S: the second-order step used as a solver, with the inputs of arm B and no network.

It sets the price of an error level in drift evaluations: one per step. A map pays off only where it
reaches the same error with fewer, or where one drift evaluation costs more than the network call.
"""

from __future__ import annotations

import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from sigssfm import evaluate, floors
from sigssfm.config import config_hash
from sigssfm.keys import derive, fold
from sigssfm.problems import make_problem, problem_key
from sigssfm.runlog import env_info, no_nan
from sigssfm.signature import strat


@partial(jax.jit, static_argnames=("problem", "fine", "K"))
def _solve_block(problem, key, x0, fine: int, K: int):
    """End states after K second-order steps along the test paths of one block."""
    w = evaluate._fine_noise(key, problem.d, fine).reshape(evaluate.BLOCK, K, fine // K, problem.d)
    w = w * (K / evaluate.K_MAX) ** 0.5  # increments in units of sqrt(T / K)
    h = problem.T / K
    zeta0, alpha = w.sum(axis=2), strat.area_of_polygon(w)

    def step(x, noise):
        z, a = noise
        return jax.vmap(lambda xi, zi, ai: problem.compose(xi, problem.small_step(xi, h, zi, ai)))(x, z, a), None

    return jax.lax.scan(step, x0, (jnp.swapaxes(zeta0, 0, 1), jnp.swapaxes(alpha, 0, 1)))[0]


def solver_errors(test: evaluate.TestSet, steps, n: int | None = None) -> dict[int, float]:
    """Path error against the number of steps, on the first n test paths."""
    p, n = test.problem, n or test.n
    e, root, out = list(p.err), derive(test.seed, "test_noise"), {}
    for K in steps:
        se = 0.0
        for j in range(n // evaluate.BLOCK):
            s = slice(j * evaluate.BLOCK, (j + 1) * evaluate.BLOCK)
            X = np.asarray(_solve_block(p, fold(root, j), jnp.asarray(test.x0[s]), test.fine, int(K)))
            se += float(((X[:, e] - test.xT[s][:, e]) ** 2).sum())
        out[int(K)] = float(np.sqrt(se / (n // evaluate.BLOCK * evaluate.BLOCK)))
    return out


def run_solver(cfg: dict, run_dir: str | Path, smoke: bool = False) -> dict:
    """The run of arm S. Same output files as a training run, without checkpoints."""
    from sigssfm.train import smoke_config

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    full_hash = config_hash(cfg)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=True), encoding="utf-8")
    (run_dir / "env.json").write_text(json.dumps({**env_info(), "config_hash": full_hash, "smoke": smoke}, indent=2), encoding="utf-8")
    cfg = smoke_config(cfg) if smoke else cfg
    spec = dict(cfg["problem"])
    problem, T, t0 = make_problem(spec.pop("name"), **spec), cfg["test"], time.time()
    test = evaluate.TestSet(problem, int(T["n_paths"]), int(T["fine_steps"]), int(T["seed"]))
    table = floors.stored(problem)
    spread = table["spread"][0] if "spread" in table else test.spread
    steps = [int(k) for k in cfg["solver"]["steps"] if int(T["fine_steps"]) % int(k) == 0]
    err = solver_errors(test, steps, min(int(T["n_quick"]), test.n))
    final = {"status": "done", "arm": "S", "problem": problem_key(problem), "seed": int(cfg["seed"]), "smoke": smoke,
             "config_hash": full_hash, "spread": spread, "drift_evaluations_per_step": 1,
             "K": {str(k): {"error": v, "error_pct": 100 * v / spread} for k, v in err.items()},
             "slopes": evaluate.slopes(err), "seconds": time.time() - t0}  # fmt: skip
    final = no_nan(final)
    (run_dir / "final.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    return final
