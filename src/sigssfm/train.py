"""Training by self-distillation, for one configuration and one seed.

    R = eta E[ |Psi(x, delta, z) - Phi(x, delta, z)|^2 / delta ]                          delta <= delta0
        + (1 - eta) E[ |Psi(x, h, zL * zR) - Psi'(Psi'(x, h/2, zL), h/2, zR)|^2 / h ]      h in [delta0, T]

Psi' is an averaged copy (the teacher), * the joining rule, and no gradient flows through Psi'. Start
states x come from a pool of solver states, noise from the bank. No simulated end points are used as
labels. The teacher is what gets evaluated and saved.

Run directory: config.yaml, env.json, metrics.jsonl, final.json, ckpt/ (state.eqx to resume, teacher.eqx).
Every random draw is keyed by (seed, purpose, index...), so a resumed run continues exactly.
"""

from __future__ import annotations

import json
import math
import time
from functools import partial
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml

from sigssfm import evaluate, floors
from sigssfm.config import config_hash
from sigssfm.flowmap import Correction, map_from_config
from sigssfm.inputs import ARMS, join, read
from sigssfm.keys import derive, fold
from sigssfm.nets import count_params, split
from sigssfm.noise import noise_bank
from sigssfm.problems import make_problem, problem_key
from sigssfm.runlog import JsonlLog, env_info, no_nan
from sigssfm.sde.simulate import heun_path

SMOKE_MAX_STEPS = 200
# Sizes that make a smoke run finish in seconds. Its numbers mean nothing.
SMOKE = {"noise": {"n_paths": 8192}, "pool": {"n_paths": 2048}, "test": {"n_paths": 2000, "fine_steps": 256, "n_quick": 1000}}


def build_problem(cfg):
    p = dict(cfg["problem"])
    return make_problem(p.pop("name"), **p)


# ---- offline data ------------------------------------------------------------------------------------------


@partial(jax.jit, static_argnames=("problem", "n", "times", "small"))
def _pool_block(problem, key, x0, n: int, times: int, small: int):
    dt = problem.T / (times * small)
    dW = jax.random.normal(key, (n, times * small, problem.d), jnp.float64) * dt**0.5
    return heun_path(problem, x0, dW, dt, every=small)[1]


def state_pool(problem, seed: int, n_paths: int, times: int, small_steps: int, block: int = 4096) -> jax.Array:
    """Solver states at `times` + 1 equally spaced times of n_paths paths, flattened to (states, m)."""
    block = min(block, n_paths)
    x0 = problem.start(derive(seed, "pool_start"), n_paths)
    root, small = derive(seed, "pool"), small_steps // times
    out = [_pool_block(problem, fold(root, j), x0[j * block : (j + 1) * block], block, times, small) for j in range(n_paths // block)]
    return jnp.concatenate(out).reshape(-1, problem.m)


def standardisation(arm, bank, d: int, n: int = 2**17):
    """Mean and standard deviation of every input over the bank."""
    z = np.asarray(read(arm, bank[:n], d)[2], dtype=np.float64)
    return z.mean(0), z.std(0)


# ---- one update ----------------------------------------------------------------------------------------------


def make_loss(problem, arm, cfg):
    """loss(net, teacher, key, bank, pool) -> (R, {"match", "distill"})."""
    phi, psi = map_from_config(problem, arm, cfg["map"])
    L, d = cfg["loss"], problem.d
    eta, delta0 = float(L["eta"]), float(L["delta0"])
    B = int(cfg["optim"]["batch"])
    n_match = int(B * eta)
    n_dist = B - n_match

    def noise(raw):
        zeta0, alpha, z = read(arm, raw, d)
        return zeta0.astype(jnp.float64), alpha.astype(jnp.float64), z

    def loss(net, teacher, key, bank, pool):
        k = jax.random.split(key, 9)
        pick = lambda kk, n, size: jax.random.randint(kk, (n,), 0, size)  # noqa: E731
        # matching: short steps against the known step
        x = pool[pick(k[0], n_match, pool.shape[0])]
        h = delta0 * jax.random.uniform(k[1], (n_match,), jnp.float64, 0.5, 1.0)
        zeta0, alpha, z = noise(bank[pick(k[2], n_match, bank.shape[0])])
        gap = psi(net, x, h, zeta0, alpha, z) - phi(x, h, zeta0, alpha)
        match = jnp.mean(jnp.sum(gap**2, axis=1) / h)
        # self-distillation: one step against two half steps of the teacher
        x = pool[pick(k[3], n_dist, pool.shape[0])]
        u = jax.random.uniform(k[4], (n_dist,), jnp.float64)
        is_log = jax.random.uniform(k[5], (n_dist,), jnp.float64) < L["log_share"]
        h = jnp.where(is_log, problem.T * (delta0 / problem.T) ** u, delta0 + (problem.T - delta0) * u)
        left, right = bank[pick(k[6], n_dist, bank.shape[0])], bank[pick(k[7], n_dist, bank.shape[0])]
        x1 = psi(teacher, x, h / 2, *noise(left))
        x2 = jax.lax.stop_gradient(psi(teacher, x1, h / 2, *noise(right)))
        gap = psi(net, x, h, *noise(join(arm.family, left, right, d))) - x2
        distill = jnp.mean(jnp.sum(gap**2, axis=1) / h)
        return eta * match + (1 - eta) * distill, {"match": match, "distill": distill}

    return loss, psi


def make_optimizer(cfg):
    O = cfg["optim"]
    sched = optax.cosine_decay_schedule(O["lr"], O["steps"], alpha=O["lr_final_ratio"])
    return optax.chain(optax.clip_by_global_norm(O["clip"]), optax.adam(sched)), sched


# ---- a run -----------------------------------------------------------------------------------------------------


def smoke_config(cfg: dict) -> dict:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
    for k, v in SMOKE.items():
        out[k].update(v)
    return out


def train(cfg: dict, run_dir: str | Path, smoke: bool = False, resume: bool = True, stop_at: int | None = None) -> dict:
    """Run one configuration with one seed. Returns the final record (also in final.json).
    stop_at: leave after this many updates with status "stopped"; a later call resumes from there."""
    if cfg["arm"] == "S":
        from sigssfm.solver import run_solver

        return run_solver(cfg, run_dir, smoke=smoke)
    if cfg["arm"] not in ARMS:
        raise KeyError(f"unknown arm {cfg['arm']!r}; have {[*ARMS, 'S']}")
    run_dir = Path(run_dir)
    (run_dir / "ckpt").mkdir(parents=True, exist_ok=True)
    full_hash = config_hash(cfg)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=True), encoding="utf-8")
    env = {**env_info(), "config_hash": full_hash, "smoke": smoke}
    (run_dir / "env.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    if smoke:
        cfg = smoke_config(cfg)

    # --- setup ---
    t_setup = time.time()
    seed, O = int(cfg["seed"]), cfg["optim"]
    steps = min(int(O["steps"]), SMOKE_MAX_STEPS) if smoke else int(O["steps"])
    problem, arm = build_problem(cfg), ARMS[cfg["arm"]]
    N, P, T = cfg["noise"], cfg["pool"], cfg["test"]
    bank = noise_bank(seed, arm.family, arm.N, int(N["n_paths"]), int(N["small_steps"]), problem.d)
    pool = state_pool(problem, seed, int(P["n_paths"]), int(P["times"]), int(P["small_steps"]))
    mean, std = standardisation(arm, bank, problem.d)
    W = cfg["net"]
    net = Correction.create(problem, mean, std, W["width"], W["depth"], W["activation"], W["last_scale"], key=derive(seed, "init"))
    params, static = split(net)
    loss, psi = make_loss(problem, arm, cfg)
    opt, sched = make_optimizer(cfg)
    state = (params, params, opt.init(params))  # network, teacher, optimiser
    test = evaluate.TestSet(problem, int(T["n_paths"]), int(T["fine_steps"]), int(T["seed"]))
    test.raw(arm)
    rollout = evaluate.make_rollout(problem, arm, psi)
    table = floors.stored(problem)
    spread = table["spread"][0] if "spread" in table else test.spread
    setup_seconds = time.time() - t_setup

    @jax.jit
    def advance(state, first, bank, pool, idx):
        """Updates first + idx, in one compiled loop."""

        def update(s, i):
            p, t, o = s
            key = derive(seed, "train", first + i)
            (value, parts), g = jax.value_and_grad(
                lambda q: loss(eqx.combine(q, static), eqx.combine(t, static), key, bank, pool), has_aux=True
            )(p)
            upd, o = opt.update(g, o, p)
            p = optax.apply_updates(p, upd)
            a = O["teacher_decay"]
            t = jax.tree.map(lambda e, q: a * e + (1 - a) * q, t, p)
            return (p, t, o), (value, parts["match"], parts["distill"])

        return jax.lax.scan(update, state, idx)

    def errors(teacher, n=None):
        ends = evaluate.end_states(rollout, eqx.combine(teacher, static), test, arm, n)
        return evaluate.path_errors(ends, test), ends

    # --- resume ---
    ck, meta = run_dir / "ckpt" / "state.eqx", run_dir / "ckpt" / "meta.json"
    start, before = 0, 0.0
    if resume and ck.exists() and meta.exists():
        state = eqx.tree_deserialise_leaves(ck, state)
        m = json.loads(meta.read_text(encoding="utf-8"))
        start, before = m["step"], m["train_seconds"]
    log = JsonlLog(run_dir / "metrics.jsonl", start if start else None)
    if start == 0:
        log.write({"step": 0, "event": "setup", "setup_seconds": setup_seconds, "n_inputs": len(mean),
                   "n_params": count_params(net), "spread": spread, "spread_of_test_set": test.spread})  # fmt: skip

    # --- training loop, one compiled chunk between log lines ---
    G = cfg["log"]
    every = min(int(G["every"]), steps)
    eval_at = {round(steps * (i + 1) / G["evals"]) for i in range(int(G["evals"]))} if G["evals"] else set()
    status, reason, train_seconds, step = "done", None, before, start
    last = min(steps, stop_at or steps)
    while step < last:
        n = min(every, last - step)
        t0 = time.time()
        state, (value, match, distill) = advance(state, jnp.asarray(step), bank, pool, jnp.arange(n))
        value = float(jnp.mean(value))
        train_seconds += time.time() - t0
        step += n
        log.write({"step": step, "loss": value, "match": float(jnp.mean(match)), "distill": float(jnp.mean(distill)),
                   "lr": float(sched(step)), "train_seconds": train_seconds})  # fmt: skip
        if not math.isfinite(value):
            status, reason = "halted", "non-finite loss"
        if step < steps and any(step - n < e <= step for e in eval_at) and status == "done":
            quick, _ = errors(state[1], min(int(T["n_quick"]), test.n))
            log.write({"step": step, "event": "eval", **{f"err{K}": v for K, v in quick.items()}})
        if status == "halted" or step == last or step // int(G["ckpt_every"]) > (step - n) // int(G["ckpt_every"]):
            eqx.tree_serialise_leaves(ck, state)
            meta.write_text(json.dumps({"step": step, "train_seconds": train_seconds}), encoding="utf-8")
        if status == "halted":
            break

    if status == "done" and step < steps:
        status, reason = "stopped", f"stop_at {stop_at}"

    # --- final evaluation of the teacher on all test paths ---
    eqx.tree_serialise_leaves(run_dir / "ckpt" / "teacher.eqx", state[1])
    t0 = time.time()
    err, ends = errors(state[1])
    eval_seconds = time.time() - t0
    per_step = evaluate.seconds_per_map_step(rollout, eqx.combine(state[1], static), test, arm)
    final = {
        "status": status, "reason": reason, "arm": arm.name, "problem": problem_key(problem), "seed": seed,
        "steps_done": step, "steps_total": steps, "smoke": smoke, "config_hash": full_hash,
        "n_inputs": len(mean), "n_params": count_params(net), "spread": spread, "spread_of_test_set": test.spread,
        "K": evaluate.report(err, table, arm.name, spread), "slopes": evaluate.slopes(err), "law": evaluate.law(ends, test),
        "train_seconds": train_seconds, "ms_per_update": 1e3 * train_seconds / max(step, 1),
        "setup_seconds": setup_seconds, "eval_seconds": eval_seconds, "us_per_map_step": 1e6 * per_step,
    }  # fmt: skip
    final = no_nan(final)
    (run_dir / "final.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    log.close()
    return final
