"""Checks on trained maps, without training.

    uv run python scripts/map_checks.py noise area draw time

    noise   inputs taken from another path
    area    area of B replaced by its best estimate
    draw    area of B drawn from the coefficients, compared by the law of the end point
    time    microseconds per path on one core

Writes results/checks/<check>_<system>.csv.
"""

# ruff: noqa: E402
from __future__ import annotations

import os
import sys

if __name__ == "__main__" and "time" in sys.argv[1:]:  # before JAX starts
    os.environ.update(NPROC="1", OMP_NUM_THREADS="1")

import argparse
import csv
import itertools
import time
from collections import defaultdict
from functools import partial
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import yaml
from path_plots import Map
from preprint_figures import _agree, _load
from summary import paired_ratio, steps_needed, table

from sigssfm import evaluate
from sigssfm.config import ROOT
from sigssfm.flowmap import Correction, make_map, map_from_config
from sigssfm.inputs import ARMS, draw, first_coefficients, join, n_inputs, n_pairs, read
from sigssfm.keys import derive, fold
from sigssfm.problems import problem_key
from sigssfm.signature import strat
from sigssfm.train import build_problem

KS = evaluate.KS
ALL = ("A0", "A0p", "B", "C", "D", "E", "F2", "F3")
# run folder without the arm, parameter folder, arms
SYSTEMS = {"vehicle c=1": ("vehicle-odd_even-h", "c1", ALL), "vehicle c=0.5": ("vehicle-odd_even-h", "c0.5", ("A0", "A0p", "B")),
           "vehicle c=0": ("vehicle-odd_even-h", "c0", ("A0", "A0p", "B")), "vehicle weak noise": ("vehicle-weak-odd_even-h", "default", ("A0", "B")),
           "magnet": ("magnet-odd_even-h", "default", ALL)}  # fmt: skip


def _read(arm, raw, d):
    return read(arm, first_coefficients(raw, arm.N, d) if arm.family == "legendre" else raw, d)


def own(key, arm, raw, d):
    return _read(arm, raw, d)


def other_path(key, arm, raw, d):
    return _read(arm, jnp.roll(raw, 1, axis=0), d)


def other_path_networks(key, arm, raw, d):
    zeta0, alpha, z = _read(arm, raw, d)
    return zeta0, alpha, jnp.roll(z, 1, axis=0)


def _series(raw, d, N: int):
    return raw[..., : N * d].reshape(*raw.shape[:-1], N, d)


def _redrawn(key, raw, d):
    """Exact draw of alpha given zeta_0..zeta_2: the later terms come from another path."""
    zeta, alpha = _series(raw, d, 4), raw[..., -n_pairs(d) :]
    mixed = jnp.concatenate([zeta[:, :3], jnp.roll(zeta[:, 3:], 1, axis=0)], axis=1)
    return strat.area_estimate(mixed) + jnp.roll(alpha - strat.area_estimate(zeta), 1, axis=0)


RULES = {
    "own": lambda key, raw, d: raw[..., -n_pairs(d) :],
    "redrawn": _redrawn,
    "drawn": lambda key, raw, d: strat.draw_area(key, _series(raw, d, 3)),
    "estimate": lambda key, raw, d: strat.area_estimate(_series(raw, d, 3)),
}


def new_area(rule: str, known_step: bool = True, networks: bool = True):
    def change(key, arm, raw, d):
        zeta0, alpha, z = _read(arm, raw, d)
        new = RULES[rule](key, raw, d)
        return zeta0, new if known_step else alpha, jnp.concatenate([z[..., : -n_pairs(d)], new], axis=-1) if networks else z

    return change


CHANGES = {"own": own, "other path": other_path, "other path, networks": other_path_networks,
           "estimate": new_area("estimate"), "estimate, known step": new_area("estimate", networks=False),
           "estimate, networks": new_area("estimate", known_step=False),
           "redrawn": new_area("redrawn"), "drawn": new_area("drawn")}  # fmt: skip
CHECKS = {"noise": ("own", "other path", "other path, networks"),
          "area": ("own", "estimate", "estimate, known step", "estimate, networks"),
          "draw": ("own", "redrawn", "drawn", "estimate")}  # fmt: skip
PATHS = {"noise": 20_000, "area": 50_000, "draw": 50_000}


_join = jax.jit(join, static_argnums=(0, 3))


@eqx.filter_jit
def _feed(change, key, arm, raw, d):
    zeta0, alpha, z = change(key, arm, raw.astype(jnp.float64), d)
    return zeta0, alpha, z.astype(jnp.float32)


@eqx.filter_jit
def _apply(psi, net, *a):
    return psi(net, *a)


def rollout(m: Map, x0, raw, change, key, batch: int = 20_000) -> dict[int, np.ndarray]:
    """{K: end states (n, m)}. raw (n, 8, .) holds the inputs of the finest steps."""
    d, out = m.problem.d, defaultdict(list)
    for i in range(0, len(x0), batch):
        start, r = jnp.asarray(x0[i : i + batch]), jnp.asarray(raw[i : i + batch])
        if m.arm.family == "legendre":
            r = first_coefficients(r, max(m.arm.N, 4), d)
        for K in sorted(KS, reverse=True):
            x, h = start, jnp.full((len(start),), m.problem.T / K, jnp.float64)
            for j in range(K):
                x = _apply(m.psi, m.net, x, h, *_feed(change, fold(key, i, K, j), m.arm, r[:, j], d))
            out[K].append(np.asarray(x))
            r = _join(m.arm.family, r[:, 0::2], r[:, 1::2], d) if K > 1 else r
    return {K: np.concatenate(v) for K, v in out.items()}


def error_pct(ends: dict, xT, e: list[int], spread: float) -> dict[int, float]:
    return {K: 100 * float(((X[:, e] - xT[:, e]) ** 2).sum(1).mean() ** 0.5) / spread for K, X in ends.items()}


def directions(e: int) -> np.ndarray:
    """Unit vectors along all (+-1, 0) patterns, up to sign."""
    v = np.array([u for u in itertools.product((1, 0, -1), repeat=e) if any(u) and next(c for c in u if c) > 0], float)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def law(X, X2, true, true2, spread: float) -> dict[str, float]:
    """Errors in variance given the start and in Wasserstein-1 distance, %. X and X2 share starts, not noise."""
    U = directions(X.shape[1])
    return {"variance_pct": 100 * float(((X - X2) ** 2).sum(1).mean() / ((true - true2) ** 2).sum(1).mean() - 1),
            "distance_pct": 100 * float(np.mean([np.abs(np.sort(X @ u) - np.sort(true @ u)).mean() for u in U])) / spread}  # fmt: skip


def other_ends(problem, test: evaluate.TestSet, n: int) -> np.ndarray:
    """True end points from the same starts with other noise."""
    B, x0 = evaluate.BLOCK, test.x0[:n]
    if not np.ptp(x0, axis=0).any():
        return np.roll(test.xT[:n], B, axis=0)
    root, blocks = derive(test.seed, "test_noise"), n // B
    return np.concatenate([np.asarray(evaluate._end_block(problem, fold(root, (j - 1) % blocks), jnp.asarray(x0[j * B : (j + 1) * B]), test.fine))
                           for j in range(blocks)])  # fmt: skip


def _fine_path(key, n: int, d: int, m: int = 256):
    return jax.random.normal(key, (n, m, d), jnp.float64) / m**0.5


def _short_rule(key, n: int, d: int, N: int = 3):
    k1, k2 = jax.random.split(key)
    zeta = jax.random.normal(k1, (n, N, d), jnp.float64)
    return jnp.concatenate([zeta.reshape(n, -1), strat.draw_area(k2, zeta)], axis=1)


DRAWINGS = {
    "3 coefficients": lambda key, n, d: jax.random.normal(key, (n, 3 * d), jnp.float64),
    "increments, area by the short rule": partial(_short_rule, N=1),
    "3 coefficients, area by the short rule": _short_rule,
    "3 coefficients, area of a fine path": lambda key, n, d: draw("legendre", _fine_path(key, n, d), 3),
    "words to level 3 of a fine path": lambda key, n, d: draw("words", _fine_path(key, n, d)),
}


def timings(maps: dict[str, Map], n: int = 4096, rounds: int = 40) -> dict[str, tuple[float, float, float]]:
    """{part: (lower quartile, median, upper quartile)} in microseconds per path."""
    p = maps["B"].problem
    d, key = p.d, derive(0, "checks", 1)
    w, h, B, phi = _fine_path(key, n, d), jnp.full((n,), p.T / 4, jnp.float64), maps["B"], jax.jit(make_map(p)[0])
    zeta0, alpha, z = read(B.arm, draw("legendre", w, 3).astype(jnp.float32), d)
    zeta0, alpha = zeta0.astype(jnp.float64), alpha.astype(jnp.float64)
    x = phi(p.start(key, n), h, zeta0, alpha)
    jobs = {}
    for name, m in maps.items():
        raw = draw(m.arm.family, w, m.arm.N).astype(jnp.float32)

        def step(net, x, h, raw, m=m):
            zeta0, alpha, z = read(m.arm, raw, d)
            return m.psi(net, x, h, zeta0.astype(jnp.float64), alpha.astype(jnp.float64), z)

        jobs[f"map step {name}"] = partial(eqx.filter_jit(step), m.net, x, h, raw)
    jobs["network call B"] = partial(eqx.filter_jit(lambda net, *a: jax.vmap(net)(*a)), B.net, x, h, zeta0, z)
    jobs["solver step"] = partial(phi, x, h, zeta0, alpha)
    jobs["drift"] = partial(jax.jit(jax.vmap(p.V0)), x)
    for name, f in DRAWINGS.items():
        jobs[name] = partial(jax.jit(partial(f, n=n, d=d)), key)
    for f in jobs.values():
        jax.block_until_ready(f())  # compiles
    seconds = defaultdict(list)
    for _ in range(rounds):
        for name, f in jobs.items():
            jax.block_until_ready(f())  # fills the cache
            t0 = time.perf_counter()
            jax.block_until_ready(f())
            seconds[name].append(time.perf_counter() - t0)
    return {name: tuple(float(q) for q in 1e6 * np.quantile(t, (0.25, 0.5, 0.75)) / n) for name, t in seconds.items()}


def price(t: dict, K: int, n: float) -> tuple[tuple[float, float, float], ...]:
    """Cost of K map steps, of n solver steps, and the extra drift cost that makes them equal. Inputs given, then drawn."""
    out = []
    for a, b in ((0.0, 0.0), (t["3 coefficients, area by the short rule"][1], t["increments, area by the short rule"][1])):
        x, y = K * (t["map step B"][1] + a), n * (t["solver step"][1] + b)
        out.append((x, y, (x - y) / (n - K)))
    return tuple(out)


def one_core(cpu: int = 2) -> None:
    if sys.platform == "win32":
        import ctypes

        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        if not k.SetProcessAffinityMask(k.GetCurrentProcess(), 1 << cpu):
            raise OSError(ctypes.get_last_error(), "SetProcessAffinityMask failed")
    else:
        os.sched_setaffinity(0, {cpu})


def _save(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {path}", flush=True)


def check_maps(check: str, system: str, arms, seeds, a) -> list[dict]:
    runs, sub, have = SYSTEMS[system]
    rows, test, n = [], None, a.paths or PATHS[check]
    for arm in [x for x in have if x in arms]:
        maps, T, stored = _load([Path(a.results) / f"{runs}__{arm}" / sub / f"seed{s}" for s in seeds], {})
        p, e = maps[0].problem, list(maps[0].problem.err)
        if test is None:
            test = evaluate.TestSet(p, int(T["n_paths"]), int(T["fine_steps"]), int(T["seed"]), cache=a.cache)
            true, x0 = test.xT[:n, e], test.x0[:n]
            true2 = other_ends(p, test, n)[:, e] if check == "draw" else None
        raw = np.asarray(test.raw(maps[0].arm)[:n])
        for s, m, st in zip(seeds, maps, stored):
            m = m._replace(psi=maps[0].psi)  # compile once
            key = derive(s, "checks", 2)
            for c in CHECKS[check] if check == "noise" or arm == "B" else ("own",):
                ends = rollout(m, x0, raw, CHANGES[c], fold(key, 0))
                err = error_pct(ends, test.xT[:n], e, T["spread"])
                if c == "own":
                    for K in KS:
                        _agree(err[K], st[K], 0.05, f"{system}, {arm}, seed {s}, {K} steps")
                more = {K: {} for K in KS}
                if check == "draw":
                    ends2 = rollout(m, x0, np.roll(raw, evaluate.BLOCK, axis=0), CHANGES[c], fold(key, 1))
                    more = {K: law(ends[K][:, e], ends2[K][:, e], true, true2, T["spread"]) for K in KS}
                rows += [{"system": system, "arm": arm, "seed": s, "change": c, "K": K, "error_pct": err[K], **more[K]} for K in KS]
            print(f"  {check}: {system}, {arm}, seed {s} done", flush=True)
    return rows


def show(rows: list[dict], value: str, text: str) -> None:
    by = defaultdict(list)
    for r in rows:
        by[r["arm"], r["change"], r["K"]].append(r[value])
    print(f"\n{rows[0]['system']}: {text}\n")
    table(["Arm", "Noise", *[f"K = {K}" for K in KS]], [[a, c, *(f"{np.mean(by[a, c, K]):.3g}" for K in KS)] for a, c in dict.fromkeys((a, c) for a, c, _ in by)])


def check_time(system: str, a) -> None:
    runs, sub, _ = SYSTEMS[system]
    cfg = yaml.safe_load((Path(a.results) / f"{runs}__B" / sub / "seed0" / "config.yaml").read_text(encoding="utf-8"))
    p, maps = build_problem(cfg), {}  # random weights
    for name in ALL:
        arm, q = ARMS[name], n_inputs(ARMS[name], p.d)
        net = Correction.create(p, np.zeros(q), np.ones(q), **cfg["net"], key=derive(0, "checks", 3))
        maps[name] = Map(p, arm, net, map_from_config(p, arm, cfg["map"])[1], {})
    t = timings(maps, rounds=a.rounds)
    _save(Path(a.results) / "checks" / f"time_{slug(system)}.csv", [{"system": system, "part": k, "low_us": v[0], "median_us": v[1], "high_us": v[2]} for k, v in t.items()])
    print(f"\n{system}: microseconds per path, median (quartiles)\n")
    table(["Part", "µs"], [[k, f"{mid:.3f} ({low:.3f} to {high:.3f})"] for k, (low, mid, high) in t.items()])
    with open(Path(a.results) / "summary.csv", encoding="utf-8", newline="") as f:
        err = defaultdict(list)
        for r in csv.DictReader(f):
            if r["problem"] == problem_key(p) and r["arm"] in ("B", "S"):
                err[r["arm"], int(r["K"])].append(float(r["error_pct"]))
    solver = {K: np.mean(v) for (arm, K), v in err.items() if arm == "S"}
    body = []
    for K in (4, 8):
        n = steps_needed(solver, float(np.mean(err["B", K])))
        for inputs, (x, y, extra) in zip(("given", "drawn, short rule"), price(t, K, n)):
            body.append([inputs, str(K), f"{n:.0f}", f"{x:.1f}", f"{y:.1f}", f"{extra:+.3f} ({extra / t['network call B'][1]:+.2f})"])
    print("\nOne path at the error of B. Last column: how much more a drift evaluation must cost for both to cost the same (below 0: the map is cheaper as it is).\n")
    table(["Inputs", "Map steps", "Solver steps", "Map, µs", "Solver, µs", "Extra cost per drift, µs (network calls)"], body)


def slug(system: str) -> str:
    return system.replace(" ", "-").replace("=", "")


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checks", nargs="+", choices=[*CHECKS, "time"])
    ap.add_argument("--systems", nargs="+", choices=list(SYSTEMS), default=None, help="default: all for area, those with every arm for the others")
    ap.add_argument("--arms", nargs="+", choices=ALL, default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    ap.add_argument("--paths", type=int, default=None, help="test paths per map")
    ap.add_argument("--rounds", type=int, default=40, help="rounds of the timing")
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--cache", default=None, help="folder of the test paths, results/cache by default")
    a = ap.parse_args(argv)
    full = [s for s, v in SYSTEMS.items() if v[2] == ALL]
    for check in a.checks:
        for system in a.systems or (list(SYSTEMS) if check == "area" else full):
            if check == "time":
                one_core()
                check_time(system, a)
                continue
            arms = a.arms or {"noise": ALL, "area": ("A0", "B"), "draw": ("B",)}[check]
            rows = check_maps(check, system, arms, a.seeds, a)
            if check == "draw":
                show(rows, "variance_pct", "variance of the end point given the start, off by %")
                show(rows, "distance_pct", "distance between the laws of map and true end point, % of the spread")
            else:
                show(rows, "error_pct", "path error, % of the spread")
            if check == "area" and {"A0", "B"} <= {r["arm"] for r in rows} and len(a.seeds) > 1:
                err = {(r["arm"], r["change"], r["K"], r["seed"]): r["error_pct"] for r in rows}
                pairs = [paired_ratio([err["B", "estimate", K, s] for s in a.seeds], [err["A0", "own", K, s] for s in a.seeds]) for K in KS]
                print("\nB with the estimate against A0, same paths, paired by seed: ratio (95% interval), seeds below 1\n")
                table([f"K = {K}" for K in KS], [[f"{c['ratio']:.3f} ({c['low']:.3f} to {c['high']:.3f}), {c['seeds_lower']}/{c['seeds']}" for c in pairs]])
            _save(Path(a.results) / "checks" / f"{check}_{slug(system)}.csv", rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
