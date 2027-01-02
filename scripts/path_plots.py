"""Paths of the trained vehicle maps next to the true paths for the same noise.

    uv run python scripts/path_plots.py [--runs vehicle-odd_even-h] [--seed 0] [--c 1 0]

Writes paths_tracks, paths_same_inputs and paths_error_clouds to results/figures/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

from sigssfm import evaluate, plot_style
from sigssfm.config import ROOT
from sigssfm.flowmap import Correction, map_from_config
from sigssfm.inputs import ARMS, N_LEGENDRE, draw, first_coefficients, join, read
from sigssfm.keys import derive, fold
from sigssfm.nets import split
from sigssfm.noise import noise_bank
from sigssfm.sde.simulate import heun_path
from sigssfm.signature import strat
from sigssfm.train import build_problem, standardisation

LABEL = {"A0": "A0", "A0p": "A0+", "B": "B"}
MARKER = {"A0": "o", "A0p": "s", "B": "D"}
TRUE = plot_style.color("reference")
N_SCALE = 2**17  # bank paths that set the input scaling in training


class Map(NamedTuple):
    problem: object
    arm: object
    net: object
    psi: object
    stored: dict  # {steps: path error}


def load_map(run_dir: Path, scaling: dict) -> Map:
    """`scaling` caches the input scaling, which the runs do not store."""
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    problem, arm, seed = build_problem(cfg), ARMS[cfg["arm"]], int(cfg["seed"])
    key = (seed, arm.name, problem.d)
    if key not in scaling:
        n = min(N_SCALE, int(cfg["noise"]["n_paths"]))
        bank = noise_bank(seed, arm.family, arm.N, n, int(cfg["noise"]["small_steps"]), problem.d)
        scaling[key] = standardisation(arm, bank, problem.d)
    net = Correction.create(problem, *scaling[key], **cfg["net"], key=derive(seed, "init"))
    params, static = split(net)
    net = eqx.combine(eqx.tree_deserialise_leaves(run_dir / "ckpt" / "teacher.eqx", params), static)
    final = json.loads((run_dir / "final.json").read_text(encoding="utf-8"))
    return Map(problem, arm, net, map_from_config(problem, arm, cfg["map"])[1], {int(K): v["error"] for K, v in final["K"].items()})


def test_paths(problem, n: int, seed: int, fine: int, every: int):
    """Start states, raw inputs of the 8 finest map steps, and states every `every` small steps."""
    root, x0 = derive(seed, "test_noise"), problem.start(derive(seed, "test_start"), n)
    raw, states = [], []
    for j in range(-(-n // evaluate.BLOCK)):
        w = evaluate._fine_noise(fold(root, j), problem.d, fine)
        s = slice(j * evaluate.BLOCK, min((j + 1) * evaluate.BLOCK, n))
        k = s.stop - s.start
        dW = w[:k].reshape(k, fine, problem.d) * (problem.T / evaluate.K_MAX) ** 0.5
        raw.append(np.asarray(evaluate._raw_block(fold(root, j), "legendre", problem.d, fine))[:k])
        states.append(np.asarray(_solve(problem, x0[s], dW, problem.T / fine, every)))
    return np.asarray(x0), np.concatenate(raw), np.concatenate(states)


@eqx.filter_jit
def _solve(problem, x0, dW, dt, every: int):
    return heun_path(problem, x0, dW, dt, every=every)[1]


def map_states(m: Map, x0, raw, K: int) -> np.ndarray:
    """States after 0..K steps, (n, K + 1, m)."""
    d, raw = m.problem.d, jnp.asarray(raw)
    if m.arm.family == "legendre":
        raw = first_coefficients(raw, m.arm.N, d)
    while raw.shape[1] > K:
        raw = join(m.arm.family, raw[:, 0::2], raw[:, 1::2], d)
    x = jnp.asarray(x0)
    h, out = jnp.full((len(x),), m.problem.T / K, jnp.float64), [x]
    for j in range(K):
        zeta0, alpha, z = read(m.arm, raw[:, j], d)
        x = _step(m.psi, m.net, x, h, zeta0.astype(jnp.float64), alpha.astype(jnp.float64), z)
        out.append(x)
    return np.asarray(jnp.stack(out, axis=1))


@eqx.filter_jit
def _step(psi, net, *a):
    return psi(net, *a)


def redraw(key, w, N: int, n: int) -> jax.Array:
    """n noise paths (n, m, d) that share the first N Legendre coefficients of w (m, d). Units of sqrt(h)."""
    m, d = w.shape
    P = jnp.asarray(strat._legendre_means(N, m), jnp.float64)
    Q = P.T @ jnp.linalg.inv(P @ P.T)
    new = jax.random.normal(key, (n, m, d), jnp.float64) / m**0.5
    return new + jnp.einsum("lk,nkc->nlc", Q, P @ w - jnp.einsum("kl,nlc->nkc", P, new))


def rms(gap) -> float:
    return float(np.sqrt((np.asarray(gap) ** 2).sum(-1).mean()))


def square(ax, centre, half: float) -> None:
    ax.set(xlim=(centre[0] - half, centre[0] + half), ylim=(centre[1] - half, centre[1] + half), aspect="equal")


def note(ax, text: str, y: float = 0.95, va: str = "top") -> None:
    ax.text(0.04, y, text, transform=ax.transAxes, va=va, fontsize=7, zorder=5, bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 1.0})


def handles(arms, line: bool = False):
    out = [Line2D([], [], color=TRUE, lw=1.0 if line else 0, marker="+", ms=8, mew=1.4, label="true path" if line else "true end point")]
    return out + [Line2D([], [], color=plot_style.color(a), marker=MARKER[a], lw=0, ms=5.5, mec="white", mew=0.5, label=LABEL[a]) for a in arms]


def fig_tracks(maps: dict, data: dict, cs, K: int, n: int = 4, half: float = 0.2):
    """Rows: whole tracks at cs[0], their end points enlarged, end points at cs[1]."""
    fig, axes = plot_style.subplots(3, n, figsize=(plot_style.DOUBLE_COL, 5.1))
    first = data[cs[0]][2][:n, :, :2]
    lo, hi = np.minimum(first.min((0, 1)), first[:, -1].min(0) - half), np.maximum(first.max((0, 1)), first[:, -1].max(0) + half)
    for col in range(n):
        for row, c in ((0, cs[0]), (1, cs[0]), (2, cs[1])):
            ax, (x0, raw, X) = axes[row, col], data[c]
            true, last = X[col], X[col, -1, :2]
            ax.plot(true[:, 0], true[:, 1], color=TRUE, lw=0.7, alpha=0.75 if row == 0 else 0.3, zorder=1)
            for a in ("A0", "B"):
                Y = map_states(maps[c, a], x0[col : col + 1], raw[col : col + 1], K)[0, 1:, :2]
                T = true[:: (len(true) - 1) // K][1:, :2]
                for y, t in zip(Y if row == 0 else Y[-1:], T if row == 0 else T[-1:]):
                    ax.plot([y[0], t[0]], [y[1], t[1]], color=plot_style.color(a), lw=1.1, zorder=2)
                    ax.plot(*y, MARKER[a], color=plot_style.color(a), ms=3.5 if row == 0 else 6.5, mec="white", mew=0.5, zorder=3)
                if row:
                    off = np.linalg.norm(Y[-1] - T[-1])
                    note(ax, f"{LABEL[a]}: {off:.3f}", 0.96 if a == "A0" else 0.83)
            ax.plot(*last, "+", color=TRUE, ms=5 if row == 0 else 9, mew=1.4, zorder=4)
            if row == 0:
                square(ax, (lo + hi) / 2, 0.52 * (hi - lo).max())
                ax.add_patch(Rectangle(last - half, 2 * half, 2 * half, fill=False, ec="#777777", lw=0.7))
                ax.set_title(f"Test path {col + 1}", loc="left")
            else:
                square(ax, last, half)
            if row == 2:
                ax.set_xlabel("x")
    for row, text in enumerate((f"c = {cs[0]:g}, whole track", f"c = {cs[0]:g}, end point", f"c = {cs[1]:g}, end point")):
        axes[row, 0].set_ylabel(f"{text}\ny")
    fig.legend(handles=handles(("A0", "B"), line=True), loc="outside lower center", ncols=3)
    return fig


def same_inputs(maps: dict, data: dict, c, key, n: int, m: int = 1024, arms=("A0", "B")) -> dict:
    """End points after one step for n noise paths that share the A0 inputs of test path 1. `arms` must hold B."""
    problem = maps[c, arms[0]].problem
    d, T = problem.d, problem.T
    raw = jnp.asarray(data[c][1][:1])
    while raw.shape[1] > 1:
        raw = join("legendre", raw[:, 0::2], raw[:, 1::2], d)
    zeta = first_coefficients(raw, 3, d)[0, 0, : 3 * d].reshape(3, d).astype(jnp.float64)
    P = jnp.asarray(strat._legendre_means(3, m), jnp.float64)
    w = redraw(key, P.T @ jnp.linalg.inv(P @ P.T) @ zeta, 3, n)
    x0 = jnp.broadcast_to(jnp.asarray(data[c][0][0]), (n, problem.m))
    out = {"true": np.asarray(_solve(problem, x0, w * T**0.5, T / m, m))[:, -1, :2]}
    for a in arms:
        raw = draw(maps[c, a].arm.family, w, N_LEGENDRE)[:, None]
        out[a] = map_states(maps[c, a], x0, raw.astype(jnp.float32), 1)[:, -1, :2]
    coef = strat.legendre(w, 3)
    out["missed"] = np.asarray(strat.area_of_polygon(w) - strat.area_estimate(coef))[:, 0]
    out["spread_of_inputs"] = float(jnp.abs(coef - coef[:1]).max())
    # movement of the end point per unit of area
    gap = out["missed"] - out["missed"].mean()
    out["slope"] = {a: gap @ (out[a] - out[a].mean(0)) / (gap @ gap) for a in ("true", "B")}
    out["slope"]["known step"] = np.asarray(0.5 * T * problem.bracket(x0[0], 1, 2))[:2]
    return out


def fig_same_inputs(clouds: dict, cs):
    fig, axes = plot_style.subplots(2, 3, figsize=(plot_style.DOUBLE_COL, 4.1))
    half = 1.12 * np.abs(clouds[cs[0]]["true"] - clouds[cs[0]]["true"].mean(0)).max()
    top = np.quantile(np.abs(clouds[cs[0]]["missed"]), 0.99)
    for row, c in enumerate(cs):
        D = clouds[c]
        kw = {"c": D["missed"], "cmap": "coolwarm", "vmin": -top, "vmax": top, "s": 5, "lw": 0, "rasterized": True}
        for col, a in enumerate(("true", "A0", "B")):
            ax = axes[row, col]
            if a != "true":
                ax.scatter(*D["true"].T, s=4, lw=0, color="#C9C9C9", rasterized=True)
                note(ax, f"RMS distance {rms(D[a] - D['true']):.3f}", 0.04, "bottom")
            if a == "A0":
                ax.plot(*D[a].mean(0), MARKER[a], color=plot_style.color(a), ms=6.5, mec="white", mew=0.7)
            else:
                dots = ax.scatter(*D[a].T, **kw)
            square(ax, D["true"].mean(0), half)
            if row == 0:
                ax.set_title({"true": "True end points", "A0": "A0: one answer for all", "B": "B: also sees the area"}[a], loc="left")
            else:
                ax.set_xlabel("x")
        axes[row, 0].set_ylabel(f"c = {c:g}\ny")
    fig.colorbar(dots, ax=axes, shrink=0.6, aspect=30, label=r"Area that the A0 inputs miss, $\alpha-\hat\alpha$")
    return fig


def fig_error_clouds(maps: dict, data: dict, cs, K: int, n: int):
    fig, axes = plot_style.subplots(2, 3, figsize=(plot_style.DOUBLE_COL, 4.8))
    for row, c in enumerate(cs):
        x0, raw, X = data[c]
        gaps = {a: map_states(maps[c, a], x0[:n], raw[:n], K)[:, -1, :2] - X[:n, -1, :2] for a in LABEL}
        half = 1.05 * np.quantile(np.abs(np.stack(list(gaps.values()))), 0.9995)
        for col, (a, gap) in enumerate(gaps.items()):
            ax = axes[row, col]
            ax.plot(*gap.T, ".", color=plot_style.color(a), ms=2, alpha=0.35, mew=0, rasterized=True)
            ax.add_patch(Circle((0, 0), rms(gap), fill=False, ec=TRUE, lw=1.1, zorder=3))
            note(ax, f"RMS {rms(gap):.4f}")
            square(ax, (0, 0), half)
            if row == 0:
                ax.set_title(LABEL[a], loc="left")
            else:
                ax.set_xlabel("Error in x")
        axes[row, 0].set_ylabel(f"c = {c:g}\nError in y")
    fig.legend(handles=[Line2D([], [], color=TRUE, marker="o", mfc="none", lw=0, ms=8, label="circle: root mean square (RMS) error. The two rows have different scales.")], loc="outside lower center")
    return fig


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--runs", default="vehicle-odd_even-h", help="folder name without the arm")
    ap.add_argument("--seed", type=int, default=0, help="seed of the networks")
    ap.add_argument("--c", nargs=2, default=["1", "0"], help="bracket size, and the control below it")
    ap.add_argument("--check", type=int, default=20_000, help="test paths used to check the reloaded maps")
    ap.add_argument("--dots", type=int, default=5_000, help="test paths in the error clouds")
    ap.add_argument("--same", type=int, default=2_000, help="noise paths with the same A0 inputs")
    a = ap.parse_args(argv)
    root, cs, scaling = Path(a.results), [float(c) for c in a.c], {}
    folder = {(c, arm): root / f"{a.runs}__{arm}" / f"c{text}" / f"seed{a.seed}" for text, c in zip(a.c, cs) for arm in LABEL}
    missing = [d.relative_to(root).as_posix() for d in folder.values() if not (d / "final.json").exists()]
    if missing:
        raise SystemExit("no finished run in " + ", ".join(missing))
    maps, data = {}, {}
    for text, c in zip(a.c, cs):
        for arm in LABEL:
            maps[c, arm] = load_map(folder[c, arm], scaling)
        T = yaml.safe_load((folder[c, "B"] / "config.yaml").read_text(encoding="utf-8"))["test"]
        data[c] = test_paths(maps[c, "A0"].problem, max(a.check, a.dots), int(T["seed"]), int(T["fine_steps"]), int(T["fine_steps"]) // 128)
        x0, raw, X = data[c]
        for arm in LABEL:
            for K, stored in maps[c, arm].stored.items():
                e = rms(map_states(maps[c, arm], x0, raw, K)[:, -1, :2] - X[:, -1, :2])
                print(f"check c={text} {LABEL[arm]:3s} K={K}: {e:.5f} on {len(x0)} paths, stored {stored:.5f} ({100 * (e / stored - 1):+.1f}%)")
                if abs(e / stored - 1) > 0.05:
                    raise SystemExit("a reloaded map does not reproduce its stored error; no figure was made")
    clouds = {c: same_inputs(maps, data, c, derive(a.seed, "floors", 2), a.same) for c in cs}
    for c in cs:
        D = clouds[c]
        print(f"same inputs c={c:g}: A0 inputs differ by at most {D['spread_of_inputs']:.1e}; RMS distance "
              f"A0 {rms(D['A0'] - D['true']):.4f}, B {rms(D['B'] - D['true']):.4f}; spread of the cloud {rms(D['true'] - D['true'].mean(0)):.4f}; "
              f"variance of the missed area {D['missed'].var():.3f}")  # fmt: skip
        print("  end point (x, y) per unit of area: " + ", ".join(f"{k} ({v[0]:+.3f}, {v[1]:+.3f})" for k, v in D["slope"].items()))
        for arm in ("A0", "B"):
            e = np.linalg.norm(map_states(maps[c, arm], data[c][0], data[c][1], 2)[:, -1, :2] - data[c][2][:, -1, :2], axis=1)
            share = ", ".join(f"{100 * (e < v).mean():.0f}%" for v in e[:4])
            print(f"  2 steps, {arm}: first 4 test paths {np.round(e[:4], 4)}, larger than {share} of all; median {np.median(e):.4f}, RMS {rms(e[:, None]):.4f}")
    plot_style.use()
    figs = {"paths_tracks": fig_tracks(maps, data, cs, K=2), "paths_same_inputs": fig_same_inputs(clouds, cs),
            "paths_error_clouds": fig_error_clouds(maps, data, cs, K=4, n=a.dots)}  # fmt: skip
    for name, fig in figs.items():
        for p in plot_style.savefig(fig, f"{name}_{a.runs}", root / "figures"):
            print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
