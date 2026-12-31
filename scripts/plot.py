"""Path error against the number of steps, one panel per system: trained maps, single seeds, and floors.

    uv run python scripts/plot.py                         all finished runs
    uv run python scripts/plot.py --only magnet --arms A0 B C E
    uv run python scripts/plot.py --only vehicle --map main --arms A0 A0p B
    uv run python scripts/plot.py --only magnet --map log_h plain

Each protocol has panels of its own: main, log_h (stage 3: networks that see sqrt h and log h) and plain (stages 1 and 2: the plain
map as well). --map keeps some of them.
Writes results/figures/path_error.pdf and .png (--name for another file name).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from summary import KS, LOG_H, PLAIN, collect, ending, ordered

from sigssfm import plot_style
from sigssfm.config import ROOT

SYSTEMS = ["pilot", "vehicle", "magnet"]  # order of the panels
PROTOCOLS = {"main": "", "log_h": LOG_H, "plain": PLAIN}  # --map, and the ending of the system name
MARKERS = {"A0": "o", "A0p": "s", "B": "D", "B-euler": "d", "C": "^", "D": "v", "E": "P", "F2": "X", "F3": "*"}


def colour(arm: str) -> str:
    """A variant such as B-euler has the colour of its arm and a marker of its own."""
    return plot_style.color(arm.partition("-")[0])


def title(problem: str) -> str:
    """'vehicle(T=1, c=1, sigma_v=0.5, ...)' -> 'Vehicle, c = 1'."""
    if e := ending(problem):
        return title(problem.removesuffix(e)) + e
    name, _, rest = problem.partition("(")
    par = dict(re.findall(r"(\w+)=([^,)]+)", rest))
    if name == "vehicle":
        return f"Vehicle, c = {par['c']}" + (", weak noise" if float(par["sigma_v"]) < 0.2 else "")
    return {"magnet": "Magnet", "pilot": "Pilot problem"}.get(name, problem)


def rank(problem: str):
    name = problem.partition("(")[0]
    return SYSTEMS.index(name) if name in SYSTEMS else len(SYSTEMS), "weak" in title(problem), problem


def panel(ax, rows: list[dict], arms: list[str]) -> None:
    for arm in arms:
        c, m = colour(arm), MARKERS.get(arm, "o")
        get = lambda K, key, arm=arm: [r[key] for r in rows if (r["arm"], r["K"]) == (arm, K)]  # noqa: E731
        Ks = [K for K in KS if get(K, "error_pct")]
        for K in Ks:
            ax.plot([K] * len(get(K, "error_pct")), get(K, "error_pct"), m, color=c, ms=2.5, alpha=0.35, mew=0)
        ax.plot(Ks, [np.exp(np.mean(np.log(get(K, "error_pct")))) for K in Ks], "-", color=c, marker=m, ms=4.5, mec="white", mew=0.5)
        floor = [(K, get(K, "floor_pct")[0]) for K in Ks if get(K, "floor_pct")[0]]
        if floor:
            ax.plot(*zip(*floor), "--", color=c, lw=0.9)
    ax.set(xscale="log", yscale="log", xticks=KS)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.minorticks_off()
    ax.yaxis.set_major_locator(LogLocator(10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.margins(0.05)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--only", default=None, help="only systems whose name contains this")
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--map", nargs="+", choices=PROTOCOLS, default=None, help="only the panels of these protocols")
    ap.add_argument("--name", default="path_error")
    a = ap.parse_args(argv)
    rows = [r for r in collect(Path(a.results)) if r["status"] == "done" and r["arm"] != "S" and (a.arms is None or r["arm"] in a.arms)]
    rows = [r for r in rows if a.only is None or a.only in r["problem"]]
    rows = [r for r in rows if a.map is None or ending(r["problem"]) in [PROTOCOLS[m] for m in a.map]]
    problems = sorted({r["problem"] for r in rows}, key=rank)
    if not problems:
        print("no finished runs yet")
        return 0
    plot_style.use()
    cols = min(3, len(problems))
    lines = -(-len(problems) // cols)
    fig, axes = plot_style.subplots(lines, cols, figsize=(max(3.4, 2.35 * cols), 2.35 * lines + 0.5), squeeze=False)
    for ax, problem in zip(axes.flat, problems):
        sub = [r for r in rows if r["problem"] == problem]
        panel(ax, sub, ordered(r["arm"] for r in sub))
        ax.set_title(title(problem), loc="left")
    for ax in axes.flat[len(problems) :]:
        ax.set_visible(False)
    for i, ax in enumerate(axes.flat[: len(problems)]):
        if i % cols == 0:
            ax.set_ylabel("Path error, % of spread")
        if i + cols >= len(problems):
            ax.set_xlabel("Map steps K")
    arms = ordered(r["arm"] for r in rows)
    key = [Line2D([], [], color=colour(x), marker=MARKERS.get(x, "o"), ms=4.5, label=x.replace("A0p", "A0+")) for x in arms]
    key.append(Line2D([], [], color="#555555", ls="--", lw=0.9, label="floor of the inputs"))
    fig.legend(handles=key, loc="outside lower center", ncols=min(len(key), 5 if cols > 1 else 3))
    for p in plot_style.savefig(fig, a.name, Path(a.results) / "figures"):
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
