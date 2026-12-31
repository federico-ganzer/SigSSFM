"""Figures of the preprint as PGF files. LaTeX sets their text in the fonts of the document.

    uv run python scripts/preprint_figures.py                          draw all
    uv run python scripts/preprint_figures.py --only solver tracks     draw some
    uv run python scripts/preprint_figures.py --width 5.5              for a text width of 5.5 inches (default 6.5)
    uv run python scripts/preprint_figures.py --measure                measure the stored data again, then draw
    uv run python scripts/preprint_figures.py --measure map_form       measure some of them

Writes figures/preprint/<name>.pgf, one file per figure and no pictures next to it:

    same_inputs     end points of noise paths that share three Legendre coefficients: true, and by maps without and with the area
    bracket_sweep   path error against the number of map steps on the vehicle, for three sizes of the bracket
    input_sets      the same for all input sets, on vehicle and magnet
    solver          maps and a solver, against the number of steps
    error_parts     squared path error at four steps: floor, learning error common to all seeds, learning error of the single seed
    map_form        path error down to short steps for three forms of the map, with the same inputs
    tracks          example tracks of the vehicle

Drawing needs pdflatex, results/summary.csv and the files in figures/preprint/data/. Git tracks both, so no networks are needed.
--measure writes those data files from the trained networks in the run folders of results/. It trains nothing. All four take about
10 min in one process, or 7 min with error_parts in one and the other three in another. For error_parts and map_form, the error of
every reloaded map must come close to the one its run stored. Otherwise the script stops and does not write the file.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_pgf import RendererPgf
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from plot import MARKERS
from summary import steps_needed

from sigssfm import plot_style
from sigssfm.config import ROOT

OUT = ROOT / "figures" / "preprint"
DATA = OUT / "data"
VEHICLE, MAGNET = "vehicle(T=1, c={}, sigma_v=0.5, sigma_w=1.0472)", "magnet(T=4, delta=1, lam=0.1)"
SYSTEMS = ((VEHICLE.format(1), "Vehicle, $c=1$"), (MAGNET, "Magnet"))
KS, SEEDS = (1, 2, 4, 8), range(5)
# Input sets as the reader sees them. Coefficients are Legendre coefficients per noise channel.
NAMES = {"A0": "3 coefficients", "A0p": "4 coefficients", "B": "3 coefficients + area", "C": "16 coefficients", "D": "16 increments",
         "E": "3 coefficients + area + level 3", "F2": "raw words, level 2", "F3": "raw words, level 3", "S": "solver"}  # fmt: skip
INK, SOFT, CLOUD = "#333333", "#777777", "#C9C9C9"
# The colours of the project, except for the two sets of raw words: colour-blind readers cannot tell their brown and grey from the rest of the panel.
COLOUR = {**plot_style.COLORS, "F2": "#A3195B", "F3": "#5B4BC4"}
SIZE = {"D": 3.7, "s": 3.6, "^": 4.7, "v": 4.7, "P": 5.2, "X": 4.8, "*": 6.2}  # points; shapes of one nominal size do not look equal
# The preamble must load the same fonts as the document, or labels are measured with the wrong width.
STYLE = {"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
         "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage{lmodern}\usepackage{amsmath}",
         "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
         "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "lines.linewidth": 1.1, "grid.linewidth": 0.4, "savefig.bbox": "standard"}  # fmt: skip


# ---- numbers ------------------------------------------------------------------------------------------------


class Table:
    """Path errors and floors in % of the spread, from the table that summary.py writes."""

    def __init__(self, path: Path):
        self.path, self.err, self.floors = path, defaultdict(list), {}
        with open(path, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r["status"] == "done":
                    key = r["problem"], r["arm"], int(r["K"])
                    self.err[key].append(float(r["error_pct"]))
                    if r["floor_pct"]:
                        self.floors[key] = float(r["floor_pct"])

    def errors(self, problem: str, arm: str, K: int) -> np.ndarray:
        """One path error per seed."""
        if (problem, arm, K) not in self.err:
            raise SystemExit(f"{self.path} has no finished run of {arm} at {K} steps on {problem}")
        return np.array(self.err[problem, arm, K])

    def steps(self, problem: str, arm: str) -> list[int]:
        return sorted(K for p, a, K in self.err if (p, a) == (problem, arm))

    def floor(self, problem: str, arm: str, K: int) -> float:
        self.errors(problem, arm, K)  # names a missing run
        return self.floors[problem, arm, K]


def own_part(ends: np.ndarray) -> float:
    """ends (seeds, paths, components): end points of the maps of several seeds for the same noise paths. The squared error that is
    a seed's own: the unbiased variance over the seeds, summed over the components, averaged over the paths."""
    return float(np.var(ends, axis=0, ddof=1).sum(-1).mean())


def parts(error2: float, floor2: float, own2: float) -> tuple[float, float, float]:
    """(floor, common, own), which add up to error2. error^2 = floor^2 + learning^2 and learning^2 = common^2 + own^2. The common part
    is the squared distance of the average map, over infinitely many seeds, from the best output that the inputs allow."""
    learning2 = max(error2 - floor2, 0.0)
    own = min(own2, learning2)
    return error2 - learning2, learning2 - own, own


def read_data(name: str) -> dict[str, np.ndarray]:
    """Columns of a data file, as numbers where they are numbers."""
    with open(DATA / f"{name}.csv", encoding="utf-8", newline="") as f:
        head, *rows = csv.reader(f)
    out = {}
    for k, col in zip(head, zip(*rows)):
        try:
            out[k] = np.array(col, float)
        except ValueError:
            out[k] = np.array(col)
    return out


# ---- measuring, on the saved networks ---------------------------------------------------------------------


def _runs(results: Path, problem: str, arm: str, version: str = "-odd_even-h") -> list[Path]:
    name, sub = ("vehicle", "c1") if problem.startswith("vehicle") else ("magnet", "default")
    return [results / f"{name}{version}__{arm}" / sub / f"seed{s}" for s in SEEDS]


def _load(folders: list[Path], scaling: dict) -> tuple[list, dict, list[dict]]:
    """The trained maps of some runs, the test section of their config, and their stored errors in % of the spread."""
    import path_plots as pp
    import yaml

    if missing := [str(d) for d in folders if not (d / "final.json").exists()]:
        raise SystemExit("no finished run in " + ", ".join(missing))
    final = [json.loads((d / "final.json").read_text(encoding="utf-8")) for d in folders]
    test = yaml.safe_load((folders[0] / "config.yaml").read_text(encoding="utf-8"))["test"]
    return [pp.load_map(d, scaling) for d in folders], {**test, "spread": final[0]["spread"]}, [{int(K): v["error_pct"] for K, v in f["K"].items()} for f in final]


def _test_paths(problem, test: dict, blocks: int):
    """Start and true end states of the first blocks x 1,000 test paths, and the keys of their noise."""
    from sigssfm import evaluate
    from sigssfm.keys import derive, fold

    root, B = derive(test["seed"], "test_noise"), evaluate.BLOCK
    x0 = problem.start(derive(test["seed"], "test_start"), test["n_paths"])[: blocks * B]
    keys = [fold(root, j) for j in range(blocks)]
    return x0, np.concatenate([np.asarray(evaluate._end_block(problem, k, x0[j * B : (j + 1) * B], test["fine_steps"])) for j, k in enumerate(keys)]), keys


def _agree(error: float, stored: float, tolerance: float, what: str) -> None:
    if abs(error / stored - 1) > tolerance:
        raise SystemExit(f"{what}: a reloaded map gives {error:.3f}% and its run stored {stored:.3f}%. Nothing was written.")


def measure_error_parts(results: Path) -> tuple[list[str], list]:
    """Own part of the squared learning error, in squared % of the spread, on the first 10,000 test paths."""
    import jax.numpy as jnp

    from sigssfm import evaluate

    rows = []
    for problem, _ in SYSTEMS:
        paths = None
        for arm in ("A0", "A0p", "B", "C", "D", "E", "F2", "F3"):
            maps, test, stored = _load(_runs(results, problem, arm), {})
            p, a, e = maps[0].problem, maps[0].arm, list(maps[0].problem.err)
            paths = paths or _test_paths(p, test, 10)
            x0, xT, keys = paths
            raw = jnp.concatenate([evaluate._raw_block(k, a.family, p.d, test["fine_steps"]) for k in keys])
            roll = evaluate.make_rollout(p, a, maps[0].psi)
            ends = [roll(m.net, x0, raw) for m in maps]
            for K in KS:
                X = 100 * np.stack([np.asarray(x[K])[:, e] for x in ends]) / test["spread"]
                for s, gap in enumerate(X - 100 * xT[:, e] / test["spread"]):
                    _agree(float((gap**2).sum(-1).mean() ** 0.5), stored[s][K], 0.05, f"{problem}, {arm}, seed {s}, {K} steps")
                rows.append([problem, arm, K, own_part(X)])
            print(f"error_parts: {problem}, {arm}: own part at 4 steps {rows[-2][3] ** 0.5:.3f}% of the spread", flush=True)
    return ["problem", "arm", "K", "own_pct2"], rows


def measure_map_form(results: Path) -> tuple[list[str], list]:
    """Path error of the maps with three coefficients and the area at 1 to 256 steps, on the first 1,000 test paths, for the three forms
    of the map and for the known step alone (network set to zero)."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import path_plots as pp

    from sigssfm import evaluate
    from sigssfm.inputs import draw

    rows, finest = [], 256
    for problem, _ in SYSTEMS:
        raw, scaling = None, {}
        for form, version in (("plain", "-default"), ("split_log", "-odd_even"), ("split_h", "-odd_even-h")):
            maps, test, stored = _load(_runs(results, problem, "B", version), scaling)
            p, e = maps[0].problem, list(maps[0].problem.err)
            if raw is None:
                x0, xT, keys = _test_paths(p, test, 1)
                m = test["fine_steps"] // finest
                w = evaluate._fine_noise(keys[0], p.d, test["fine_steps"]).reshape(-1, m, p.d) * (finest / evaluate.K_MAX) ** 0.5
                raw = np.asarray(draw("legendre", w, 3).reshape(len(x0), finest, -1).astype(jnp.float32))
            entries = [(form, s, q) for s, q in zip(SEEDS, maps)]
            if form == "split_h":
                zero = jax.tree.map(lambda v: jnp.zeros_like(v) if eqx.is_array(v) else v, maps[0].net)
                entries.append(("known_step", 0, maps[0]._replace(net=zero)))
            for f, s, q in entries:
                for K in (2**k for k in range(9)):
                    gap = pp.map_states(q, x0, raw, K)[:, -1][:, e] - xT[:, e]
                    rows.append([problem, f, s, K, 100 * pp.rms(gap) / test["spread"]])
                    if f == form and K in stored[s]:
                        _agree(rows[-1][4], stored[s][K], 0.2, f"{problem}, {form}, seed {s}, {K} steps")
            print(f"map_form: {problem}, {form}: 64 steps {np.mean([r[4] for r in rows if r[:2] == [problem, form] and r[3] == 64]):.3f}%", flush=True)
    return ["problem", "form", "seed", "K", "error_pct"], rows


def _vehicle_pair(results: Path):
    """The maps of seed 0 with three coefficients, without and with the area, on the vehicle at c = 1, and the first four test paths."""
    import path_plots as pp

    scaling, maps = {}, {}
    for arm in ("A0", "B"):
        (maps[1.0, arm],), test, _ = _load(_runs(results, VEHICLE.format(1), arm)[:1], scaling)
    return maps, {1.0: pp.test_paths(maps[1.0, "A0"].problem, 4, test["seed"], test["fine_steps"], test["fine_steps"] // 128)}


def measure_same_inputs(results: Path) -> tuple[list[str], list]:
    """1,000 noise paths with the three Legendre coefficients per channel of the first test path, one step over [0, T]: the area that these
    coefficients miss, the true end point, and the end points of the two maps."""
    import path_plots as pp

    from sigssfm.keys import derive

    D = pp.same_inputs(*_vehicle_pair(results), 1.0, derive(0, "floors", 2), 1000)
    if D["spread_of_inputs"] > 1e-9:
        raise SystemExit("same_inputs: the noise paths do not share their coefficients")
    return ["missed_area", "x", "y", "A0_x", "A0_y", "B_x", "B_y"], np.column_stack([D["missed"], D["true"], D["A0"], D["B"]]).tolist()


def measure_tracks(results: Path) -> tuple[list[str], list]:
    """Positions along the first four test paths: true at 129 times, and those of the two maps after each of two steps."""
    import path_plots as pp

    maps, data = _vehicle_pair(results)
    x0, raw, X = data[1.0]
    rows = [[i, "true", j / 128, *X[i, j, :2]] for i in range(4) for j in range(129)]
    for arm in ("A0", "B"):
        Y = pp.map_states(maps[1.0, arm], x0, raw, 2)
        rows += [[i, arm, j / 2, *Y[i, j, :2]] for i in range(4) for j in (1, 2)]
    return ["path", "curve", "t", "x", "y"], rows


MEASURE = {"same_inputs": measure_same_inputs, "tracks": measure_tracks, "map_form": measure_map_form, "error_parts": measure_error_parts}


# ---- drawing ------------------------------------------------------------------------------------------------


def _steps_axis(ax, Ks) -> None:
    """Number of steps on a logarithmic axis, path error on another, plain numbers on both."""
    ax.set(xscale="log", yscale="log", xticks=Ks)
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    ax.xaxis.set_major_formatter(plain)
    ax.xaxis.minorticks_off()
    ax.yaxis.set_major_locator(LogLocator(10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(plain)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.margins(0.06)


def _look(colour: str, marker: str = "") -> dict:
    return {"color": colour, "marker": marker, "ms": SIZE.get(marker, 4), "mec": "white", "mew": 0.4}


def _curve(ax, Ks, errors, colour: str, marker: str, **kw) -> None:
    ax.plot(Ks, errors, **{**_look(colour, marker), **kw})


def _arm(ax, table: Table, problem: str, arm: str, **kw) -> None:
    """Trained error, mean over the seeds, and the floor of the inputs."""
    ax.plot(KS, [table.floor(problem, arm, K) for K in KS], "--", color=COLOUR[arm], lw=0.8, zorder=1)
    _curve(ax, KS, [table.errors(problem, arm, K).mean() for K in KS], COLOUR[arm], **{"marker": MARKERS[arm], "zorder": 2, **kw})


def _key(arms, *more: Line2D) -> list[Line2D]:
    return [Line2D([], [], **_look(COLOUR[a], MARKERS[a]), label=NAMES[a]) for a in arms] + list(more)


def _legend(fig, handles, columns: int, **kw) -> None:
    """Legend below the panels. On a narrow page it gets smaller gaps and then fewer columns, until LaTeX's text fits the width."""
    for n in range(columns, 0, -1):
        for gap in (2.0, 1.0):
            legend = fig.legend(handles=handles, loc="outside lower center", ncols=n, columnspacing=gap, **kw)
            if legend.get_window_extent(RendererPgf(fig, None)).width <= fig.bbox.width:
                return
            legend.remove()


FLOOR = Line2D([], [], color=SOFT, ls="--", lw=0.8, label="floor of the inputs")
Y_LABEL = r"Path error (\% of spread)"


def _square(ax, centre, half: float) -> None:
    ax.set(xlim=(centre[0] - half, centre[0] + half), ylim=(centre[1] - half, centre[1] + half), aspect="equal")


def fig_same_inputs(width: float, table: Table):
    D = read_data("same_inputs")
    true = np.stack([D["x"], D["y"]], 1)
    edges = np.linspace(-1.25, 1.25, 11)
    colours, norm = mpl.colormaps["coolwarm"].resampled(10), mpl.colors.BoundaryNorm(edges, 10)
    group = np.clip(np.digitize(D["missed_area"], edges) - 1, 0, 9)
    fig, axes = plot_style.subplots(1, 3, figsize=(width, 0.345 * width), sharey=True)
    half = 1.06 * np.abs(true - true.mean(0)).max()
    for ax, arm, title in zip(axes, ("", "A0", "B"), ("True end points", "Map with 3 coefficients", "Map with 3 coefficients + area")):
        X = true if not arm else np.stack([D[f"{arm}_x"], D[f"{arm}_y"]], 1)
        if arm:
            ax.plot(*true.T, "o", ms=1.7, mew=0, color=CLOUD)
            distance = ((X - true) ** 2).sum(1).mean() ** 0.5
            ax.text(0.05, 0.05, f"RMS distance {distance:.3f}", transform=ax.transAxes, fontsize=7, color=INK)
        if arm == "A0":  # the same answer for all paths
            ax.plot(*X.mean(0), MARKERS[arm], color=COLOUR[arm], ms=6.5, mec="white", mew=0.7)
        else:
            for g in range(10):
                ax.plot(*X[group == g].T, "o", ms=1.9, mew=0, color=colours(g))
        _square(ax, true.mean(0), half)
        ax.set_title(title, loc="left")
        ax.set_xlabel("$x$")
    axes[0].set_ylabel("$y$")
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm, colours), ax=axes, shrink=0.9, aspect=22, pad=0.015, ticks=[-1, -0.5, 0, 0.5, 1])
    bar.set_label(r"area minus best estimate, $\alpha-\hat\alpha$")
    bar.solids.set(edgecolor="face", linewidth=0.2)
    bar.outline.set_visible(False)
    return fig


def fig_bracket_sweep(width: float, table: Table):
    arms = ("A0", "A0p", "B")
    fig, axes = plot_style.subplots(1, 3, figsize=(width, 0.38 * width), sharey=True)
    for ax, c, title in zip(axes, (0, 0.5, 1), (r"$c=0$, noise fields commute", r"$c=\frac{1}{2}$", "$c=1$")):
        for arm in arms:
            _arm(ax, table, VEHICLE.format(c), arm)
        _steps_axis(ax, KS)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Map steps $K$")
    axes[0].set_ylabel(Y_LABEL)
    _legend(fig, _key(arms, FLOOR), 4)
    return fig


def fig_input_sets(width: float, table: Table):
    columns = (("Finer linear inputs", ("A0", "C", "D", "B")), ("Deeper signature words", ("A0", "B", "E")), ("Raw signature words", ("A0", "F2", "E", "F3")))
    fig, axes = plot_style.subplots(2, 3, figsize=(width, 0.7 * width), sharex=True, sharey="row")
    for row, (problem, system) in enumerate(SYSTEMS):
        for ax, (title, arms) in zip(axes[row], columns):
            for arm in arms:  # the two sets of level 3 coincide: one lies as a wide band under the other
                _arm(ax, table, problem, arm, **({"lw": 3.2, "marker": "", "zorder": 1.5} if arm == "E" and "F3" in arms else {}))
            _steps_axis(ax, KS)
            if row == 0:
                ax.set_title(title, loc="left")
            else:
                ax.set_xlabel("Map steps $K$")
        axes[row, 0].set_ylabel(f"{system}\n{Y_LABEL}")
    _legend(fig, _key(("A0", "B", "C", "D", "E", "F2", "F3"), FLOOR), 4)
    return fig


def fig_solver(width: float, table: Table):
    arms = ("A0", "B", "E")
    fig, axes = plot_style.subplots(1, 2, figsize=(width, 0.42 * width), sharey=True)
    for ax, (problem, system) in zip(axes, SYSTEMS):
        Ks = table.steps(problem, "S")
        solver = {K: float(table.errors(problem, "S", K).mean()) for K in Ks}
        _curve(ax, Ks, list(solver.values()), INK, "o")
        for arm in arms:
            _curve(ax, KS, [table.errors(problem, arm, K).mean() for K in KS], COLOUR[arm], MARKERS[arm], zorder=3)
        level = float(table.errors(problem, "B", 4).mean())
        same = steps_needed(solver, level)
        ax.annotate("", (same, level), (4, level), arrowprops={"arrowstyle": "->", "color": SOFT, "lw": 0.7, "shrinkA": 4, "shrinkB": 1})
        ax.annotate(f"{same:.0f} solver steps", (same, level), (4, 3), textcoords="offset points", fontsize=7, color=INK)
        _steps_axis(ax, Ks)
        ax.set_title(system, loc="left")
        ax.set_xlabel("Steps over $[0,T]$")
    axes[0].set_ylabel(Y_LABEL)
    key = _key(arms, Line2D([], [], **_look(INK, "o"), label="solver, no network"))
    _legend(fig, key, 4)
    return fig


def fig_error_parts(width: float, table: Table, K: int = 4):
    D = read_data("error_parts")
    own = {(p, a, int(k)): v for p, a, k, v in zip(D["problem"], D["arm"], D["K"], D["own_pct2"])}
    arms = ("A0", "A0p", "C", "D", "B", "E", "F2", "F3")  # linear in the noise path, then with signature words
    look = ((CLOUD, "floor of the inputs"), ("#0072B2", "learning error, common to all seeds"), ("#7FB2E5", "learning error, differs between seeds"))
    fig, axes = plot_style.subplots(1, 2, figsize=(width, 0.4 * width), sharey=True)
    for ax, (problem, system) in zip(axes, SYSTEMS):
        for i, arm in enumerate(arms):
            error2, left = float((table.errors(problem, arm, K) ** 2).mean()), 0.0
            for v, (colour, _) in zip(parts(error2, table.floor(problem, arm, K) ** 2, own[problem, arm, K]), look):
                ax.barh(i, 100 * v / error2, left=left, height=0.64, color=colour, edgecolor="white", linewidth=0.6)
                left += 100 * v / error2
            ax.text(102, i, f"{error2**0.5:.{1 if error2 >= 99 else 2}f}", va="center", fontsize=7, color=INK)
        ax.text(102, -0.95, "error", va="center", fontsize=7, color=SOFT)
        ax.set_title(system, loc="left")
        ax.set(xlim=(0, 100), xlabel=r"Share of the squared path error (\%)")
        ax.set_yticks(range(len(arms)), [NAMES[a] for a in arms])
        ax.tick_params(axis="y", length=0)
        ax.grid(False, axis="y")
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
    axes[0].set_ylim(len(arms) - 0.5, -0.5)
    _legend(fig, [Patch(color=c, label=t) for c, t in look], 3, handlelength=1.2)
    return fig


def fig_map_form(width: float, table: Table):
    D = read_data("map_form")
    look = {"known_step": (INK, "", ":", r"known step $\Phi$ alone"),
            "plain": ("#B0B0B0", "o", "-", r"$\Phi+h^{3/2}N$, sees $\sqrt h$ and $\log h$"),
            "split_log": ("#6E6E6E", "s", "-", r"odd/even split, sees $\sqrt h$ and $\log h$"),
            "split_h": (COLOUR["B"], MARKERS["B"], "-", "odd/even split, sees $h$")}  # fmt: skip
    fig, axes = plot_style.subplots(1, 2, figsize=(width, 0.44 * width), sharey=True)
    for ax, (problem, system) in zip(axes, SYSTEMS):
        for form, (colour, marker, line, _) in look.items():
            here = (D["problem"] == problem) & (D["form"] == form)
            Ks = np.unique(D["K"][here])
            _curve(ax, Ks, [D["error_pct"][here & (D["K"] == K)].mean() for K in Ks], colour, marker, ls=line)
        _steps_axis(ax, Ks)
        ax.set_title(system, loc="left")
        ax.set_xlabel("Map steps $K$")
    axes[0].set_ylabel(Y_LABEL)
    _legend(fig, [Line2D([], [], **_look(c, m), ls=s, label=t) for c, m, s, t in look.values()], 2)
    return fig


def fig_tracks(width: float, table: Table, half: float = 0.2):
    D = read_data("tracks")
    fig, axes = plot_style.subplots(2, 4, figsize=(width, 0.59 * width))
    xy = lambda i, curve: np.stack([D[k][(D["path"] == i) & (D["curve"] == curve)] for k in "xy"], 1)  # noqa: E731
    true = [xy(i, "true") for i in range(4)]
    lo, hi = np.min([t.min(0) for t in true], 0) - half, np.max([t.max(0) for t in true], 0) + half
    for i, T in enumerate(true):
        for row, ax in enumerate(axes[:, i]):
            ax.plot(*T.T, color=INK, lw=0.6, alpha=0.8 if row == 0 else 0.35, zorder=1)
            for arm in ("A0", "B"):
                Y, at = xy(i, arm), T[[64, 128]]
                for y, t in zip(Y[row:], at[row:]):
                    ax.plot(*zip(y, t), color=COLOUR[arm], lw=0.9, zorder=2)
                    ax.plot(*y, MARKERS[arm], color=COLOUR[arm], ms=(3.5, 6)[row], mec="white", mew=0.5, zorder=3)
            ax.plot(*T[-1], "+", color=INK, ms=(5, 8)[row], mew=1.1, zorder=4)
        _square(axes[0, i], (lo + hi) / 2, 0.5 * (hi - lo).max())
        _square(axes[1, i], T[-1], half)
        axes[0, i].add_patch(Rectangle(T[-1] - half, 2 * half, 2 * half, fill=False, ec=SOFT, lw=0.5))
        axes[0, i].set_title(f"Path {i + 1}", loc="left")
        axes[1, i].set_xlabel("$x$")
    axes[0, 0].set_ylabel("Whole track\n$y$")
    axes[1, 0].set_ylabel("End point, enlarged\n$y$")
    key = [Line2D([], [], color=INK, lw=0.8, marker="+", ms=6, mew=1.1, label="true path"), *(Line2D([], [], color=COLOUR[a], marker=MARKERS[a], lw=0, ms=5, mec="white", mew=0.5, label=f"map with {NAMES[a]}") for a in ("A0", "B"))]
    _legend(fig, key, 3)
    return fig


FIGURES = {"same_inputs": fig_same_inputs, "bracket_sweep": fig_bracket_sweep, "input_sets": fig_input_sets, "solver": fig_solver,
           "error_parts": fig_error_parts, "map_form": fig_map_form, "tracks": fig_tracks}  # fmt: skip


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=FIGURES, default=list(FIGURES), help="figures to draw")
    ap.add_argument("--width", type=float, default=6.5, help="text width of the document in inches")
    ap.add_argument("--measure", nargs="*", choices=MEASURE, default=None, help="measure these data files first; all four without a name")
    ap.add_argument("--results", default=str(ROOT / "results"), help="run folders, for --measure")
    ap.add_argument("--tables", default=str(ROOT / "results" / "summary.csv"))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    if a.measure is not None:
        DATA.mkdir(parents=True, exist_ok=True)
        for name in a.measure or MEASURE:
            head, rows = MEASURE[name](Path(a.results))
            with open(DATA / f"{name}.csv", "w", encoding="utf-8", newline="\n") as f:
                csv.writer(f, lineterminator="\n").writerows([head, *([f"{v:.6g}" if isinstance(v, float) else v for v in r] for r in rows)])
            print(f"wrote {DATA / name}.csv", flush=True)
    plot_style.use()
    mpl.rcParams.update(STYLE)
    table, out = Table(Path(a.tables)), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in a.only:
        fig = FIGURES[name](a.width, table)
        fig.savefig(out / f"{name}.pgf")
        plot_style.plt.close(fig)
        print(f"wrote {out / name}.pgf", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
