"""Tables over all finished runs: errors, floors, paired comparisons between arms, and cost. Numbers only.

    uv run python scripts/summary.py [--results results]

Prints Markdown tables (paste them into experiment_logs/) and writes results/summary.csv (one row per
run and number of steps) and results/comparisons.csv.

A comparison pairs two arms by seed. It gives the ratio of path errors (geometric mean over seeds), its
95% interval (t interval of the mean log ratio) and how many seeds agree in sign. The rule for calling
one arm better is fixed in advance: the interval excludes 1 and at least 4 of 5 seeds agree.

The last table is for the second part of H1: the gain error(A0)^2 - error(B)^2 of every system, paired by
seed, next to the same difference of the floors. On the vehicle it should grow with c. Equal learning
errors in the two arms cancel in it, which they do not in the ratio.

Runs of the main map (map.split = odd_even in the config) carry the bare name of the system. Runs of the plain map, which
was the main one for stages 1 and 2, form systems of their own, named "..., plain map". One more table pairs every arm of
the main map with the same arm and seed of the plain map. Arm S has no map and serves both.

Variants of an arm have a name of their own. B-euler: B with the Euler-Maruyama step in place of the second-order step.
B-h: B whose networks see the step length h itself in place of sqrt h and log h (net.step_input = h in the config).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

from sigssfm.config import ROOT

KS = (1, 2, 4, 8)
# (arm, against, which question the pair answers)
PAIRS = [("B", "A0", "H1"), ("B", "A0p", "H1"), ("B", "C", "H2a"), ("B", "D", "H2a"), ("E", "B", "H2b"),
         ("F2", "A0", "basis"), ("F2", "B", "basis"), ("F3", "E", "basis"), ("B-euler", "B", "target"),
         ("B-h", "B", "step input")]  # fmt: skip
PLAIN = ", plain map"  # added to the name of the system
ORDER = ["A0", "A0p", "B", "B-euler", "B-h", "C", "D", "E", "F2", "F3", "S"]


def collect(root: Path) -> list[dict]:
    """One row per run and number of steps, from the final.json files. Smoke runs are left out."""
    rows = []
    for f in sorted(root.glob("*/*/seed*/final.json")):
        if "smoke" in f.relative_to(root).parts:
            continue
        rec = json.loads(f.read_text(encoding="utf-8"))
        if rec.get("smoke"):
            continue
        cfg = yaml.safe_load((f.parent / "config.yaml").read_text(encoding="utf-8"))
        arm = rec["arm"] + ("-euler" if cfg["map"]["small_step"] == "euler" else "") + ("-h" if cfg["net"].get("step_input") == "h" else "")
        problem = rec["problem"] + (PLAIN if rec["arm"] != "S" and not cfg["map"].get("split") else "")
        for K, v in rec["K"].items():
            rows.append({"problem": problem, "arm": arm, "K": int(K), "seed": rec["seed"], "status": rec["status"],
                         "error": v["error"], "error_pct": v["error_pct"], "floor_pct": v.get("floor_pct"),
                         "learning_pct": None if v.get("learning") is None else 100 * v["learning"] / rec["spread"],
                         "train_seconds": rec.get("train_seconds"), "us_per_map_step": rec.get("us_per_map_step"),
                         "run": str(f.parent.relative_to(root).as_posix())})  # fmt: skip
    return rows


def ordered(arms) -> list[str]:
    return sorted(set(arms), key=lambda a: (ORDER.index(a) if a in ORDER else 99, a))


def systems(rows: list[dict]) -> list[str]:
    """Names of the systems, those of the main map first."""
    return sorted(dict.fromkeys(r["problem"] for r in rows), key=lambda p: p.endswith(PLAIN))


def paired_ratio(new, old) -> dict:
    """Ratio of the errors new / old, paired: geometric mean, 95% t interval, pairs below 1."""
    d = np.log(np.asarray(new) / np.asarray(old))
    n = len(d)
    half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / n**0.5 if n > 1 else float("nan")
    return {"seeds": n, "ratio": float(np.exp(d.mean())), "low": float(np.exp(d.mean() - half)),
            "high": float(np.exp(d.mean() + half)), "seeds_lower": int((d < 0).sum())}  # fmt: skip


def compare(rows: list[dict]) -> list[dict]:
    """Paired ratios of path errors for every pair of arms with common seeds."""
    err = {(r["problem"], r["arm"], r["K"], r["seed"]): r["error"] for r in rows if r["status"] == "done"}
    out = []
    for problem in systems(rows):
        for arm, ref, question in PAIRS:
            for K in KS:
                seeds = sorted(s for (p, a, k, s) in err if (p, a, k) == (problem, arm, K) and (problem, ref, K, s) in err)
                if not seeds:
                    continue
                out.append({"problem": problem, "question": question, "arm": arm, "against": ref, "K": K,
                            **paired_ratio(*([err[problem, a, K, s] for s in seeds] for a in (arm, ref)))})  # fmt: skip
    return out


def compare_maps(rows: list[dict]) -> list[dict]:
    """The main map against the plain map: paired ratios for every arm with common seeds."""
    err = {(r["problem"], r["arm"], r["K"], r["seed"]): r["error"] for r in rows if r["status"] == "done"}
    out = []
    for problem in systems(rows):
        plain = problem + PLAIN
        for arm in ordered(r["arm"] for r in rows if r["problem"] == problem):
            for K in KS:
                seeds = sorted(s for (p, a, k, s) in err if (p, a, k) == (problem, arm, K) and (plain, arm, K, s) in err)
                if seeds:
                    out.append({"problem": problem, "question": "map", "arm": arm, "against": arm + PLAIN, "K": K,
                                **paired_ratio(*([err[p, arm, K, s] for s in seeds] for p in (problem, plain)))})  # fmt: skip
    return out


def gains(rows: list[dict]) -> list[dict]:
    """error(A0)^2 - error(B)^2 in squared % of the spread, paired by seed: mean, 95% t interval, seeds above
    zero, and the same difference of the floors (nan if a floor is missing)."""
    val = {(r["problem"], r["arm"], r["K"], r["seed"]): r for r in rows if r["status"] == "done"}
    out = []
    for problem in systems(rows):
        for K in KS:
            seeds = sorted(s for (p, a, k, s) in val if (p, a, k) == (problem, "A0", K) and (problem, "B", K, s) in val)
            if not seeds:
                continue
            a0, b = ([val[problem, arm, K, s] for s in seeds] for arm in ("A0", "B"))
            d = np.array([x["error_pct"] ** 2 - y["error_pct"] ** 2 for x, y in zip(a0, b)])
            n = len(d)
            half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / n**0.5 if n > 1 else float("nan")
            fa, fb = a0[0]["floor_pct"], b[0]["floor_pct"]
            out.append({"problem": problem, "K": K, "seeds": n, "gain": float(d.mean()), "low": float(d.mean() - half),
                        "high": float(d.mean() + half), "seeds_above": int((d > 0).sum()),
                        "floors": float("nan") if fa is None or fb is None else fa**2 - fb**2})  # fmt: skip
    return out


def steps_needed(solver: dict[int, float], target: float) -> float:
    """Steps (= drift evaluations) at which the solver reaches the error `target`, by log-log interpolation.
    inf if it never does within the steps tried."""
    Ks = sorted(solver)
    if solver[Ks[0]] <= target:
        return float(Ks[0])
    for a, b in zip(Ks, Ks[1:]):
        if solver[a] > target >= solver[b]:
            return float(a * (b / a) ** (np.log(solver[a] / target) / np.log(solver[a] / solver[b])))
    return float("inf")


def ratio_text(c: dict | None) -> str:
    if c is None:
        return "-"
    interval = f" ({c['low']:.3g} to {c['high']:.3g})" if c["seeds"] > 1 else ""
    return f"{c['ratio']:.3g}{interval}, {c['seeds_lower']}/{c['seeds']}"


def table(head: list[str], body: list[list[str]]) -> None:
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for row in body:
        print("| " + " | ".join(row) + " |")


def print_tables(rows: list[dict], pairs: list[dict]) -> None:
    for problem in systems(rows):
        done = [r for r in rows if r["problem"] == problem and r["status"] == "done"]
        maps = ordered(r["arm"] for r in done if r["arm"] != "S")
        by = defaultdict(list)
        for r in done:
            by[r["arm"], r["K"]].append(r)
        head = [f"K = {K}" for K in KS]
        print(f"\n### {problem}")
        if maps:
            body = []
            for arm in maps:
                cells = []
                for K in KS:
                    v = [r["error_pct"] for r in by[arm, K]]
                    f = by[arm, K][0]["floor_pct"] if v else None
                    sd = f" ({np.std(v, ddof=1):.2g})" if len(v) > 1 else ""
                    cells.append((f"{np.mean(v):.3g}{sd}" if v else "-") + (f" [{f:.3g}]" if f is not None else ""))
                t = [r["train_seconds"] / 60 for r in by[arm, KS[0]]]
                us = [r["us_per_map_step"] for r in by[arm, KS[0]] if r["us_per_map_step"]]
                body.append([arm, str(len(t)), *cells, f"{np.mean(t):.1f}", f"{np.mean(us):.2f}" if us else "-"])
            print("\nPath error in % of the spread, mean over seeds (standard deviation), and [floor].\n")
            table(["Arm", "Seeds", *head, "Training, min", "One map step, µs per path"], body)
        sel = [c for c in pairs if c["problem"] == problem]
        if sel:
            body = []
            for arm, ref, question in PAIRS:
                c = {x["K"]: x for x in sel if (x["arm"], x["against"]) == (arm, ref)}
                if c:
                    body.append([question, f"{arm} / {ref}", *(ratio_text(c.get(K)) for K in KS)])
            print("\nRatio of path errors, paired by seed: geometric mean (95% interval), seeds below 1.\n")
            table(["Question", "Arms", *head], body)
        pct = {r["K"]: r["error_pct"] for r in done if r["arm"] == "S"}
        if pct:
            print("\nSolver with the inputs of B and no network (S): path error in % of the spread at each number of steps.\n")
            table([str(k) for k in sorted(pct)], [[f"{pct[k]:.3g}" for k in sorted(pct)]])
        solver = {r["K"]: r["error"] for r in rows if r["arm"] == "S" and r["problem"] == problem.removesuffix(PLAIN) and r["status"] == "done"}
        if solver and maps:
            body = [[arm, *(f"{steps_needed(solver, float(np.mean([r['error'] for r in by[arm, K]]))):.0f}" if by[arm, K] else "-" for K in KS)] for arm in maps]
            print("\nDrift evaluations that S needs to reach the mean error of each map (one per step).\n")
            table(["Arm", *head], body)
    gain = {(g["problem"], g["K"]): g for g in gains(rows)}
    if gain:
        body = []
        for problem in sorted({p for p, _ in gain}):
            cells = []
            for K in KS:
                g = gain.get((problem, K))
                interval = f" ({g['low']:.3g} to {g['high']:.3g})" if g and g["seeds"] > 1 else ""
                cells.append(f"{g['gain']:.3g}{interval}, {g['seeds_above']}/{g['seeds']} [{g['floors']:.3g}]" if g else "-")
            body.append([problem, *cells])
        print("\n### Gain of the area, A0^2 - B^2\n\nSquared % of the spread, paired by seed: mean (95% interval), seeds above 0, and [floors].\n")
        table(["System", *[f"K = {K}" for K in KS]], body)
    maps = {(c["problem"], c["arm"], c["K"]): c for c in compare_maps(rows)}
    if maps:
        print("\n### Main map against the plain map\n\nRatio of path errors, same arm, paired by seed: geometric mean (95% interval), seeds below 1.\n")
        body = [[p, a, *(ratio_text(maps.get((p, a, K))) for K in KS)] for p, a in dict.fromkeys((p, a) for p, a, _ in maps)]
        table(["System", "Arm", *[f"K = {K}" for K in KS]], body)
    bad = sorted({(r["run"], r["status"]) for r in rows if r["status"] != "done"})
    if bad:
        print("\nStopped or halted, left out of all tables: " + ", ".join(f"{a} ({b})" for a, b in bad))


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "results"))
    a = ap.parse_args(argv)
    root = Path(a.results)
    rows = collect(root)
    if not rows:
        print("no finished runs yet")
        return 0
    pairs = compare(rows)
    print_tables(rows, pairs)
    for name, data in (("summary.csv", rows), ("comparisons.csv", pairs + compare_maps(rows))):
        if data:
            with open(root / name, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    print(f"\nwrote {root / 'summary.csv'}" + (f" and {root / 'comparisons.csv'}" if pairs else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
