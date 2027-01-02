"""Tables over all finished runs: path errors, floors, ratios between arms paired by seed, cost.

    uv run python scripts/summary.py

Prints Markdown and writes results/summary.csv and results/comparisons.csv.
Systems ending in ", log h" are runs of stage 3, those in ", plain map" runs of stages 1 and 2.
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
# arm, reference, question
PAIRS = [("B", "A0", "H1"), ("B", "A0p", "H1"), ("B", "C", "H2a"), ("B", "D", "H2a"), ("E", "B", "H2b"),
         ("F2", "A0", "basis"), ("F2", "B", "basis"), ("F3", "E", "basis"), ("A0w", "A0", "basis"), ("Bw", "B", "basis"),
         ("B-euler", "B", "target"), ("A0-ssfm", "A0", "SSFM"), ("B", "A0-ssfm", "SSFM")]  # fmt: skip
ORDER = ["A0", "A0-ssfm", "A0w", "A0p", "B", "B-euler", "Bw", "C", "D", "E", "F2", "F3", "S"]
LOG_H, PLAIN = ", log h", ", plain map"
# (map.split, net.step_input) -> ending of the system name
ENDINGS = {("odd_even", "h"): "", ("odd_even", "sqrt_log"): LOG_H, (None, "sqrt_log"): PLAIN, (None, "h"): PLAIN + ", h"}
# new, old, question, title
CHANGES = [("", LOG_H, "step input", "Networks that see h against networks that see sqrt h and log h"),
           (LOG_H, PLAIN, "map", "Odd/even map against the plain map")]  # fmt: skip


def ending(problem: str) -> str:
    return max((e for e in ENDINGS.values() if problem.endswith(e)), key=len)


def collect(root: Path) -> list[dict]:
    """One row per run and number of steps."""
    rows = []
    for f in sorted(root.glob("*/*/seed*/final.json")):
        if "smoke" in f.relative_to(root).parts:
            continue
        rec = json.loads(f.read_text(encoding="utf-8"))
        if rec.get("smoke"):
            continue
        cfg = yaml.safe_load((f.parent / "config.yaml").read_text(encoding="utf-8"))
        form = cfg["map"].get("form")
        arm = rec["arm"] + (f"-{form}" if form else "-euler" if cfg["map"]["small_step"] == "euler" else "")
        split = "odd_even" if form else cfg["map"].get("split")  # SSFM's map has no split
        problem = rec["problem"] + ("" if arm == "S" else ENDINGS[split, cfg["net"].get("step_input", "sqrt_log")])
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
    return sorted(dict.fromkeys(r["problem"] for r in rows), key=lambda p: [*ENDINGS.values()].index(ending(p)))


def paired_ratio(new, old) -> dict:
    """Geometric mean of new / old, 95% t interval, and pairs below 1."""
    d = np.log(np.asarray(new) / np.asarray(old))
    n = len(d)
    half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / n**0.5 if n > 1 else float("nan")
    return {"seeds": n, "ratio": float(np.exp(d.mean())), "low": float(np.exp(d.mean() - half)),
            "high": float(np.exp(d.mean() + half)), "seeds_lower": int((d < 0).sum())}  # fmt: skip


def compare(rows: list[dict]) -> list[dict]:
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


def compare_versions(rows: list[dict]) -> list[dict]:
    """Each arm against itself under the previous protocol."""
    err = {(r["problem"], r["arm"], r["K"], r["seed"]): r["error"] for r in rows if r["status"] == "done"}
    out = []
    for new, old, question, _ in CHANGES:
        for problem in [p for p in systems(rows) if ending(p) == new]:
            other = problem.removesuffix(new) + old
            for arm in ordered(r["arm"] for r in rows if r["problem"] == problem):
                for K in KS:
                    seeds = sorted(s for (p, a, k, s) in err if (p, a, k) == (problem, arm, K) and (other, arm, K, s) in err)
                    if seeds:
                        out.append({"problem": problem, "question": question, "arm": arm, "against": arm + old, "K": K,
                                    **paired_ratio(*([err[p, arm, K, s] for s in seeds] for p in (problem, other)))})  # fmt: skip
    return out


def gains(rows: list[dict]) -> list[dict]:
    """error(A0)^2 - error(B)^2 in squared % of the spread, paired by seed, and the same from the floors."""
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
    """Solver steps that reach the error `target`, by log-log interpolation. inf if out of range."""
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
        solver = {r["K"]: r["error"] for r in rows if r["arm"] == "S" and r["problem"] == problem.removesuffix(ending(problem)) and r["status"] == "done"}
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
    versions = compare_versions(rows)
    for _, _, question, title in CHANGES:
        c = {(x["problem"], x["arm"], x["K"]): x for x in versions if x["question"] == question}
        if c:
            print(f"\n### {title}\n\nRatio of path errors, same arm, paired by seed: geometric mean (95% interval), seeds below 1.\n")
            body = [[p, a, *(ratio_text(c.get((p, a, K))) for K in KS)] for p, a in dict.fromkeys((p, a) for p, a, _ in c)]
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
    for name, data in (("summary.csv", rows), ("comparisons.csv", pairs + compare_versions(rows))):
        if data:
            with open(root / name, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    print(f"\nwrote {root / 'summary.csv'}" + (f" and {root / 'comparisons.csv'}" if pairs else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
