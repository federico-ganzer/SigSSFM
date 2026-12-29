"""Smallest path error the inputs of each arm allow on a system, by nested simulation (no training).

    uv run python scripts/floors.py configs/base.yaml configs/vehicle/default.yaml --set problem.c=0.25
    uv run python scripts/floors.py configs/base.yaml configs/magnet/default.yaml --arms A0 B --steps 2 4

Run it before training on a new system: it says which inputs can help at all. The floors of the planned
benchmarks are in src/sigssfm/data/floors.json; these go to results/floors/<system>.json, where training
runs find them. With the defaults, one arm at one number of steps takes 5 to 60 s on two cores.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time

from sigssfm import floors
from sigssfm.config import ROOT, resolve
from sigssfm.inputs import ARMS
from sigssfm.problems import problem_key
from sigssfm.train import build_problem


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layers", nargs="+")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--arms", nargs="*", default=["A0", "A0p", "B", "C", "D", "E", "F2"], help="F3 has the floor of E")
    ap.add_argument("--steps", nargs="*", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--starts", type=int, default=None, help="start states (outer samples)")
    ap.add_argument("--redraws", type=int, default=None, help="noise paths per start (inner samples)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    problem = build_problem(resolve([ROOT / p for p in a.layers], a.set))
    key = problem_key(problem)
    out = ROOT / "results" / "floors" / (re.sub(r"[^A-Za-z0-9.=_-]+", "_", key).strip("_") + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text(encoding="utf-8")).get(key, {}) if out.exists() else {}
    size = {k: v for k, v in (("n", a.starts), ("M", a.redraws)) if v is not None}

    def save():
        out.write_text(json.dumps({key: res}, indent=1), encoding="utf-8")

    res["spread"] = list(floors.spread(problem, seed=a.seed, **size))
    s = res["spread"][0]
    print(f"{key}: spread {s:.4f}. Floors in % of the spread (standard error):", flush=True)
    for arm in a.arms:
        if arm not in ARMS:
            raise SystemExit(f"unknown arm {arm!r}; have {list(ARMS)}")
        for K in a.steps:
            t0 = time.time()
            f, se = floors.floor(problem, arm, K, seed=a.seed, **size)
            res.setdefault(arm, {})[str(K)] = [f, se]
            if arm == "E":
                res.setdefault("F3", {})[str(K)] = [f, se]
            save()
            print(f"  {arm:4s} {K} steps  {100 * f / s:7.3f} ({100 * se / s:.3f})   {time.time() - t0:.0f} s", flush=True)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
