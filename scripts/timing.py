"""Time a few updates of a run at full size and estimate the whole run. Nothing is reported from it.

    uv run python scripts/timing.py configs/base.yaml configs/vehicle/default.yaml --set arm=B [--updates 400]
    ... --cores 0          all cores for one run; the default is one core, as in scripts/stage.py

The first call for a system also builds its test paths (a few minutes), which are cached and not counted.
Output: results/smoke/timing/<name>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def peak_memory_gb() -> float | None:
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    except ImportError:  # Windows
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layers", nargs="+")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--updates", type=int, default=400)
    ap.add_argument("--cores", type=int, default=1, help="0 = all")
    a = ap.parse_args(argv)
    if a.cores:  # before JAX starts: XLA sizes its thread pool by NPROC
        os.environ.update(NPROC=str(a.cores), OMP_NUM_THREADS=str(a.cores))

    from stage import prepare

    from sigssfm import sweep
    from sigssfm.train import train

    (r,) = sweep.expand(a.layers, a.set)
    prepare([r])
    steps = int(r.cfg["optim"]["steps"])
    folder = r.run_dir.parents[2] / "smoke" / "timing" / r.name
    cfg = {**r.cfg, "log": {**r.cfg["log"], "every": a.updates // 2, "evals": 0}}
    f = train(cfg, folder, resume=False, stop_at=a.updates)
    rows = [json.loads(ln) for ln in (folder / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if '"loss"' in ln]
    second_half = rows[-1]["train_seconds"] - rows[0]["train_seconds"]  # the first half holds the compilation
    ms = 1e3 * second_half / (rows[-1]["step"] - rows[0]["step"])
    est = f["setup_seconds"] + steps * ms / 1e3 + f["eval_seconds"]
    rec = {"name": r.name, "cores": a.cores or os.cpu_count(), "ms_per_update": ms, "setup_seconds": f["setup_seconds"],
           "eval_seconds": f["eval_seconds"], "updates": steps, "minutes_per_run": est / 60, "peak_memory_gb": peak_memory_gb()}  # fmt: skip
    (folder.parent / f"{r.name}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
