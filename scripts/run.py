"""Train the runs of one run spec: config layers + overrides + optional grid + seeds.

    uv run python scripts/run.py configs/base.yaml configs/pilot/default.yaml --set arm=B
    uv run python scripts/run.py configs/base.yaml configs/vehicle/default.yaml \
        --set arm=B --grid problem.c=0,0.5,1 --seeds 0 1 2 3 4
    uv run python scripts/run.py LAYERS... --smoke     # <= 200 updates, first seed and grid point
    uv run python scripts/run.py LAYERS... --list      # print the runs and exit

Config layers come first. Without --task-index every run executes in turn. With it, only that run
(Slurm job arrays, see scripts/submit.py). To run a whole stage, several runs at a time, use
scripts/stage.py. A run directory is resumed only if it holds the same resolved config; otherwise
pass a different --name, or --no-resume to overwrite.
"""

from __future__ import annotations

import argparse
import sys
import traceback

from sigssfm import sweep
from sigssfm.train import train


def run_one(r: sweep.Run, smoke: bool = False, resume: bool = True) -> int:
    """Train one run. Returns 0 if it finished, 1 on an error, 2 if training was halted."""
    if resume and not smoke:
        if sweep.is_done(r):
            print(f"[skip] {r.run_dir} is finished", flush=True)
            return 0
        if sweep.holds_other_config(r):
            print(f"[refused] {r.run_dir} holds a different config: use another --name, or --no-resume", flush=True)
            return 1
    print(f"[run] {r.name} seed={r.seed} grid={r.grid_point} -> {r.run_dir}", flush=True)
    try:
        final = train(r.cfg, r.run_dir, smoke=smoke, resume=resume and not smoke)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        r.run_dir.mkdir(parents=True, exist_ok=True)
        (r.run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        return 1
    (r.run_dir / "error.txt").unlink(missing_ok=True)
    err = "  ".join(f"K={k}: {v['error_pct']:.3g}%" for k, v in final["K"].items() if v["error_pct"] is not None)
    print(f"[done] status={final['status']}  path error (% of spread) {err}", flush=True)
    return 0 if final["status"] == "done" else 2


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, parents=[sweep.spec_parser()])
    ap.add_argument("--task-index", type=int, default=None)
    ap.add_argument("--list", action="store_true", help="print the runs and exit")
    ap.add_argument("--no-resume", action="store_true")
    a = ap.parse_args(argv)

    runs = sweep.from_args(a)
    if a.list:
        for i, r in enumerate(runs):
            print(i, r.seed, r.grid_point, r.run_dir)
        return 0
    if a.task_index is not None:
        runs = [runs[a.task_index]]
    return max([run_one(r, a.smoke, not a.no_resume) for r in runs], default=0)


if __name__ == "__main__":
    sys.exit(main())
