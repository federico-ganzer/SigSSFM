"""Run a stage of the run plan (configs/stages.yaml), here or on the cluster.

    uv run python scripts/stage.py 1 --list              the runs and which are finished
    uv run python scripts/stage.py 1 --smoke             every configuration once, <= 200 updates
    uv run python scripts/stage.py 1 --jobs 4            run on this machine, 4 at a time, one core each
    uv run python scripts/stage.py 1 --only unit_test    part of a stage
    uv run python scripts/stage.py 1 --slurm [--dry-run] submit as one job array (slurm/cluster.yaml)
    uv run python scripts/stage.py 1 --slurm --smoke     the smoke runs as cluster jobs, to test the set-up

Finished runs are skipped, so the same command continues an interrupted stage. The test paths are
built once, before the first run. Output of each run: results/<name>/<grid>/seed<k>/, and what it
prints: results/logs/.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

from sigssfm import sweep
from sigssfm.config import ROOT, load_yaml, set_dotted


def stage_runs(stage: str, only: list[str] | None = None, smoke: bool = False) -> list[sweep.Run]:
    plan = load_yaml(ROOT / "configs" / "stages.yaml")
    key = stage if stage in plan else f"stage{stage}"
    if key not in plan:
        raise SystemExit(f"unknown stage {stage!r}; have {[k.removeprefix('stage') for k in plan]}")
    unknown = set(only or []) - set(plan[key])
    if unknown:
        raise SystemExit(f"unknown parts {sorted(unknown)}; stage has {list(plan[key])}")
    runs = []
    for part, e in plan[key].items():
        if only and part not in only:
            continue
        for arm in e["arms"]:
            runs += sweep.expand(e["layers"], [f"arm={arm}", *e.get("set", [])], e.get("grid"), e["seeds"], e.get("name"), smoke)
    return runs


def prepare(runs, smoke: bool = False) -> None:
    """Build the cached test paths that these runs read."""
    from sigssfm.evaluate import TestSet
    from sigssfm.inputs import ARMS
    from sigssfm.train import build_problem, smoke_config

    for r in runs:
        cfg = smoke_config(r.cfg) if smoke else r.cfg
        T = cfg["test"]
        t0 = time.time()
        test = TestSet(build_problem(cfg), int(T["n_paths"]), int(T["fine_steps"]), int(T["seed"]))
        if cfg["arm"] in ARMS:
            test.raw(ARMS[cfg["arm"]])
        if time.time() - t0 > 2:
            print(f"[test paths] {r.name} {r.grid_point}: {time.time() - t0:.0f} s", flush=True)


def one_core_env() -> dict:
    """One core per run: XLA sizes its thread pool by NPROC."""
    return {**os.environ, "JAX_PLATFORMS": "cpu", "NPROC": "1", "OMP_NUM_THREADS": "1", "PYTHONUTF8": "1"}


def run_local(stage: str, runs, only, jobs: int, smoke: bool) -> int:
    todo = [i for i, r in enumerate(runs) if smoke or not sweep.is_done(r)]
    print(f"{len(runs)} runs, {len(runs) - len(todo)} finished, {len(todo)} to do, {jobs} at a time", flush=True)
    if not todo:
        return 0
    prepare([runs[i] for i in todo], smoke)
    logs = ROOT / "results" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    base = [sys.executable, str(ROOT / "scripts" / "stage.py"), stage, *(["--only", *only] if only else []), *(["--smoke"] if smoke else [])]
    active, n_done, failed, t0 = {}, 0, [], time.time()
    while todo or active:
        while todo and len(active) < jobs:
            i = todo.pop(0)
            fh = open(logs / f"stage{stage}_{i:03d}.log", "w", encoding="utf-8")
            p = subprocess.Popen([*base, "--task-index", str(i)], stdout=fh, stderr=subprocess.STDOUT, env=one_core_env(), cwd=ROOT)
            active[p] = (i, fh, time.time())
        time.sleep(0.5)
        for p in [p for p in active if p.poll() is not None]:
            i, fh, t1 = active.pop(p)
            fh.close()
            r, n_done = runs[i], n_done + 1
            tag = f"{r.name} {sweep.slug(r.grid_point)} seed{r.seed}"
            f = r.run_dir / "final.json"
            if p.returncode == 0 and f.exists():
                K = json.loads(f.read_text(encoding="utf-8"))["K"]
                err = "  ".join(f"K={k}: {v['error_pct']:.3g}%" for k, v in K.items())
                print(f"[{n_done}] {tag}: {err}  ({time.time() - t1:.0f} s)", flush=True)
            else:
                failed.append(i)
                print(f"[{n_done}] {tag}: FAILED, see {logs / f'stage{stage}_{i:03d}.log'}", flush=True)
    print(f"finished in {(time.time() - t0) / 60:.1f} min, {len(failed)} failed", flush=True)
    return 1 if failed else 0


def index_list(idx: list[int]) -> str:
    """[0, 1, 2, 5] -> '0-2,5' (Slurm's --array syntax)."""
    parts, i = [], 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and idx[j + 1] == idx[j] + 1:
            j += 1
        parts.append(str(idx[i]) if i == j else f"{idx[i]}-{idx[j]}")
        i = j + 1
    return ",".join(parts)


def run_slurm(stage: str, runs, only, dry: bool, walltime: str | None, cluster_path: str, smoke: bool = False) -> int:
    from submit import load_cluster, submit

    todo = [i for i, r in enumerate(runs) if smoke or not sweep.is_done(r)]
    if not todo:
        print("all runs of this stage are finished")
        return 0
    part = (" --only " + " ".join(only) if only else "") + (" --smoke" if smoke else "")
    name = f"stage{stage}" + ("_smoke" if smoke else "")
    cluster = load_cluster(cluster_path)
    first = submit(f"{name}_prepare", f"scripts/stage.py {stage}{part} --prepare", None, "01:00:00", cluster, dry)
    submit(name, f"scripts/stage.py {stage}{part} --task-index $SLURM_ARRAY_TASK_ID", index_list(todo),
           walltime, cluster, dry, after=first)  # fmt: skip
    return 0


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", help="1, 2, 3 or 4")
    ap.add_argument("--only", nargs="*", default=None, metavar="PART", help="parts of the stage, as named in configs/stages.yaml")
    ap.add_argument("--list", action="store_true", help="print the runs and exit")
    ap.add_argument("--jobs", type=int, default=1, help="runs at a time on this machine, one core each")
    ap.add_argument("--smoke", action="store_true", help="<= 200 updates per run, tiny data; results/smoke/")
    ap.add_argument("--slurm", action="store_true", help="submit to the cluster instead of running here")
    ap.add_argument("--dry-run", action="store_true", help="with --slurm: write the job files, submit nothing")
    ap.add_argument("--walltime", default=None, help="with --slurm: HH:MM:SS per run")
    ap.add_argument("--cluster", default=str(ROOT / "slurm" / "cluster.yaml"))
    ap.add_argument("--prepare", action="store_true", help="only build the cached test paths")
    ap.add_argument("--task-index", type=int, default=None, help="run one entry of the list (used by the job array)")
    a = ap.parse_args(argv)

    runs = stage_runs(a.stage, a.only, a.smoke)
    if a.smoke:  # one seed of every configuration
        seen: dict = {}
        runs = [seen.setdefault((r.name, sweep.slug(r.grid_point)), r) for r in runs if (r.name, sweep.slug(r.grid_point)) not in seen]
    if a.list:
        for i, r in enumerate(runs):
            print(f"{i:3d}  {'done' if sweep.is_done(r) else '    '}  {r.name:26s} {sweep.slug(r.grid_point):8s} seed{r.seed}")
        n = sum(sweep.is_done(r) for r in runs)
        print(f"{len(runs)} runs ({sum(r.cfg['arm'] != 'S' for r in runs)} with a network), {n} finished")
        return 0
    if a.prepare:
        prepare([r for r in runs if not sweep.is_done(r)], a.smoke)
        return 0
    if a.task_index is not None:
        from run import run_one

        return run_one(runs[a.task_index], smoke=a.smoke)
    if a.slurm:
        return run_slurm(a.stage, runs, a.only, a.dry_run, a.walltime, a.cluster, a.smoke)
    return run_local(a.stage, runs, a.only, a.jobs, a.smoke)


if __name__ == "__main__":
    sys.exit(main())
