"""Submit a run spec to Slurm as a job array (one task per grid point x seed).

    uv run python scripts/submit.py configs/base.yaml configs/vehicle/default.yaml \
        --set arm=B --grid problem.c=0,0.5,1 --seeds 0 1 2 3 4 [--walltime 00:30:00] [--dry-run]

Takes the run-spec arguments of scripts/run.py, plus --walltime, --cluster and --dry-run. A whole
stage goes with scripts/stage.py --slurm. Both render slurm/array.sbatch.tmpl with slurm/cluster.yaml,
write slurm/jobs/<name>.sbatch and call sbatch (unless --dry-run).
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

from sigssfm import sweep
from sigssfm.config import ROOT

GPU_EXPORTS = "# Let XLA grow GPU memory instead of taking 75% at the start.\nexport XLA_PYTHON_CLIENT_PREALLOCATE=false"
CPU_EXPORTS = "export JAX_PLATFORMS=cpu NPROC=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK"


def load_cluster(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"{p} not found: copy slurm/cluster.example.yaml to slurm/cluster.yaml and fill it in")
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def render(name: str, command: str, array: str | None, walltime: str | None, cluster: dict, after: str | None = None) -> str:
    gpu = cluster.get("device", "cpu") == "gpu"
    lines = [f"#SBATCH --gres=gpu:{cluster.get('gpus', 1)}" if gpu else f"#SBATCH --cpus-per-task={cluster.get('cpus', 2)}"]
    if array is not None:
        lines.append(f"#SBATCH --array={array}")
    if after is not None:
        lines += [f"#SBATCH --dependency=afterok:{after}", "#SBATCH --kill-on-invalid-dep=yes"]
    lines += [str(x) for x in cluster.get("extra_sbatch") or []]
    tmpl = (ROOT / "slurm" / "array.sbatch.tmpl").read_text(encoding="utf-8")
    return tmpl.format(
        job_name=name[:60], account=cluster["account"], partition=cluster["partition"],
        walltime=walltime or cluster.get("default_walltime", "00:30:00"), log_dir=cluster.get("log_dir", "slurm/logs"),
        output="%x_%A_%a" if array is not None else "%x_%j", sbatch_lines="\n".join(lines), repo=cluster["repo"],
        module_lines="\n".join(f"module load {m}" for m in cluster.get("modules") or []),
        exports=GPU_EXPORTS if gpu else CPU_EXPORTS, command=command,
    )  # fmt: skip


def submit(name: str, command: str, array: str | None, walltime: str | None, cluster: dict, dry: bool, after: str | None = None) -> str | None:
    """Write the job file and submit it. Returns the job id (None in a dry run)."""
    script = render(name, command, array, walltime, cluster, after)
    out = ROOT / "slurm" / "jobs" / f"{name}.sbatch"
    out.parent.mkdir(parents=True, exist_ok=True)
    (ROOT / cluster.get("log_dir", "slurm/logs")).mkdir(parents=True, exist_ok=True)
    out.write_text(script, newline="\n", encoding="utf-8")
    print(f"wrote {out}")
    if dry:
        print(script)
        return None
    res = subprocess.run(["sbatch", "--parsable", str(out)], capture_output=True, text=True)
    if res.returncode:
        raise SystemExit(res.stderr or res.stdout)
    job = res.stdout.strip().split(";")[0]
    print(f"submitted {name}: job {job}")
    return job


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(usage="submit.py LAYERS... [run.py options] [--walltime HH:MM:SS] [--dry-run]")
    ap.add_argument("--cluster", default=str(ROOT / "slurm" / "cluster.yaml"))
    ap.add_argument("--walltime", default=None, help="HH:MM:SS; default: cluster default_walltime")
    ap.add_argument("--dry-run", action="store_true")
    a, run_args = ap.parse_known_args(argv)
    spec = argparse.ArgumentParser(prog="submit.py (run spec)", parents=[sweep.spec_parser()]).parse_args(run_args)
    runs = sweep.from_args(spec)
    name = runs[0].name + ("__smoke" if spec.smoke else "")
    command = f"scripts/run.py {shlex.join(run_args)} --task-index $SLURM_ARRAY_TASK_ID"
    submit(name, command, f"0-{len(runs) - 1}", a.walltime, load_cluster(a.cluster), a.dry_run)
    print(f"{len(runs)} array tasks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
