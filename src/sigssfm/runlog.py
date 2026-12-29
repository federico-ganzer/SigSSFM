"""Run bookkeeping: environment record and metrics log (carried over from the FK-PINN code)."""

from __future__ import annotations

import json
import math
import os
import platform
import socket
import subprocess
import time
from pathlib import Path

import jax

from sigssfm.config import ROOT


def git_info() -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:  # noqa: BLE001
            return None

    status = run("status", "--porcelain")
    return {"commit": run("rev-parse", "HEAD"), "dirty": None if status is None else bool(status),
            "branch": run("branch", "--show-current")}  # fmt: skip


def env_info() -> dict:
    import equinox
    import optax

    return {
        "git": git_info(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "jax": jax.__version__,
        "equinox": equinox.__version__,
        "optax": optax.__version__,
        "devices": [str(d) for d in jax.devices()],
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def no_nan(x):
    """Replace nan and inf by None, so that the JSON files stay valid."""
    if isinstance(x, dict):
        return {k: no_nan(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [no_nan(v) for v in x]
    return None if isinstance(x, float) and not math.isfinite(x) else x


class JsonlLog:
    def __init__(self, path: Path, resume_step: int | None):
        """resume_step None: fresh start, any earlier log is discarded. Else keep lines up to resume_step."""
        self.path = path
        if resume_step is None:
            path.write_text("", encoding="utf-8")
        elif path.exists():  # drop lines logged after the checkpoint
            keep = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln and json.loads(ln).get("step", -1) <= resume_step]
            path.write_text("".join(ln + "\n" for ln in keep), encoding="utf-8")
        self.fh = open(path, "a", encoding="utf-8")

    def write(self, rec: dict):
        self.fh.write(json.dumps(rec) + "\n")
        self.fh.flush()

    def close(self):
        self.fh.close()
