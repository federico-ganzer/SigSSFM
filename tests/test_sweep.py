"""Run specs: grid parsing, grid x seeds expansion, smoke subset, resume guard, and the run plan."""

import json
import sys

from sigssfm import sweep
from sigssfm.config import ROOT, config_hash

sys.path.insert(0, str(ROOT / "scripts"))


def test_parse_grid():
    g = sweep.parse_grid(["problem.c=0,0.5,1", "optim.lr=1e-3,5e-4"])
    assert g == {"problem.c": [0, 0.5, 1], "optim.lr": [1e-3, 5e-4]}


def test_expand_grid_and_seeds(tmp_path):
    runs = sweep.expand(["configs/base.yaml"], ["arm=E"], {"problem.c": [0.5, 1]}, [0, 1, 2], results_root=tmp_path)
    assert len(runs) == 6  # 2 grid points x 3 seeds, grid outer
    assert [r.seed for r in runs[:3]] == [0, 1, 2]
    assert runs[3].grid_point == {"problem.c": 1} and runs[3].cfg["problem"]["c"] == 1
    assert all(r.cfg["arm"] == "E" for r in runs)
    assert runs[0].run_dir == tmp_path / "base__E" / "c0.5" / "seed0"
    assert runs[0].cfg is not runs[1].cfg


def test_default_seed_and_name(tmp_path):
    runs = sweep.expand(["configs/base.yaml", "configs/vehicle/weak.yaml"], results_root=tmp_path)
    assert len(runs) == 1 and runs[0].seed == 0 and runs[0].name == "vehicle-weak__B"


def test_smoke_subset(tmp_path):
    runs = sweep.expand(["configs/base.yaml"], grid={"problem.c": [0.5, 1]}, seeds=[3, 4], smoke=True, results_root=tmp_path)
    assert len(runs) == 1 and runs[0].seed == 3
    assert runs[0].run_dir == tmp_path / "smoke" / "base__B" / "c0.5" / "seed3"


def test_resume_guard(tmp_path):
    (r,) = sweep.expand(["configs/base.yaml"], results_root=tmp_path)
    assert not sweep.holds_other_config(r) and not sweep.is_done(r)  # empty dir
    r.run_dir.mkdir(parents=True)
    (r.run_dir / "env.json").write_text(json.dumps({"config_hash": config_hash(r.cfg)}))
    assert not sweep.holds_other_config(r)  # same config: safe to resume
    (r2,) = sweep.expand(["configs/base.yaml"], ["optim.lr=5e-4"], results_root=tmp_path)
    assert r2.run_dir == r.run_dir and sweep.holds_other_config(r2)
    (r.run_dir / "final.json").write_text(json.dumps({"status": "done", "smoke": False, "config_hash": config_hash(r.cfg)}))
    assert sweep.is_done(r) and not sweep.is_done(r2)


def test_run_plan_counts():
    """47 training runs in stage 1 and 80 in stage 2, every one in its own folder."""
    from stage import index_list, stage_runs

    one, two = stage_runs("1"), stage_runs("2")
    assert len(one) == 47 and sum(r.cfg["arm"] != "S" for r in two) == 80
    dirs = [r.run_dir for r in one + two]
    assert len(set(dirs)) == len(dirs)
    assert index_list([0, 1, 2, 5, 7, 8]) == "0-2,5,7-8"


def test_job_file():
    """The Slurm template renders for CPU arrays and for GPU jobs."""
    from submit import load_cluster, render

    c = load_cluster(ROOT / "slurm" / "cluster.example.yaml")
    cpu = render("stage1", "scripts/stage.py 1", "0-46", None, c, after="123")
    assert "--cpus-per-task=2" in cpu and "--array=0-46" in cpu and "afterok:123" in cpu and "--gres" not in cpu
    assert "--kill-on-invalid-dep=yes" in cpu  # a failed prepare job cancels the array instead of leaving it pending
    gpu = render("x", "scripts/run.py", None, "01:00:00", {**c, "device": "gpu"})
    assert "--gres=gpu:1" in gpu and "--array" not in gpu and "01:00:00" in gpu


def test_slurm_smoke_stays_smoke(monkeypatch):
    """--smoke --slurm submits smoke jobs: every submitted command carries --smoke, full stages never do."""
    import stage
    import submit

    sent = []
    monkeypatch.setattr(submit, "submit", lambda name, command, array, *a, **k: sent.append((name, command, array)) or "1")
    base = ["1", "--slurm", "--cluster", str(ROOT / "slurm" / "cluster.example.yaml")]
    assert stage.main([*base, "--smoke"]) == 0
    assert [a for _, _, a in sent] == [None, "0-4"]
    assert all("--smoke" in c.split() and "smoke" in n for n, c, _ in sent)
    sent.clear()
    monkeypatch.setattr(stage.sweep, "is_done", lambda r: False)
    assert stage.main(base) == 0
    assert [a for _, _, a in sent] == [None, "0-46"]
    assert not any("smoke" in n + c for n, c, _ in sent)
