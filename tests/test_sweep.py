"""Run specs: grid parsing, grid x seeds expansion, smoke subset, resume guard, and the run plan."""

import json
import sys

from sigssfm import sweep
from sigssfm.config import ROOT, config_hash, resolve

sys.path.insert(0, str(ROOT / "scripts"))

ODD_EVEN = {"small_step": "second_order", "split": "odd_even"}


def test_parse_grid():
    g = sweep.parse_grid(["problem.c=0,0.5,1", "optim.lr=1e-3,5e-4"])
    assert g == {"problem.c": [0, 0.5, 1], "optim.lr": [1e-3, 5e-4]}


def test_null_removes_a_key():
    """A layer or an override takes a key out by setting it to null: the config, and so its hash, is that of one without it."""
    without = {"map": {"small_step": "second_order"}}
    assert resolve([{"map": ODD_EVEN}, {"map": {"split": None}}]) == without
    assert resolve([{"map": ODD_EVEN}], ["map.split=null"]) == without
    assert resolve([without, {"new": {"a": 1, "b": None}}]) == {**without, "new": {"a": 1}}


def test_protocol_is_the_odd_even_map(tmp_path):
    """configs/base.yaml holds the main map, one layer gives back the plain one, and their runs go to different folders."""
    (main,) = sweep.expand(["configs/base.yaml", "configs/magnet/default.yaml"], results_root=tmp_path)
    assert main.cfg["map"] == ODD_EVEN and main.name == "magnet-odd_even__B"
    (plain,) = sweep.expand(["configs/base.yaml", "configs/plain_map.yaml", "configs/magnet/default.yaml"], results_root=tmp_path)
    assert plain.cfg["map"] == {"small_step": "second_order"} and plain.name == "magnet-default__B"


def test_expand_grid_and_seeds(tmp_path):
    runs = sweep.expand(["configs/base.yaml"], ["arm=E"], {"problem.c": [0.5, 1]}, [0, 1, 2], results_root=tmp_path)
    assert len(runs) == 6  # 2 grid points x 3 seeds, grid outer
    assert [r.seed for r in runs[:3]] == [0, 1, 2]
    assert runs[3].grid_point == {"problem.c": 1} and runs[3].cfg["problem"]["c"] == 1
    assert all(r.cfg["arm"] == "E" for r in runs)
    assert runs[0].run_dir == tmp_path / "base-odd_even__E" / "c0.5" / "seed0"
    assert runs[0].cfg is not runs[1].cfg


def test_default_seed_and_name(tmp_path):
    runs = sweep.expand(["configs/base.yaml", "configs/vehicle/weak.yaml"], results_root=tmp_path)
    assert len(runs) == 1 and runs[0].seed == 0 and runs[0].name == "vehicle-weak-odd_even__B"


def test_smoke_subset(tmp_path):
    runs = sweep.expand(["configs/base.yaml"], grid={"problem.c": [0.5, 1]}, seeds=[3, 4], smoke=True, results_root=tmp_path)
    assert len(runs) == 1 and runs[0].seed == 3
    assert runs[0].run_dir == tmp_path / "smoke" / "base-odd_even__B" / "c0.5" / "seed3"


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


def test_finished_runs_keep_their_hash():
    """Hashes of runs finished on 29 and 30 December 2026, with both maps. A changed default would start them all again."""
    from stage import stage_runs

    runs = {(r.name, sweep.slug(r.grid_point), r.seed): config_hash(r.cfg) for stage in "123" for r in stage_runs(stage)}
    assert runs["pilot-default__B", "default", 0] == "32a5e08d4b27d7c6"
    assert runs["vehicle-default__B", "c0.5", 2] == "0f7e28cf3539779d"
    assert runs["vehicle-weak__B", "default", 4] == "b3699298b15c4c25"
    assert runs["magnet-default__S", "default", 0] == "3fb2fff04ef23cdf"
    assert runs["vehicle-default__S", "c1", 0] == "12319db6de7f7936"
    assert runs["magnet-odd_even__B", "default", 0] == "fc4e73d8f1480c47"
    assert runs["magnet-odd_even__F3", "default", 4] == "99226858961dd669"
    assert runs["vehicle-odd_even__E", "c1", 3] == "8eb9545506127a04"


def test_main_plan_repeats_the_experiments_of_stages_1_and_2():
    """Stage 3 differs from stages 1 and 2 in the map alone. Left out: the unit test, the Euler ablation, and arm S, which has no map."""
    from stage import stage_runs

    new, old = stage_runs("3"), stage_runs("1") + stage_runs("2")
    assert len(new) == 120 and all(r.cfg["map"] == ODD_EVEN for r in new)
    assert len({r.run_dir for r in new + old}) == len(new + old)
    old = [r for r in old if r.cfg["problem"]["name"] != "pilot" and r.cfg["arm"] != "S" and r.cfg["map"]["small_step"] == "second_order"]
    rest = [sorted(config_hash({**r.cfg, "map": None}) for r in runs) for runs in (new, old)]
    assert rest[0] == rest[1]


def test_trial_of_plain_h_changes_the_step_input_alone():
    """Stage 4 repeats arm B of stage 3 on the vehicle (c = 1) and the magnet, with networks that see h in place of sqrt h and log h."""
    from stage import stage_runs

    trial, main = stage_runs("4"), stage_runs("3")
    assert len(trial) == 10 and all(r.cfg["net"]["step_input"] == "h" for r in trial)
    assert not {r.run_dir for r in trial} & {r.run_dir for stage in "123" for r in stage_runs(stage)}
    twins = [r for r in main if r.cfg["arm"] == "B" and (r.cfg["problem"]["name"] == "magnet" or r.grid_point == {"problem.c": 1})]
    without = [{**r.cfg, "net": {k: v for k, v in r.cfg["net"].items() if k != "step_input"}} for r in trial]
    assert sorted(map(config_hash, without)) == sorted(config_hash(r.cfg) for r in twins)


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
