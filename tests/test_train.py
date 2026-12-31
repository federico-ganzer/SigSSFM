"""Training loop: smoke cap, exact resume, fresh starts, output files."""

import json

import numpy as np
import pytest

from sigssfm.config import ROOT, resolve
from sigssfm.train import SMOKE_MAX_STEPS, train

TINY = ["net.width=8", "net.depth=1", "optim.batch=64", "noise.n_paths=512", "noise.small_steps=32", "pool.n_paths=128",
        "pool.times=4", "pool.small_steps=32", "test.n_paths=1000", "test.fine_steps=128", "test.n_quick=1000",
        "log.every=20", "log.ckpt_every=20", "log.evals=2"]  # fmt: skip


def _cfg(*over):
    return resolve([ROOT / "configs" / "base.yaml", ROOT / "configs" / "vehicle" / "default.yaml"], [*TINY, *over])


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    """Keep the tests' test paths out of results/cache."""
    import sigssfm.evaluate as ev

    init = ev.TestSet.__init__
    monkeypatch.setattr(ev.TestSet, "__init__", lambda self, *a, **k: init(self, *a, **{**k, "cache": tmp_path / "cache"}))


def _losses(run):
    rows = [json.loads(ln) for ln in (run / "metrics.jsonl").read_text().splitlines()]
    return [(r["step"], r["loss"]) for r in rows if "loss" in r]


def test_resume_continues_exactly(tmp_path):
    """40 updates in one go equal 20 updates, a stop, and 20 more."""
    whole = train(_cfg("optim.steps=40"), tmp_path / "a")
    assert train(_cfg("optim.steps=40"), tmp_path / "b", stop_at=20)["status"] == "stopped"
    parts = train(_cfg("optim.steps=40"), tmp_path / "b")
    assert parts["status"] == "done" and _losses(tmp_path / "a") == _losses(tmp_path / "b")
    assert whole["K"] == parts["K"]


def test_fresh_start_replaces_the_log(tmp_path):
    for _ in range(2):
        train(_cfg("optim.steps=20"), tmp_path / "run", resume=False)
    assert [s for s, _ in _losses(tmp_path / "run")] == [20]


@pytest.mark.parametrize("over", [(), ("map.split=null", "net.step_input=null")], ids=["main protocol", "stages 1 and 2"])
def test_smoke_cap_and_files(tmp_path, over):
    f = train(_cfg("optim.steps=100000", "test.fine_steps=256", *over), tmp_path / "run", smoke=True)
    assert f["steps_done"] == SMOKE_MAX_STEPS == 200 and f["smoke"]
    for name in ("config.yaml", "env.json", "metrics.jsonl", "final.json", "ckpt/teacher.eqx"):
        assert (tmp_path / "run" / name).exists()
    rec = json.loads((tmp_path / "run" / "final.json").read_text())  # valid JSON, no NaN
    assert set(rec["K"]) == {"1", "2", "4", "8"} and np.isfinite(rec["K"]["4"]["error"])


def test_solver_arm(tmp_path):
    """Arm S trains nothing. Its error falls like h: the second-order step has strong order 1."""
    f = train(_cfg("arm=S", "solver.steps=[8,16,32]", "test.fine_steps=1024", "test.n_paths=2000", "test.n_quick=2000"), tmp_path / "s")
    assert f["slopes"]["16-32"] == pytest.approx(1.0, abs=0.15)


def test_training_reads_the_network_settings(tmp_path):
    """The networks of the main protocol have one input fewer than those that see sqrt h and log h. A misspelt setting stops the run."""
    main, old = (train(_cfg("optim.steps=20", *over), tmp_path / str(i))["n_params"] for i, over in enumerate([(), ("net.step_input=null",)]))
    assert old - main == 2 * 8  # two networks of width 8
    with pytest.raises(TypeError, match="step_inputs"):
        train(_cfg("net.step_inputs=h"), tmp_path / "misspelt")
