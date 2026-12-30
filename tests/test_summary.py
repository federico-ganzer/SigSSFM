"""Tables over runs: pairing by seed, the interval of the decision rule, and the cost of a solver."""

import json
import sys

import numpy as np
import pytest
import yaml
from scipy import stats

from sigssfm.config import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import summary  # noqa: E402


def _run(root, arm, seed, err, smoke=False, status="done", split=None):
    d = root / f"{split or 'x'}__{arm}" / "default" / f"seed{seed}"
    d.mkdir(parents=True)
    K = {str(k): {"error": e, "error_pct": 100 * e, "floor_pct": None, "learning": None} for k, e in err.items()}
    rec = {"problem": "p", "arm": arm, "seed": seed, "status": status, "spread": 1.0, "smoke": smoke, "K": K, "train_seconds": 60.0}
    (d / "final.json").write_text(json.dumps(rec))
    (d / "config.yaml").write_text(yaml.safe_dump({"map": {"small_step": "second_order", **({"split": split} if split else {})}}))


def test_pairs_and_interval(tmp_path, capsys):
    rng = np.random.default_rng(0)
    a0, b = 0.10 * np.exp(rng.normal(0, 0.1, 5)), 0.04 * np.exp(rng.normal(0, 0.1, 5))
    for s in range(5):
        _run(tmp_path, "A0", s, dict.fromkeys((1, 2, 4, 8), a0[s]))
        _run(tmp_path, "B", s, dict.fromkeys((1, 2, 4, 8), b[s]))
    _run(tmp_path, "B", 5, dict.fromkeys((1, 2, 4, 8), 9.0), smoke=True)  # smoke runs never count
    _run(tmp_path, "B", 6, dict.fromkeys((1, 2, 4, 8), 9.0), status="halted")
    rows = summary.collect(tmp_path)
    (c,) = [c for c in summary.compare(rows) if (c["arm"], c["against"], c["K"]) == ("B", "A0", 4)]
    want = stats.ttest_rel(np.log(b), np.log(a0)).confidence_interval(0.95)
    assert (c["seeds"], c["seeds_lower"]) == (5, 5)
    assert np.log([c["low"], c["high"]]) == pytest.approx([want.low, want.high])
    assert c["ratio"] == pytest.approx(np.exp(np.mean(np.log(b / a0))))
    summary.print_tables(rows, summary.compare(rows))
    assert "halted" in capsys.readouterr().out


def test_gain_is_paired_and_free_of_a_common_learning_error(tmp_path, capsys):
    floor_a0, floor_b = 0.08, 0.02
    learning = np.array([0.0, 0.01, 0.03, 0.05, 0.10])  # differs between seeds, equal in the two arms
    for s, e in enumerate(learning):
        _run(tmp_path, "A0", s, dict.fromkeys((1, 2, 4, 8), float(np.hypot(floor_a0, e))))
        _run(tmp_path, "B", s, dict.fromkeys((1, 2, 4, 8), float(np.hypot(floor_b, e))))
    _run(tmp_path, "B", 5, dict.fromkeys((1, 2, 4, 8), 9.0), status="halted")
    rows = summary.collect(tmp_path)
    (g,) = [g for g in summary.gains(rows) if g["K"] == 4]
    assert (g["seeds"], g["seeds_above"]) == (5, 5)
    assert [g["gain"], g["low"], g["high"]] == pytest.approx([64.0 - 4.0] * 3)  # squared % of the spread
    summary.print_tables(rows, summary.compare(rows))
    assert "Gain of the area" in capsys.readouterr().out


def test_steps_needed():
    solver = {k: 1.0 / k for k in (1, 2, 4, 8, 16)}  # order 1
    assert summary.steps_needed(solver, 0.1) == pytest.approx(10.0)
    assert summary.steps_needed(solver, 0.01) == float("inf")
    assert summary.steps_needed(solver, 2.0) == 1.0


def test_the_split_map_is_a_system_of_its_own_and_is_paired_with_the_plain_map(tmp_path, capsys):
    ks = (1, 2, 4, 8)
    for s in range(5):
        for arm, plain, split in (("A0", 0.20, 0.10), ("B", 0.10, 0.02)):
            _run(tmp_path, arm, s, dict.fromkeys(ks, plain * (1 + 0.01 * s)))
            _run(tmp_path, arm, s, dict.fromkeys(ks, split * (1 + 0.01 * s)), split="odd_even")
    rows = summary.collect(tmp_path)
    ratio = {(c["problem"], c["arm"], c["against"]): c["ratio"] for c in summary.compare(rows) if c["K"] == 4}
    assert ratio["p", "B", "A0"] == pytest.approx(0.5) and ratio["p, odd/even map", "B", "A0"] == pytest.approx(0.2)
    m = {(c["problem"], c["arm"]): c for c in summary.compare_maps(rows) if c["K"] == 4}
    assert m["p", "A0"]["ratio"] == pytest.approx(0.5) and m["p", "B"]["ratio"] == pytest.approx(0.2)
    assert m["p", "B"]["seeds"] == m["p", "B"]["seeds_lower"] == 5
    summary.print_tables(rows, summary.compare(rows))
    assert "Odd/even map against the plain map" in capsys.readouterr().out


def test_figure_titles_name_the_split_map():
    import plot

    assert plot.title("magnet(T=4, delta=1, lam=0.1), odd/even map") == "Magnet, odd/even map"
    assert plot.title("vehicle(T=1, c=1, sigma_v=0.5, sigma_w=1.0472), odd/even map") == "Vehicle, c = 1, odd/even map"
    assert plot.title("magnet(T=4, delta=1, lam=0.1)") == "Magnet"
