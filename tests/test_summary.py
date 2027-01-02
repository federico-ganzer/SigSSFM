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


# Settings of _run. The default is the main protocol.
LOG_H = {"step_input": None}  # stage 3
PLAIN = {"step_input": None, "split": None}  # stages 1 and 2


def _run(root, arm, seed, err, smoke=False, status="done", split="odd_even", step_input="h", small_step="second_order", form=None):
    d = root / f"{split}-{step_input}-{small_step}-{form}__{arm}" / "default" / f"seed{seed}"
    d.mkdir(parents=True)
    K = {str(k): {"error": e, "error_pct": 100 * e, "floor_pct": None, "learning": None} for k, e in err.items()}
    rec = {"problem": "p", "arm": arm, "seed": seed, "status": status, "spread": 1.0, "smoke": smoke, "K": K, "train_seconds": 60.0}
    (d / "final.json").write_text(json.dumps(rec))
    options = {k: v for k, v in (("split", split), ("form", form)) if v}
    cfg = {"map": {"small_step": small_step, **options}, "net": {"step_input": step_input} if step_input else {}}
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))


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


def test_earlier_protocols_are_systems_of_their_own(tmp_path, capsys):
    """Runs of the main protocol carry the bare name of the system. Each arm is paired with itself under the protocol that differs in one setting."""
    for s in range(5):
        for arm, errors in (("A0", (0.10, 0.20, 0.40)), ("B", (0.02, 0.05, 0.20))):
            for version, e in zip(({}, LOG_H, PLAIN), errors):
                _run(tmp_path, arm, s, dict.fromkeys((1, 2, 4, 8), e * (1 + 0.01 * s)), **version)
    rows = summary.collect(tmp_path)
    ratio = {(c["problem"], c["arm"], c["against"]): c["ratio"] for c in summary.compare(rows) if c["K"] == 4}
    assert ratio == pytest.approx({("p", "B", "A0"): 0.2, ("p, log h", "B", "A0"): 0.25, ("p, plain map", "B", "A0"): 0.5})
    v = {(c["question"], c["problem"], c["arm"], c["against"]): c for c in summary.compare_versions(rows) if c["K"] == 4}
    assert {k: c["ratio"] for k, c in v.items()} == pytest.approx({
        ("step input", "p", "A0", "A0, log h"): 0.5, ("step input", "p", "B", "B, log h"): 0.4,
        ("map", "p, log h", "A0", "A0, plain map"): 0.5, ("map", "p, log h", "B", "B, plain map"): 0.25})  # fmt: skip
    assert all(c["seeds"] == c["seeds_lower"] == 5 for c in v.values())
    summary.print_tables(rows, summary.compare(rows))
    out = capsys.readouterr().out
    assert out.index("### p\n") < out.index("### p, log h\n") < out.index("### p, plain map\n")  # main results first
    assert out.index("### Networks that see h against") < out.index("### Odd/even map against the plain map")


def test_every_config_has_its_protocol_in_the_name(tmp_path):
    """sqrt_log is what a config without the key step_input means. The plain map with networks that see h belongs to no stage, so it does
    not count as a run of stages 1 and 2."""
    e = dict.fromkeys((1, 2, 4, 8), 0.1)
    _run(tmp_path, "B", 0, e, step_input="sqrt_log")
    _run(tmp_path, "C", 0, e, split=None)
    assert {(r["arm"], r["problem"]) for r in summary.collect(tmp_path)} == {("B", "p, log h"), ("C", "p, plain map, h")}


def test_variants_of_stage_6_stand_next_to_the_main_runs(tmp_path):
    """SSFM's own map, B with an Euler step and the raw-word arms are rows of the same system, each paired with its twin."""
    ssfm = {"split": None, "small_step": "euler", "form": "ssfm"}
    for arm, e, version in (("A0", 0.10, {}), ("B", 0.04, {}), ("A0", 0.20, ssfm), ("B", 0.05, {"small_step": "euler"}), ("A0w", 0.11, {}), ("Bw", 0.02, {})):
        for s in range(2):
            _run(tmp_path, arm, s, dict.fromkeys((1, 2, 4, 8), e), **version)
    rows = summary.collect(tmp_path)
    assert {r["problem"] for r in rows} == {"p"}
    assert summary.ordered(r["arm"] for r in rows) == ["A0", "A0-ssfm", "A0w", "B", "B-euler", "Bw"]
    ratio = {(c["arm"], c["against"]): c["ratio"] for c in summary.compare(rows) if c["K"] == 4}
    assert ratio == pytest.approx({("B", "A0"): 0.4, ("A0-ssfm", "A0"): 2.0, ("B", "A0-ssfm"): 0.2, ("B-euler", "B"): 1.25, ("A0w", "A0"): 1.1, ("Bw", "B"): 0.5})


def test_the_solver_belongs_to_every_protocol(tmp_path, capsys):
    """Arm S has no map: one table of its errors, and its steps to the error of each map under every protocol."""
    _run(tmp_path, "S", 0, {k: 1.0 / k for k in (1, 2, 4, 8, 16, 32, 64)}, **PLAIN)
    for version, e in (({}, 0.05), (LOG_H, 0.10), (PLAIN, 0.20)):
        _run(tmp_path, "B", 0, dict.fromkeys((1, 2, 4, 8), e), **version)
    rows = summary.collect(tmp_path)
    assert {r["problem"] for r in rows if r["arm"] == "S"} == {"p"}
    summary.print_tables(rows, summary.compare(rows))
    main, rest = capsys.readouterr().out.split("### p, log h\n")
    log_h, plain = rest.split("### p, plain map\n")
    assert "| B | 20 | 20 | 20 | 20 |" in main and "| B | 10 | 10 | 10 | 10 |" in log_h and "| B | 5 | 5 | 5 | 5 |" in plain
    assert "Solver with the inputs of B" in main and "Solver with the inputs of B" not in rest


@pytest.mark.parametrize("ending", ["", ", log h", ", plain map"])
def test_figure_titles_name_the_protocol(ending):
    import plot

    assert plot.title("magnet(T=4, delta=1, lam=0.1)" + ending) == "Magnet" + ending
    assert plot.title("vehicle(T=1, c=1, sigma_v=0.5, sigma_w=1.0472)" + ending) == "Vehicle, c = 1" + ending


@pytest.mark.parametrize("args,panels", [([], ["p", "p, log h", "p, plain map"]), (["--map", "main"], ["p"]), (["--map", "log_h", "plain"], ["p, log h", "p, plain map"])])
def test_a_figure_can_show_some_protocols_only(tmp_path, monkeypatch, args, panels):
    """--map keeps the panels of the protocols named. Without it all are drawn."""
    import plot

    for version in ({}, LOG_H, PLAIN):
        _run(tmp_path, "B", 0, {k: 0.1 / k for k in (1, 2, 4, 8)}, **version)
    titles = []
    monkeypatch.setattr(plot.plot_style, "savefig", lambda fig, *a: titles.extend(ax.get_title(loc="left") for ax in fig.axes if ax.get_visible()) or [])
    assert plot.main(["--results", str(tmp_path), *args]) == 0
    plot.plot_style.plt.close("all")
    assert titles == panels


@pytest.mark.parametrize("arm,variants", [("A0", ["A0-ssfm", "A0w"]), ("B", ["B-euler", "Bw"])])
def test_every_variant_has_the_colour_of_its_arm_and_a_marker_of_its_own(arm, variants):
    import plot

    assert {plot.colour(v) for v in variants} == {plot.colour(arm)}
    assert len({plot.MARKERS[v] for v in (arm, *variants)}) == 3


def test_variants_of_an_arm_share_its_colour_and_not_its_marker(tmp_path, monkeypatch):
    import plot

    for small_step in ("second_order", "euler"):
        _run(tmp_path, "B", 0, {k: 0.1 / k for k in (1, 2, 4, 8)}, **PLAIN, small_step=small_step)
    seen = []
    monkeypatch.setattr(plot.plot_style, "savefig", lambda fig, *a: seen.extend((ln.get_color(), ln.get_marker()) for ln in fig.axes[0].lines if ln.get_linestyle() == "-") or [])
    assert plot.main(["--results", str(tmp_path)]) == 0
    plot.plot_style.plt.close("all")
    assert [c for c, _ in seen] == [plot.plot_style.color("B")] * 2 and len({m for _, m in seen}) == 2
