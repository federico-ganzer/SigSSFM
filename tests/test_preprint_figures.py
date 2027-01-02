"""Figures of the preprint: how the measured parts add up, and what reaches the LaTeX document."""

import io
import re
import shutil
import sys

import matplotlib as mpl
import numpy as np
import pytest
from matplotlib.backends.backend_pgf import RendererPgf

from sigssfm.config import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import preprint_figures as pf  # noqa: E402

needs_latex = pytest.mark.skipif(shutil.which("pdflatex") is None, reason="matplotlib needs pdflatex to write PGF")


def test_own_part_is_the_variance_over_the_seeds():
    """Five maps that share one output and differ by independent offsets of known size, in two components."""
    rng = np.random.default_rng(0)
    shared, offsets = rng.normal(size=(1, 4000, 2)), rng.normal(size=(5, 4000, 2)) * [0.3, 0.4]
    assert pf.own_part(shared + offsets) == pytest.approx(0.3**2 + 0.4**2, rel=0.03)


@pytest.mark.parametrize(
    "error2,floor2,own2,want",
    [(10.0, 4.0, 2.0, (4.0, 4.0, 2.0)), (10.0, 9.0, 2.0, (9.0, 0.0, 1.0)), (10.0, 10.5, 2.0, (10.0, 0.0, 0.0))],
    ids=["usual", "own part above the learning error", "floor above the error"],
)
def test_the_parts_add_up_to_the_squared_error(error2, floor2, own2, want):
    """Floor, common part, own part. Sampling error can push one part over the whole; the sum stays the squared error."""
    got = pf.parts(error2, floor2, own2)
    assert got == pytest.approx(want) and sum(got) == pytest.approx(error2)


def test_a_missing_system_is_named(tmp_path):
    lines = (ROOT / "results" / "summary.csv").read_text(encoding="utf-8").splitlines()
    (tmp_path / "summary.csv").write_text("\n".join(s for s in lines if "magnet" not in s), encoding="utf-8")
    with pytest.raises(SystemExit, match="magnet"):
        pf.main(["--only", "input_sets", "--tables", str(tmp_path / "summary.csv"), "--out", str(tmp_path)])


def test_same_inputs_goes_from_the_truth_to_level_3():
    """Four panels: true end points, SSFM, signature of order 2, signature of order 3, each map with its own distance to the truth."""
    D = pf.read_data("same_inputs")
    fig = pf.fig_same_inputs(6.5, None)
    panels = [ax for ax in fig.axes if ax.get_title(loc="left")]
    assert [ax.get_title(loc="left").split("\n")[0] for ax in panels] == ["True end points", "SSFM", "Signature, order 2", "Signature, order 3"]
    assert not panels[0].texts
    for ax, name in zip(panels[1:], ("ssfm", "order2", "order3")):
        distance = np.mean((D[f"{name}_x"] - D["x"]) ** 2 + (D[f"{name}_y"] - D["y"]) ** 2) ** 0.5
        assert f"{distance:.3f}" in ax.texts[0].get_text()
    pf.plot_style.plt.close(fig)


@needs_latex
@pytest.mark.parametrize("width", [5.5, 6.5])
def test_nothing_is_cut_off(width):
    """No legend is wider than the page and no title sticks out at the top, with text as large as LaTeX sets it. 5.5 in is the
    text width of several conference styles."""
    table = pf.Table(ROOT / "results" / "summary.csv")
    with mpl.rc_context():
        pf.plot_style.use()
        mpl.rcParams.update(pf.STYLE)
        for name, draw in pf.FIGURES.items():
            fig = draw(width, table)
            for legend in fig.legends:
                assert legend.get_window_extent(RendererPgf(fig, None)).width <= fig.bbox.width, name
            fig.savefig(io.StringIO(), format="pgf")  # places the panels
            assert fig.get_tightbbox(RendererPgf(fig, None)).y1 <= fig.get_figheight() + 0.01, name
            pf.plot_style.plt.close(fig)


@needs_latex
def test_every_figure_is_one_pgf_file_for_outside_readers(tmp_path):
    """Drawn from tracked files only. No pictures next to the PGF file, the width that was asked for, and no names from inside the project."""
    assert pf.main(["--out", str(tmp_path), "--width", "5.5"]) == 0
    assert {p.name for p in tmp_path.iterdir()} == {f"{name}.pgf" for name in pf.FIGURES}
    for name in pf.FIGURES:
        text = (tmp_path / f"{name}.pgf").read_text(encoding="utf-8")
        body = text[text.index(r"\begingroup") :]
        assert body.count(r"\pgfqpoint{5.500000in}") >= 1, name
        assert not re.search(r"\\(pgfimage|includegraphics|mathdefault)", body), name
        shown = " ".join(re.findall(r"\\pgftext\[.*", body))
        assert not re.search(r"\b(A0p?|B|C|D|E|F2|F3)\b|A0\+|[Ss]tage|[Pp]rotocol", shown), name
