"""Floors by nested simulation, against the formula and against the stored table."""

from dataclasses import replace

import jax
import pytest

from sigssfm import floors
from sigssfm.problems import Magnet, Vehicle


@pytest.mark.parametrize("N", [3, 4])
def test_one_short_step_matches_the_formula(N):
    """floor^2 = h^2 / (4 (2N - 1)) sum |bracket|^2 for a short step."""
    p = replace(Vehicle(), T=1 / 64)
    f, se = floors.linear_floor(p, 1, ("legendre", N), n=150, M=200)
    want = floors.floor_formula(p, p.start(jax.random.key(0), 1)[0], 1 / 64, N)
    assert f / want == pytest.approx(1.0, abs=0.04)


def test_stored_floors_cover_the_plan():
    from sigssfm.inputs import ARMS

    for p in (Vehicle(c=1), Vehicle(c=0.5), Vehicle(c=0), Vehicle(sigma_v=0.1, sigma_w=0.35), Magnet()):
        table = floors.stored(p)
        assert "spread" in table
        assert all(set(table[a]) == {"1", "2", "4", "8"} for a in ARMS)


def test_raw_words_have_the_floors_of_their_twins():
    """A change of basis does not change what the inputs allow. The stored table itself is frozen and does not list them."""
    import json

    table = floors.stored(Magnet())
    assert table["A0w"] == table["A0"] and table["Bw"] == table["B"]
    assert not any({"A0w", "Bw"} & set(v) for v in json.loads(floors.DATA.read_text(encoding="utf-8")).values())
    small = dict(n=4, M=200, m=32)
    assert floors.floor(Vehicle(), "Bw", 1, **small) == floors.floor(Vehicle(), "B", 1, **small)


@pytest.mark.slow
@pytest.mark.parametrize("problem", [Vehicle(), Magnet()], ids=lambda p: p.name)
@pytest.mark.parametrize("arm", ["A0", "A0p", "B", "C", "D", "E", "F2"])
def test_floors_match_the_table(problem, arm):
    linear = arm in ("A0", "A0p", "C", "D")
    f, se = floors.floor(problem, arm, 2, **(dict(n=300, M=300) if linear else dict(n=48, M=3000)))
    want, se0 = floors.stored(problem)[arm]["2"]
    assert abs(f - want) < 4 * (se**2 + se0**2) ** 0.5 + 0.02 * want
