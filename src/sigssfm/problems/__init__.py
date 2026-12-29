from sigssfm.problems.base import SDE
from sigssfm.problems.magnet import Magnet
from sigssfm.problems.pilot import Pilot
from sigssfm.problems.vehicle import Vehicle

REGISTRY = {"pilot": Pilot, "vehicle": Vehicle, "magnet": Magnet}


def make_problem(name: str, **kw) -> SDE:
    if name not in REGISTRY:
        raise KeyError(f"unknown problem {name!r}; have {sorted(REGISTRY)}")
    return REGISTRY[name](**kw)


def problem_key(problem: SDE) -> str:
    """Name and physical parameters, e.g. 'vehicle(T=1, c=1, sigma_v=0.5, sigma_w=1.0472)'. Keys floors and caches."""
    skip = {"m", "d", "err", "net", "name"}
    items = {k: getattr(problem, k) for k in problem.__dataclass_fields__ if k not in skip}
    txt = ", ".join(f"{k}={v:.5g}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in sorted(items.items()))
    return f"{problem.name}({txt})"


__all__ = ["SDE", "Magnet", "Pilot", "Vehicle", "REGISTRY", "make_problem", "problem_key"]
