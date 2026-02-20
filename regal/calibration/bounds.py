from __future__ import annotations
from typing import Dict, Tuple, List

def bounds_to_scipy(bounds: Dict[str, Tuple[float, float]]) -> List[Tuple[float, float]]:
    order = ["kB", "kR", "mR", "mB"]
    return [tuple(bounds[k]) for k in order]

def x0_to_vector(x0: Dict[str, float]) -> list[float]:
    return [float(x0["kB"]), float(x0["kR"]), float(x0["mR"]), float(x0["mB"])]

def vector_to_params(x) -> Dict[str, float]:
    return {"kB": float(x[0]), "kR": float(x[1]), "mR": float(x[2]), "mB": float(x[3])}
