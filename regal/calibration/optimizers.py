from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, Any, List, Union

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .objective import (
    build_objective_cache,
    objective_value_from_cache,
    objective_sse,
)
from .bounds import bounds_to_scipy, x0_to_vector, vector_to_params

PARAM_ORDER = ["kB", "kR", "mR", "mB"]


@dataclass(frozen=True)
class CalibrationResult:
    success: bool
    message: str
    fun: float
    x: Dict[str, float]
    breakdown: Dict[str, Any]
    nfev: int


def _bounds_arrays(bounds: Dict[str, Tuple[float, float]]) -> tuple[list[str], np.ndarray, np.ndarray]:
    keys = list(PARAM_ORDER)
    for k in keys:
        if k not in bounds:
            raise KeyError(f"bounds is missing key '{k}'. Expected keys: {PARAM_ORDER}")
    lows = np.array([bounds[k][0] for k in keys], dtype=float)
    highs = np.array([bounds[k][1] for k in keys], dtype=float)
    return keys, lows, highs


def _sample_x0s(
    bounds: Dict[str, Tuple[float, float]],
    n_starts: int,
    seed: int,
    sampling: str = "random",
) -> List[Dict[str, float]]:
    keys, lows, highs = _bounds_arrays(bounds)

    if n_starts <= 0:
        return []

    if sampling == "random":
        rng = np.random.default_rng(seed)
        u = rng.random((n_starts, len(keys)))
    elif sampling == "lhs":
        from scipy.stats import qmc
        sampler = qmc.LatinHypercube(d=len(keys), seed=seed)
        u = sampler.random(n=n_starts)
    else:
        raise ValueError(f"Unknown sampling mode '{sampling}'. Use 'random' or 'lhs'.")

    x = lows + u * (highs - lows)

    x0s: List[Dict[str, float]] = []
    for i in range(n_starts):
        x0s.append({k: float(x[i, j]) for j, k in enumerate(keys)})
    return x0s


def calibrate(
    patients: pd.DataFrame,
    anchors: Dict[str, Any],
    targets: Dict[str, float],
    weights: Dict[str, float],
    x0: Dict[str, float],
    bounds: Dict[str, Tuple[float, float]],
    method: str = "L-BFGS-B",
    maxiter: int = 2000,
    seasonality: Dict[str, Any] | None = None,
    seasonal_stress_test: bool = False,
) -> CalibrationResult:
    """
    Single-start calibration wrapper around the fast cached objective.

    Notes
    -----
    * For typical sweeps (seasonal_stress_test=False), this builds a cache once and
      evaluates the objective using only the three anchor dates (out/event60/event72).
      This removes the per-evaluation daily-grid work and is typically >4x faster.
    * If seasonal_stress_test=True, it falls back to the slower calendar engine
      (objective_sse) to preserve exploratory behavior.
    """
    x0v = np.array(x0_to_vector(x0), dtype=float)
    bnds = bounds_to_scipy(bounds)

    if seasonal_stress_test:
        # Preserve slow exploratory mode exactly.
        def f(x):
            val, _bd = objective_sse(
                patients,
                anchors,
                targets,
                weights,
                tuple(x),
                seasonality=seasonality,
                seasonal_stress_test=True,
            )
            return val

        res = minimize(
            f,
            x0=x0v,
            method=method,
            bounds=bnds,
            options={"maxiter": int(maxiter)},
        )

        fun, bd = objective_sse(
            patients,
            anchors,
            targets,
            weights,
            tuple(res.x),
            seasonality=seasonality,
            seasonal_stress_test=True,
        )
    else:
        cache = build_objective_cache(patients, anchors)

        def f(x):
            val, _bd = objective_value_from_cache(
                cache,
                targets,
                weights,
                tuple(x),
                compute_breakdown=False,
                compute_d80_date=False,
                seasonality=seasonality,
                seasonal_stress_test=False,
            )
            return val

        res = minimize(
            f,
            x0=x0v,
            method=method,
            bounds=bnds,
            options={"maxiter": int(maxiter)},
        )

        fun, bd = objective_value_from_cache(
            cache,
            targets,
            weights,
            tuple(res.x),
            compute_breakdown=True,
            compute_d80_date=True,
            seasonality=seasonality,
            seasonal_stress_test=False,
        )
        assert bd is not None

    return CalibrationResult(
        success=bool(res.success),
        message=str(res.message),
        fun=float(fun),
        x=vector_to_params(res.x),
        breakdown={
            "model_counts": bd.model_counts,
            "targets": bd.targets,
            "residuals": bd.residuals,
            "sse": bd.sse,
            "d80_date": bd.d80_date,
            "d80_penalty": bd.d80_penalty,
        },
        nfev=int(getattr(res, "nfev", -1)),
    )


def multistart_calibrate(
    patients: pd.DataFrame,
    anchors: Dict[str, Any],
    targets: Dict[str, float],
    weights: Dict[str, float],
    bounds: Dict[str, Tuple[float, float]],
    n_starts: int = 20,
    seed: int = 123,
    method: str = "L-BFGS-B",
    maxiter: int = 2000,
    include_center_start: bool = True,
    sampling: str = "random",
    return_all: bool = False,
    top_k: int = 1,
    seasonality: Dict[str, Any] | None = None,
    seasonal_stress_test: bool = False,
) -> Union[CalibrationResult, List[CalibrationResult]]:
    """Multistart wrapper around calibrate."""
    keys, lows, highs = _bounds_arrays(bounds)

    x0s = _sample_x0s(bounds, n_starts=int(n_starts), seed=int(seed), sampling=str(sampling))

    if include_center_start:
        center = {k: float((bounds[k][0] + bounds[k][1]) * 0.5) for k in keys}
        x0s = [center] + x0s

    results: List[CalibrationResult] = []
    for x0 in x0s:
        r = calibrate(
            patients,
            anchors,
            targets,
            weights,
            x0=x0,
            bounds=bounds,
            method=method,
            maxiter=maxiter,
            seasonality=seasonality,
            seasonal_stress_test=seasonal_stress_test,
        )
        results.append(r)

    results.sort(key=lambda rr: float(rr.fun))

    if return_all:
        return results
    if int(top_k) > 1:
        return results[: int(top_k)]
    return results[0]