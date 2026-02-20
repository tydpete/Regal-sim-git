from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd

from regal.model.survival import DAYS_PER_MONTH, lambda_from_median
from regal.model.survival_floor import additive_weibull_cdf_with_bg
from regal.model.invert_curve import calendar_death_curve, invert_date_for_target


# ---------------------------------------------------------------------
# Objective cache (hot path speedup)
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class ObjectiveCache:
    # Patient invariants
    rand_dates: pd.Series           # original rand_date series (needed for seasonal stress test)
    rand_ord: np.ndarray            # shape (N,)
    arm_is_bat: np.ndarray          # shape (N,), bool

    # Anchor ordinals (calendar)
    out_ord: float
    event60_ord: float
    event72_ord: float

    # Optional precomputed seasonal background cumulative hazards to anchors
    # (shape (N,) each). If not provided, objective falls back to constant mu floor.
    bg_cumhaz_out: Optional[np.ndarray] = None
    bg_cumhaz_event60: Optional[np.ndarray] = None
    bg_cumhaz_event72: Optional[np.ndarray] = None

    # “Today” for the D80-after-today constraint (fixed per run)
    today_ord: float = 0.0

    # Grid start ordinal for D80 bisection (earliest randomization date)
    min_rand_ord: float = 0.0


def build_objective_cache(
    patients: pd.DataFrame,
    anchors: Dict[str, Any],
    *,
    days_per_month: float = DAYS_PER_MONTH,
) -> ObjectiveCache:
    """Precompute patient + anchor invariants for fast objective evaluation.

    Build ONCE per calibration run (per sweep point), then reuse for all
    optimizer evaluations.
    """
    rand_dates = pd.to_datetime(patients["rand_date"])
    rand_ord = rand_dates.map(pd.Timestamp.toordinal).to_numpy(dtype=float)

    # Normalize arm labels: treat exactly "BAT" as BAT; everything else as non-BAT.
    arm_is_bat = (patients["arm"].astype(str).to_numpy() == "BAT")

    out_ord = float(pd.Timestamp(anchors["out_cutoff"]).toordinal())
    event60_ord = float(pd.Timestamp(anchors["event60_date"]).toordinal())
    event72_ord = float(pd.Timestamp(anchors["event72_date"]).toordinal())

    # Fixed "today" for the entire optimization run (removes nondeterminism + overhead)
    today_ord = float(pd.Timestamp.today().normalize().toordinal())

    # Earliest rand date (for D80 bisection bounds)
    min_rand_ord = float(np.min(rand_ord)) if rand_ord.size else today_ord

    def _col(name: str) -> Optional[np.ndarray]:
        if name in patients.columns:
            v = np.asarray(patients[name].to_numpy(dtype=float), dtype=float)
            if v.shape != rand_ord.shape:
                return None
            return v
        return None

    return ObjectiveCache(
        rand_dates=rand_dates,
        rand_ord=rand_ord,
        arm_is_bat=arm_is_bat,
        out_ord=out_ord,
        event60_ord=event60_ord,
        event72_ord=event72_ord,
        bg_cumhaz_out=_col("bg_cumhaz_out"),
        bg_cumhaz_event60=_col("bg_cumhaz_event60"),
        bg_cumhaz_event72=_col("bg_cumhaz_event72"),
        today_ord=today_ord,
        min_rand_ord=min_rand_ord,
    )


# ---------------------------------------------------------------------
# Objective breakdown (user-facing)
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class ObjectiveBreakdown:
    """Structured breakdown of the calibration objective."""

    model_counts: Dict[str, float]
    targets: Dict[str, float]
    residuals: Dict[str, float]
    sse: float
    d80_date: str | None = None
    d80_penalty: float = 0.0


# ---------------------------------------------------------------------
# Fast expected deaths at a single calendar ordinal
# ---------------------------------------------------------------------


def _expected_deaths_at_ordinal(
    cache: ObjectiveCache,
    anchor_ord: float,
    *,
    kB: float,
    kR: float,
    mB: float,
    mR: float,
    bg_cumhaz: Optional[np.ndarray],
    days_per_month: float = DAYS_PER_MONTH,
) -> float:
    # Follow-up months per patient to this anchor
    fu = (float(anchor_ord) - cache.rand_ord) / float(days_per_month)
    fu = np.maximum(0.0, fu)

    lamB = lambda_from_median(mB, kB)
    lamR = lambda_from_median(mR, kR)

    # Arm-wise CDFs
    if bg_cumhaz is None:
        p_bat = additive_weibull_cdf_with_bg(fu, lam=lamB, k=kB, bg_cumhaz=None)
        p_gps = additive_weibull_cdf_with_bg(fu, lam=lamR, k=kR, bg_cumhaz=None)
    else:
        # bg_cumhaz is already patient-specific cumulative hazard from rand_date to anchor
        p_bat = additive_weibull_cdf_with_bg(fu, lam=lamB, k=kB, bg_cumhaz=bg_cumhaz)
        p_gps = additive_weibull_cdf_with_bg(fu, lam=lamR, k=kR, bg_cumhaz=bg_cumhaz)

    p = np.where(cache.arm_is_bat, p_bat, p_gps)
    return float(np.sum(p))


def _d80_date_via_bisection_const_bg(
    cache: ObjectiveCache,
    *,
    kB: float,
    kR: float,
    mB: float,
    mR: float,
    target80: float = 80.0,
    max_steps: int = 28,
) -> Optional[float]:
    """Find ordinal where modeled deaths hit target80 via monotone bisection.

    Important:
      * Uses constant background floor for arbitrary dates (bg_cumhaz_* is only
        available at the 3 anchor dates).
      * This is only used for the D80 constraint / reporting and is gated to
        avoid overhead during the optimizer's inner loop.
    """

    def deaths_at(ord_val: float) -> float:
        return _expected_deaths_at_ordinal(
            cache,
            ord_val,
            kB=kB, kR=kR, mB=mB, mR=mR,
            bg_cumhaz=None,
        )

    lo = float(cache.min_rand_ord)
    today = float(cache.today_ord)

    d_today = deaths_at(today)
    if d_today >= float(target80):
        hi = today
    else:
        # extend forward up to 10 years
        hi = today + 365.0 * 10.0
        if deaths_at(hi) < float(target80):
            return None

    d_lo = deaths_at(lo)
    if d_lo >= float(target80):
        return lo

    for _ in range(int(max_steps)):
        mid = 0.5 * (lo + hi)
        if deaths_at(mid) >= float(target80):
            hi = mid
        else:
            lo = mid

    return float(hi)


# ---------------------------------------------------------------------
# Fast objective computation using the cache
# ---------------------------------------------------------------------


def objective_value_from_cache(
    cache: ObjectiveCache,
    targets: Dict[str, float],
    weights: Dict[str, float],
    params: Tuple[float, float, float, float],
    *,
    days_per_month: float = DAYS_PER_MONTH,
    compute_breakdown: bool = True,
    compute_d80_date: bool = False,
    seasonality: Dict[str, Any] | None = None,
    seasonal_stress_test: bool = False,
) -> Tuple[float, Optional[ObjectiveBreakdown]]:
    """Compute SSE (and optionally a breakdown) using cached invariants.

    Hot path:
      * O(N_patients × 3) per evaluation (out / event60 / event72).

    The exploratory seasonal_stress_test path remains available, but is slower:
      * It falls back to the daily-grid engine to preserve behavior.
    """
    kB, kR, mR, mB = params

    if seasonal_stress_test:
        # Preserve exploratory behavior exactly (slow path).
        patients = pd.DataFrame(
            {
                "rand_date": cache.rand_dates,
                "arm": np.where(cache.arm_is_bat, "BAT", "GPS"),
            }
        )
        anchors = {
            "out_cutoff": pd.Timestamp.fromordinal(int(cache.out_ord)),
            "event60_date": pd.Timestamp.fromordinal(int(cache.event60_ord)),
            "event72_date": pd.Timestamp.fromordinal(int(cache.event72_ord)),
        }
        date_grid, curve = calendar_death_curve(
            patients,
            anchors,
            kB=kB,
            kR=kR,
            mB=mB,
            mR=mR,
            days_per_month=days_per_month,
            seasonality=seasonality,
            seasonal_stress_test=True,
        )
        date_ord = np.array([pd.Timestamp(d).toordinal() for d in date_grid], dtype=float)

        def count_at(ord_val: float) -> float:
            idx = int(np.searchsorted(date_ord, ord_val, side="right") - 1)
            idx = min(max(idx, 0), len(curve) - 1)
            return float(curve[idx])

        model_counts = {
            "out": count_at(cache.out_ord),
            "event60": count_at(cache.event60_ord),
            "event72": count_at(cache.event72_ord),
        }
    else:
        model_counts = {
            "out": _expected_deaths_at_ordinal(
                cache,
                cache.out_ord,
                kB=kB,
                kR=kR,
                mB=mB,
                mR=mR,
                bg_cumhaz=cache.bg_cumhaz_out,
                days_per_month=days_per_month,
            ),
            "event60": _expected_deaths_at_ordinal(
                cache,
                cache.event60_ord,
                kB=kB,
                kR=kR,
                mB=mB,
                mR=mR,
                bg_cumhaz=cache.bg_cumhaz_event60,
                days_per_month=days_per_month,
            ),
            "event72": _expected_deaths_at_ordinal(
                cache,
                cache.event72_ord,
                kB=kB,
                kR=kR,
                mB=mB,
                mR=mR,
                bg_cumhaz=cache.bg_cumhaz_event72,
                days_per_month=days_per_month,
            ),
        }

    # SSE on anchor counts
    resid: Dict[str, float] = {}
    terms = []
    for key in ["out", "event60", "event72"]:
        w = float(weights.get(key, 1.0))
        tgt = float(targets[key])
        pred = float(model_counts[key])
        r = (pred - tgt) / max(1e-9, tgt)
        resid[key] = r
        terms.append(w * (r ** 2))
    sse_counts = float(np.sum(terms))

    # D80-after-today penalty (one-sided).
    # Violation check: D80 is before today iff expected_deaths(today) >= 80.
    d80_penalty = 0.0
    d80_date_str: str | None = None

    d80_w = float(weights.get("d80_future", 0.0))
    if d80_w > 0.0:
        d_today = _expected_deaths_at_ordinal(
            cache,
            cache.today_ord,
            kB=kB,
            kR=kR,
            mB=mB,
            mR=mR,
            bg_cumhaz=None,
            days_per_month=days_per_month,
        )
        if d_today >= 80.0:
            d80_ord = _d80_date_via_bisection_const_bg(
                cache, kB=kB, kR=kR, mB=mB, mR=mR, target80=80.0
            )
            if d80_ord is not None and d80_ord < cache.today_ord:
                months_early = (cache.today_ord - float(d80_ord)) / float(days_per_month)
                d80_penalty = d80_w * (months_early ** 2)
                if compute_d80_date:
                    d80_date_str = pd.Timestamp.fromordinal(int(round(d80_ord))).date().isoformat()
        else:
            if compute_d80_date:
                d80_ord = _d80_date_via_bisection_const_bg(
                    cache, kB=kB, kR=kR, mB=mB, mR=mR, target80=80.0
                )
                if d80_ord is not None:
                    d80_date_str = pd.Timestamp.fromordinal(int(round(d80_ord))).date().isoformat()

    sse_total = sse_counts + float(d80_penalty)

    if not compute_breakdown:
        return float(sse_total), None

    bd = ObjectiveBreakdown(
        model_counts=model_counts,
        targets=targets,
        residuals=resid,
        sse=float(sse_total),
        d80_date=d80_date_str,
        d80_penalty=float(d80_penalty),
    )
    return float(sse_total), bd


# ---------------------------------------------------------------------
# Backwards compatible wrapper
# ---------------------------------------------------------------------


def objective_sse(
    patients: pd.DataFrame,
    anchors: Dict[str, Any],
    targets: Dict[str, float],
    weights: Dict[str, float],
    params: Tuple[float, float, float, float],
    days_per_month: float = DAYS_PER_MONTH,
    seasonality: Dict[str, Any] | None = None,
    seasonal_stress_test: bool = False,
) -> Tuple[float, ObjectiveBreakdown]:
    """Compatibility wrapper.

    New code should build a cache once (build_objective_cache) and call
    objective_value_from_cache repeatedly.
    """
    cache = build_objective_cache(patients, anchors, days_per_month=days_per_month)
    val, bd = objective_value_from_cache(
        cache,
        targets,
        weights,
        params,
        days_per_month=days_per_month,
        compute_breakdown=True,
        compute_d80_date=True,
        seasonality=seasonality,
        seasonal_stress_test=seasonal_stress_test,
    )
    assert bd is not None
    return float(val), bd