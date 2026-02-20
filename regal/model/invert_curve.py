from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd

from regal.model.survival import lambda_from_median, DAYS_PER_MONTH
from regal.model.survival_floor import (
    floored_weibull_cdf,
    cdf_weibull_with_seasonal_total_scaling,
)

# ---------------------------------------------------------------------
# Core calendar-time death curve engine
# ---------------------------------------------------------------------


def _ordinal(dt) -> float:
    return float(pd.Timestamp(dt).toordinal())


def expected_deaths_by_date(
    patients: pd.DataFrame,
    date_grid: List[datetime],
    kB: float,
    kR: float,
    mB: float,
    mR: float,
    days_per_month: float = DAYS_PER_MONTH,
    seasonality: Dict[str, Any] | None = None,
    seasonal_stress_test: bool = False,
) -> np.ndarray:
    """
    Expected cumulative deaths at each date in ``date_grid``.

    This is the canonical engine used by BOTH:

      * the calibration objective (via calendar_death_curve), and
      * the date-inversion helper (modeled_date_errors_months).

    It applies a two-arm Weibull model with a hard hazard floor:

      * If ``seasonal_stress_test=False``:
          - CDF is computed via ``floored_weibull_cdf(fu_months, lam, k)``
            for each arm (BAT vs GPS).
      * If ``seasonal_stress_test=True``:
          - total hazard is scaled by a sinusoidal calendar-time factor via
            ``cdf_weibull_with_seasonal_total_scaling`` (exploratory stress test).

    Parameters
    ----------
    patients : DataFrame
        Must contain columns:
          * ``rand_date`` : patient randomization datetime
          * ``arm``       : "BAT" or "GPS" (or similar two-arm labels)
    date_grid : list[datetime]
        Monotonically increasing list of calendar dates.
    kB, kR, mB, mR : float
        Shape/median parameters for BAT (B) and GPS (R) arms.
    days_per_month : float
        Calendar days per month used for follow-up conversion.
    seasonality : dict, optional
        Optional dict with keys amp, peak_month, dt_month for stress test.
    seasonal_stress_test : bool
        If True, use the exploratory seasonal hazard scaling.

    Returns
    -------
    np.ndarray
        Cumulative expected deaths at each date in ``date_grid``.
    """
    rand_ord = patients["rand_date"].map(pd.Timestamp.toordinal).to_numpy(dtype=float)
    arms = patients["arm"].to_numpy()

    lamB = lambda_from_median(mB, kB)
    lamR = lambda_from_median(mR, kR)

    out = np.zeros(len(date_grid), dtype=float)

    if seasonal_stress_test:
        pars = seasonality or {}
        amp = float(pars.get("amp", 0.15))
        peak_month = int(pars.get("peak_month", 1))
        dt_month = float(pars.get("dt_month", 0.25))

        rand_dates = patients["rand_date"]
        for i, d in enumerate(date_grid):
            a_ord = _ordinal(d)
            fu = np.maximum(0.0, (a_ord - rand_ord) / float(days_per_month))

            p_bat = cdf_weibull_with_seasonal_total_scaling(
                rand_dates,
                fu,
                lam=lamB,
                k=kB,
                amp=amp,
                peak_month=peak_month,
                dt_month=dt_month,
            )
            p_gps = cdf_weibull_with_seasonal_total_scaling(
                rand_dates,
                fu,
                lam=lamR,
                k=kR,
                amp=amp,
                peak_month=peak_month,
                dt_month=dt_month,
            )

            p = np.where(arms == "BAT", p_bat, p_gps)
            out[i] = float(np.sum(p))
    else:
        for i, d in enumerate(date_grid):
            a_ord = _ordinal(d)
            fu = np.maximum(0.0, (a_ord - rand_ord) / float(days_per_month))

            p = np.where(
                arms == "BAT",
                floored_weibull_cdf(fu, lamB, kB),
                floored_weibull_cdf(fu, lamR, kR),
            )
            out[i] = float(np.sum(p))

    # Numerical safety: enforce monotone non-decreasing curve
    out = np.maximum.accumulate(out)
    return out


def invert_date_for_target(
    date_grid: List[datetime],
    deaths_curve: np.ndarray,
    target: float,
) -> datetime:
    """Linear interpolation on monotone curve to find date when curve hits ``target`` deaths."""
    y = deaths_curve
    if target <= y[0]:
        return date_grid[0]
    if target >= y[-1]:
        return date_grid[-1]

    idx = int(np.searchsorted(y, target, side="left"))
    if idx <= 0:
        return date_grid[0]

    y0, y1 = y[idx - 1], y[idx]
    d0, d1 = date_grid[idx - 1], date_grid[idx]
    if y1 == y0:
        return d1

    frac = (target - y0) / (y1 - y0)
    delta_days = (d1 - d0).days
    return d0 + timedelta(days=float(frac) * float(delta_days))


def _build_daily_grid(grid_start: datetime, grid_end: datetime) -> List[datetime]:
    date_grid: List[datetime] = []
    d = grid_start.date()
    end = grid_end.date()
    while d <= end:
        date_grid.append(datetime(d.year, d.month, d.day))
        d = d + timedelta(days=1)
    return date_grid


def calendar_death_curve(
    patients: pd.DataFrame,
    anchors: Dict[str, Any],
    kB: float,
    kR: float,
    mB: float,
    mR: float,
    *,
    days_per_month: float = DAYS_PER_MONTH,
    seasonality: Dict[str, Any] | None = None,
    seasonal_stress_test: bool = False,
    target80: float = 80.0,
    max_extend_years: int = 10,
) -> Tuple[List[datetime], np.ndarray]:
    """Build a calendar-time cumulative death curve for the trial.

    This is the single canonical engine used by BOTH:

      * the calibration objective (for counts + D80), and
      * modeled_date_errors_months (for reporting date residuals and D80).

    It:

      1. Starts the grid at the earliest randomization date.
      2. Ends the grid at (latest anchor + 365 days).
      3. Extends by full years until the curve reaches ``target80`` deaths,
         or until ``max_extend_years`` is exceeded (safety cap).
    """
    # Start grid at earliest randomization date
    min_rand = pd.to_datetime(patients["rand_date"]).min().to_pydatetime()

    latest_anchor = max(
        pd.Timestamp(anchors["out_cutoff"]),
        pd.Timestamp(anchors["event60_date"]),
        pd.Timestamp(anchors["event72_date"]),
    ).to_pydatetime()

    grid_start = min_rand
    grid_end = latest_anchor + timedelta(days=365)

    # Build initial grid and curve
    date_grid = _build_daily_grid(grid_start, grid_end)
    curve = expected_deaths_by_date(
        patients,
        date_grid,
        kB=kB,
        kR=kR,
        mB=mB,
        mR=mR,
        days_per_month=days_per_month,
        seasonality=seasonality,
        seasonal_stress_test=seasonal_stress_test,
    )

    # Ensure we can meaningfully invert D80; extend until reaching target80 (or safety cap)
    years_span = (grid_end - grid_start).days / 365.0
    while curve[-1] < float(target80) and years_span < float(max_extend_years):
        grid_end = grid_end + timedelta(days=365)
        date_grid = _build_daily_grid(grid_start, grid_end)
        curve = expected_deaths_by_date(
            patients,
            date_grid,
            kB=kB,
            kR=kR,
            mB=mB,
            mR=mR,
            days_per_month=days_per_month,
            seasonality=seasonality,
            seasonal_stress_test=seasonal_stress_test,
        )
        years_span = (grid_end - grid_start).days / 365.0

    return date_grid, curve


def modeled_date_errors_months(
    patients: pd.DataFrame,
    kB: float,
    kR: float,
    mB: float,
    mR: float,
    anchors: Dict[str, Any],
    targets: Dict[str, float],
    grid_start: datetime | None = None,
    grid_end: datetime | None = None,
    days_per_month: float = DAYS_PER_MONTH,
    seasonality: Dict[str, Any] | None = None,
    seasonal_stress_test: bool = False,
) -> Dict[str, Any]:
    """Return modeled dates for each target and month-errors vs anchor dates.

    IMPORTANT:
      * Uses the same calendar-time death curve as the objective.
      * D80 cannot be earlier than Event72 if modeled deaths at Event72 < 80.

    This is used for reporting (tables, D80 scatter, etc.), not for fitting.
    The calibration objective itself works on event-count residuals at the
    anchor dates, plus an optional D80-after-today penalty.
    """
    # Build the canonical calendar death curve
    date_grid, curve = calendar_death_curve(
        patients,
        anchors,
        kB=kB,
        kR=kR,
        mB=mB,
        mR=mR,
        days_per_month=days_per_month,
        seasonality=seasonality,
        seasonal_stress_test=seasonal_stress_test,
    )

    # Invert dates for the TARGETED death counts (targets out/event60/event72)
    d_out = invert_date_for_target(date_grid, curve, float(targets["out"]))
    d60 = invert_date_for_target(date_grid, curve, float(targets["event60"]))
    d72 = invert_date_for_target(date_grid, curve, float(targets["event72"]))

    # D80: if never reached by cap, return None-like strings
    target80 = 80.0
    d80_reached = curve[-1] >= target80
    d80 = invert_date_for_target(date_grid, curve, target80) if d80_reached else None

    def months_err(d_model, d_actual):
        return (pd.Timestamp(d_model) - pd.Timestamp(d_actual)).days / float(days_per_month)

    e_out = months_err(d_out, anchors["out_cutoff"])
    e60 = months_err(d60, anchors["event60_date"])
    e72 = months_err(d72, anchors["event72_date"])

    # Format D80 outputs
    if d80 is None:
        date_80_fmt = "not reached"
        d80_date_iso = ""
    else:
        date_80_fmt = d80.strftime("%m-%d-%y")
        d80_date_iso = d80.date().isoformat()

    return {
        "model_date_out": str(pd.Timestamp(d_out).date()),
        "model_date_60": str(pd.Timestamp(d60).date()),
        "model_date_72": str(pd.Timestamp(d72).date()),
        "err_months_out": float(e_out),
        "err_months_60": float(e60),
        "err_months_72": float(e72),
        "error_months_sumabs": float(abs(e_out) + abs(e60) + abs(e72)),
        "date_80_fmt": date_80_fmt,
        "d80_date_iso": d80_date_iso,
    }