from __future__ import annotations

import numpy as np
import pandas as pd

from regal.model.survival import DAYS_PER_MONTH
from regal.model.seasonality import seasonal_factor_for_dates

# ---------------------------------------------------------------------
# Baseline background hazard (1/month).
# ---------------------------------------------------------------------
MU_BG_MONTH = 0.0006528842140489997

# Default seasonality parameters (tunable, but keep stable defaults)
SEASON_AMP_DEFAULT = 0.15       # ±15% swing
SEASON_PEAK_MONTH_DEFAULT = 1   # January peak
DT_MONTH_DEFAULT = 0.25


# ---------------------------------------------------------------------
# Age → background hazard lookup (SOA 2012 IAM Basic, ANB), ages 45..80
# ---------------------------------------------------------------------
# Values are annual qx (probability of death within 1 year).
# Unisex qx = (male + female) / 2.
# Convert to constant hazard per month:
#   mu_month = -ln(1 - qx) / 12
#
# NOTE: If you later want a different table (select/ultimate, smoker status, etc.),
# replace these dicts and keep mu_bg_month_from_avg_age() unchanged.

SOA_2012_IAM_BASIC_QX_MALE_45_80: dict[int, float] = {
    45: 0.001355,
    46: 0.001464,
    47: 0.001615,
    48: 0.001808,
    49: 0.002032,
    50: 0.002285,
    51: 0.002557,
    52: 0.002828,
    53: 0.003088,
    54: 0.003345,
    55: 0.003616,
    56: 0.003922,
    57: 0.004272,
    58: 0.004681,
    59: 0.005146,
    60: 0.005662,
    61: 0.006237,
    62: 0.006854,
    63: 0.00751,
    64: 0.00822,
    65: 0.009007,
    66: 0.009497,
    67: 0.010085,
    68: 0.010787,
    69: 0.011625,
    70: 0.012619,
    71: 0.013798,
    72: 0.015195,
    73: 0.016834,
    74: 0.018733,
    75: 0.020905,
    76: 0.023367,
    77: 0.026155,
    78: 0.029306,
    79: 0.032858,
    80: 0.036927,
}

SOA_2012_IAM_BASIC_QX_FEMALE_45_80: dict[int, float] = {
    45: 0.000866,
    46: 0.000917,
    47: 0.000983,
    48: 0.001072,
    49: 0.001168,
    50: 0.00129,
    51: 0.001453,
    52: 0.001622,
    53: 0.001792,
    54: 0.001972,
    55: 0.002166,
    56: 0.002393,
    57: 0.002666,
    58: 0.003,
    59: 0.003393,
    60: 0.003844,
    61: 0.004352,
    62: 0.004899,
    63: 0.005482,
    64: 0.006118,
    65: 0.006829,
    66: 0.007279,
    67: 0.007821,
    68: 0.008475,
    69: 0.009234,
    70: 0.010083,
    71: 0.011011,
    72: 0.01203,
    73: 0.013154,
    74: 0.014415,
    75: 0.015869,
    76: 0.017555,
    77: 0.0195,
    78: 0.021758,
    79: 0.024412,
    80: 0.027579,
}


def mu_bg_month_from_avg_age(avg_age: float, *, clip_min: int = 45, clip_max: int = 80) -> float:
    """Return constant background hazard (1/month) derived from average age.

    avg_age -> nearest int -> clipped to [clip_min, clip_max]
    unisex qx -> mu_month = -ln(1-qx)/12

    Falls back to MU_BG_MONTH if lookup fails.
    """
    try:
        age_int = int(round(float(avg_age)))
    except Exception:
        age_int = 65

    age_int = max(int(clip_min), min(int(clip_max), age_int))

    qx_m = SOA_2012_IAM_BASIC_QX_MALE_45_80.get(age_int)
    qx_f = SOA_2012_IAM_BASIC_QX_FEMALE_45_80.get(age_int)
    if qx_m is None or qx_f is None:
        return float(MU_BG_MONTH)

    qx = 0.5 * (float(qx_m) + float(qx_f))
    qx = min(max(qx, 0.0), 0.999999)
    return float(-np.log(1.0 - qx) / 12.0)


# ---------------------------------------------------------------------
# Backwards compatibility
# ---------------------------------------------------------------------
def floored_weibull_cdf(
    fu_months: np.ndarray,
    lam: float,
    k: float,
    mu_bg_month: float = MU_BG_MONTH,
) -> np.ndarray:
    """
    Legacy API used by older parts of the codebase (e.g., invert_curve.py).

    Interprets "floored" as: model cumulative hazard + constant background hazard.
        S = exp(-(t/lam)^k - mu_bg_month*t)
        CDF = 1 - S
    """
    return additive_weibull_cdf_with_bg(
        fu_months=np.asarray(fu_months, dtype=float),
        lam=float(lam),
        k=float(k),
        bg_cumhaz=None,
        mu_const_month=float(mu_bg_month),
    )


# ---------------------------------------------------------------------
# Seasonal background hazard helpers
# ---------------------------------------------------------------------
def bg_cumhaz_for_patients_to_anchor(
    rand_dates: pd.Series,
    anchor_dt,
    mu_base_month: float = MU_BG_MONTH,
    amp: float = SEASON_AMP_DEFAULT,
    peak_month: int = SEASON_PEAK_MONTH_DEFAULT,
    dt_month: float = DT_MONTH_DEFAULT,
) -> np.ndarray:
    """
    Precompute cumulative background hazard ∫ mu_bg(calendar) dt for each patient
    from rand_date to anchor_dt.

    Returns vector length N (patients), units = dimensionless cumulative hazard.
    """
    rd = pd.to_datetime(rand_dates)
    anchor = pd.Timestamp(anchor_dt)

    fu_months = np.maximum(
        0.0,
        (anchor.toordinal() - rd.map(pd.Timestamp.toordinal).to_numpy(dtype=float)) / DAYS_PER_MONTH,
    )

    max_fu = float(np.max(fu_months)) if fu_months.size else 0.0
    if max_fu <= 0.0:
        return np.zeros_like(fu_months, dtype=float)

    dt = float(dt_month)
    grid = np.arange(0.0, max_fu + 1e-12, dt, dtype=float)

    # midpoint rule
    mid = (grid[:-1] + grid[1:]) * 0.5

    out = np.zeros(len(rd), dtype=float)

    for i in range(len(rd)):
        fu = float(fu_months[i])
        if fu <= 0.0:
            out[i] = 0.0
            continue

        mask = mid <= fu
        if not np.any(mask):
            # very tiny followup: approximate constant background
            out[i] = float(mu_base_month) * fu
            continue

        days = mid[mask] * DAYS_PER_MONTH
        dates = pd.DatetimeIndex(rd.iloc[i] + pd.to_timedelta(days, unit="D"))

        f = seasonal_factor_for_dates(dates, amp=float(amp), peak_month=int(peak_month))
        mu = float(mu_base_month) * f

        out[i] = float(np.sum(mu * dt))

        # tail correction from last edge to fu
        last_edge = float(grid[1:][mask][-1])
        if fu > last_edge:
            end_date = pd.DatetimeIndex([rd.iloc[i] + pd.to_timedelta(fu * DAYS_PER_MONTH, unit="D")])
            fend = float(seasonal_factor_for_dates(end_date, amp=float(amp), peak_month=int(peak_month))[0])
            out[i] += float(mu_base_month) * fend * (fu - last_edge)

    return out


# ---------------------------------------------------------------------
# Core CDF utilities used in calibration/objective
# ---------------------------------------------------------------------
def additive_weibull_cdf_with_bg(
    fu_months: np.ndarray,
    lam: float,
    k: float,
    bg_cumhaz: np.ndarray | None = None,
    mu_const_month: float = MU_BG_MONTH,
) -> np.ndarray:
    """
    CDF for: Weibull model hazard + additive background hazard.

    If bg_cumhaz is provided:
        S = exp(-(t/lam)^k - bg_cumhaz)

    Else:
        S = exp(-(t/lam)^k - mu_const_month * t)
    """
    t = np.asarray(fu_months, dtype=float)
    t = np.maximum(0.0, t)

    lam = max(float(lam), 1e-12)
    k = max(float(k), 1e-12)

    H_model = (t / lam) ** k

    if bg_cumhaz is None:
        H_bg = float(mu_const_month) * t
    else:
        H_bg = np.asarray(bg_cumhaz, dtype=float)
        if H_bg.shape != t.shape:
            raise ValueError("bg_cumhaz must have same shape as fu_months")

    S = np.exp(-(H_model + H_bg))
    return 1.0 - S


def cdf_weibull_with_seasonal_total_scaling(
    rand_dates: pd.Series,
    fu_months: np.ndarray,
    lam: float,
    k: float,
    mu_base_month: float = MU_BG_MONTH,
    amp: float = SEASON_AMP_DEFAULT,
    peak_month: int = SEASON_PEAK_MONTH_DEFAULT,
    dt_month: float = DT_MONTH_DEFAULT,
) -> np.ndarray:
    """
    Exploratory stress test:
      total hazard h_total(t) = (h_model(t) + mu_base) * f(calendar)
      where f is mean-1 by construction (sinusoid).

    Numerical integration per patient.
    """
    rd = pd.to_datetime(rand_dates).reset_index(drop=True)
    fu = np.maximum(0.0, np.asarray(fu_months, dtype=float))

    lam = max(float(lam), 1e-12)
    k = max(float(k), 1e-12)

    dt = float(dt_month)

    out = np.zeros_like(fu, dtype=float)

    max_fu = float(np.max(fu)) if fu.size else 0.0
    if max_fu <= 0.0:
        return out

    grid = np.arange(0.0, max_fu + 1e-12, dt, dtype=float)
    mid = (grid[:-1] + grid[1:]) * 0.5

    eps = 1e-9
    mid_safe = np.maximum(mid, eps)

    # Weibull hazard at midpoints
    h_model_mid = (k / lam) * (mid_safe / lam) ** (k - 1.0)

    for i in range(len(rd)):
        T = float(fu[i])
        if T <= 0.0:
            out[i] = 0.0
            continue

        mask = mid <= T
        if not np.any(mask):
            # tiny followup: approximate hazard at T
            dateT = pd.DatetimeIndex([rd.iloc[i] + pd.to_timedelta(T * DAYS_PER_MONTH, unit="D")])
            fT = float(seasonal_factor_for_dates(dateT, amp=float(amp), peak_month=int(peak_month))[0])
            hT = ((k / lam) * (max(T, eps) / lam) ** (k - 1.0) + float(mu_base_month)) * fT
            H = hT * T
            out[i] = 1.0 - float(np.exp(-H))
            continue

        days = mid[mask] * DAYS_PER_MONTH
        dates = pd.DatetimeIndex(rd.iloc[i] + pd.to_timedelta(days, unit="D"))
        f = seasonal_factor_for_dates(dates, amp=float(amp), peak_month=int(peak_month))

        h_tot = (h_model_mid[mask] + float(mu_base_month)) * f
        H = float(np.sum(h_tot * dt))

        # tail correction
        last_edge = float(grid[1:][mask][-1])
        if T > last_edge:
            dateT = pd.DatetimeIndex([rd.iloc[i] + pd.to_timedelta(T * DAYS_PER_MONTH, unit="D")])
            fT = float(seasonal_factor_for_dates(dateT, amp=float(amp), peak_month=int(peak_month))[0])
            hT = ((k / lam) * (max(T, eps) / lam) ** (k - 1.0) + float(mu_base_month)) * fT
            H += float(hT) * (T - last_edge)

        out[i] = 1.0 - float(np.exp(-H))

    return out