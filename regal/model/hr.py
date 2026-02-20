from __future__ import annotations

import numpy as np
import pandas as pd

from regal.model.survival import lambda_from_median
from regal.model.survival_floor import MU_BG_MONTH, SEASON_AMP_DEFAULT, SEASON_PEAK_MONTH_DEFAULT, DT_MONTH_DEFAULT
from regal.model.seasonality import seasonal_factor_for_dates
from regal.model.survival import DAYS_PER_MONTH


def _mu_profile_over_t(
    rand_dates: pd.Series,
    t: np.ndarray,
    mu_base: float,
    amp: float,
    peak_month: int,
) -> np.ndarray:
    """
    Cohort-average seasonal background hazard profile mu(t) over follow-up time t (months),
    computed from calendar dates rand_date + t.
    """
    rd = pd.to_datetime(rand_dates).reset_index(drop=True)
    if len(rd) == 0:
        return np.full_like(t, float(mu_base), dtype=float)

    mu_t = np.zeros_like(t, dtype=float)
    for j, tj in enumerate(t):
        dates = pd.DatetimeIndex(rd + pd.to_timedelta(float(tj) * DAYS_PER_MONTH, unit="D"))
        f = seasonal_factor_for_dates(dates, amp=float(amp), peak_month=int(peak_month))
        mu_t[j] = float(mu_base) * float(np.mean(f))
    return mu_t


def compute_hr_metrics(
    kB: float, kR: float, mB: float, mR: float,
    p_nr: float, tau: float, theta: float,
    t_max: float = 60.0, dt: float = 0.25,
    rand_dates: pd.Series | None = None,
    seasonality: dict | None = None,
    seasonal_stress_test: bool = False,
) -> dict:
    t = np.arange(0.0, t_max + 1e-12, float(dt))

    eps = 1e-9
    t_safe = np.maximum(t, eps)

    lamB = lambda_from_median(mB, kB)
    lamR = lambda_from_median(mR, kR)

    pars = dict(seasonality or {})
    amp = float(pars.get("amp", SEASON_AMP_DEFAULT))
    peak_month = int(pars.get("peak_month", SEASON_PEAK_MONTH_DEFAULT))

    # Calendar-aware mu(t)
    if rand_dates is None:
        mu_t = np.full_like(t, float(MU_BG_MONTH), dtype=float)
        f_t = np.ones_like(t, dtype=float)
    else:
        mu_t = _mu_profile_over_t(rand_dates, t, mu_base=float(MU_BG_MONTH), amp=amp, peak_month=peak_month)
        # stress-test multiplier is the ratio mu_t / mu_base
        f_t = np.where(float(MU_BG_MONTH) > 0, mu_t / float(MU_BG_MONTH), 1.0)

    # cumulative background hazard ∫ mu(t) dt
    mu_mid = (mu_t[:-1] + mu_t[1:]) * 0.5
    H_bg = np.concatenate([[0.0], np.cumsum(mu_mid * float(dt))])

    # -------------------------
    # BAT model part
    H_B_model = (t_safe / lamB) ** kB
    hB_weib = (kB / lamB) * (t_safe / lamB) ** (kB - 1.0)
    hB_weib = np.where(t == 0.0, 0.0, hB_weib)

    # -------------------------
    # RESP delayed effect model part
    H0_R_t = (t_safe / lamR) ** kR
    tau_safe = max(float(tau), eps)
    H0_R_tau = (tau_safe / lamR) ** kR

    H_R_model = np.where(
        t <= tau,
        H0_R_t,
        H0_R_tau + float(theta) * (H0_R_t - H0_R_tau)
    )

    hR_weib = (kR / lamR) * (t_safe / lamR) ** (kR - 1.0)
    hR_weib = np.where(t == 0.0, 0.0, hR_weib)
    h_R_model = hR_weib * np.where(t <= tau, 1.0, float(theta))

    if not seasonal_stress_test:
        # Background-only seasonal: h_total = h_model + mu(t)
        h_B = hB_weib + mu_t
        h_R = h_R_model + mu_t

        S_B = np.exp(-(H_B_model + H_bg))
        S_R = np.exp(-(H_R_model + H_bg))
    else:
        # Stress test: scale total hazard by seasonal ratio f(t)
        # h_total = (h_model + mu_base) * f(t)
        mu0 = float(MU_BG_MONTH)
        h_B = (hB_weib + mu0) * f_t
        h_R = (h_R_model + mu0) * f_t

        # integrate total hazard numerically
        hB_mid = (h_B[:-1] + h_B[1:]) * 0.5
        hR_mid = (h_R[:-1] + h_R[1:]) * 0.5
        H_B = np.concatenate([[0.0], np.cumsum(hB_mid * float(dt))])
        H_R = np.concatenate([[0.0], np.cumsum(hR_mid * float(dt))])

        S_B = np.exp(-H_B)
        S_R = np.exp(-H_R)

    # mixture GPS
    S_G = float(p_nr) * S_B + (1.0 - float(p_nr)) * S_R

    h_G = np.where(
        S_G == 0.0,
        0.0,
        (float(p_nr) * S_B * h_B + (1.0 - float(p_nr)) * S_R * h_R) / S_G
    )

    f_B = S_B * h_B
    f_G = S_G * h_G

    HR_t = np.where(h_B <= 0.0, 0.0, h_G / h_B)
    lnHR = np.where(HR_t <= 0.0, 0.0, np.log(HR_t))

    p_hat = np.where((S_G + S_B) == 0.0, 0.0, S_G / (S_G + S_B))
    V = p_hat * (1.0 - p_hat)
    G_pooled = (S_B + S_G) / 2.0
    f_pooled = f_B + f_G

    w_LR = V * f_pooled
    w_FH01 = w_LR * (1.0 - G_pooled)
    w_FH02 = w_LR * (1.0 - G_pooled) ** 2

    def eff_hr(T: float, w: np.ndarray) -> float:
        mask = t <= T
        denom = float(np.sum(w[mask]))
        if denom <= 0.0:
            return float("nan")
        return float(np.exp(np.sum(w[mask] * lnHR[mask]) / denom))

    windows = [24.0, 30.0, 36.0]
    weights_map = {"LR": w_LR, "FH01": w_FH01, "FH02": w_FH02}

    hr_vals = {}
    for T in windows:
        for name, w in weights_map.items():
            hr_vals[f"hr_{name}_{int(T)}"] = eff_hr(T, w)

    hr_vals["max_hr"] = float(np.nanmax(list(hr_vals.values())))
    return hr_vals
