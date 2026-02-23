from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, Tuple, List

import pandas as pd

from regal.model.patients import build_patients
from regal.calibration.optimizers import multistart_calibrate, calibrate
from regal.calibration.results import result_to_row
from regal.model.invert_curve import modeled_date_errors_months
from regal.model.hr import compute_hr_metrics
from regal.model.survival_floor import (
    bg_cumhaz_for_patients_to_anchor,
    mu_bg_month_from_avg_age,
    SEASON_AMP_DEFAULT,
    SEASON_PEAK_MONTH_DEFAULT,
    DT_MONTH_DEFAULT,
)


@dataclass(frozen=True)
class SweepConfig:
    multistart: bool = True
    n_starts: int = 20
    seed: int = 123
    method: str = "L-BFGS-B"
    maxiter: int = 2000
    sampling: str = "random"


def run_deaths66_sweep(
    base_inputs,
    deaths66_values: List[float],
    weights: Dict[str, float],
    bounds: Dict[str, Tuple[float, float]],
    x0: Dict[str, float],
    cfg: SweepConfig = SweepConfig(),
    top_k: int = 1,
    seasonal_stress_test: bool = False,
    seasonality: Dict[str, Any] | None = None,
    avg_age: float = 65.0,
) -> pd.DataFrame:
    """
    For each candidate Deaths@66 value, calibrate (possibly with multistart)
    and return a DataFrame with one row per basin/minimum.

    The calibration objective (objective_sse) internally uses a unified
    calendar-time death-curve engine for:
      - event counts at out / event60 / event72
      - D80 date
    and enforces a one-sided D80-after-today constraint via the
    'd80_future' weight in the 'weights' dict (if provided).

    avg_age:
      Used to parameterize the actuarial background mortality floor by setting
      the background hazard used to precompute bg_cumhaz_* columns on the patient
      table (used by the objective at the anchor dates).
    """
    patients = build_patients(base_inputs.N, base_inputs.milestones)

    anchors = {
        "out_cutoff": base_inputs.out_cutoff,
        "event60_date": base_inputs.event60_date,
        "event72_date": base_inputs.event72_date,
    }

    # Seasonality parameters (defaults)
    pars = dict(seasonality or {})
    pars.setdefault("amp", SEASON_AMP_DEFAULT)
    pars.setdefault("peak_month", SEASON_PEAK_MONTH_DEFAULT)
    pars.setdefault("dt_month", DT_MONTH_DEFAULT)

    # Age-parameterized base background hazard (1/month)
    mu_base_month = float(mu_bg_month_from_avg_age(float(avg_age)))

    # Precompute seasonal background cumulative hazard per patient to each anchor
    patients = patients.copy()
    patients["bg_cumhaz_out"] = bg_cumhaz_for_patients_to_anchor(
        patients["rand_date"],
        anchors["out_cutoff"],
        mu_base_month=mu_base_month,
        amp=float(pars["amp"]),
        peak_month=int(pars["peak_month"]),
        dt_month=float(pars["dt_month"]),
    )
    patients["bg_cumhaz_event60"] = bg_cumhaz_for_patients_to_anchor(
        patients["rand_date"],
        anchors["event60_date"],
        mu_base_month=mu_base_month,
        amp=float(pars["amp"]),
        peak_month=int(pars["peak_month"]),
        dt_month=float(pars["dt_month"]),
    )
    patients["bg_cumhaz_event72"] = bg_cumhaz_for_patients_to_anchor(
        patients["rand_date"],
        anchors["event72_date"],
        mu_base_month=mu_base_month,
        amp=float(pars["amp"]),
        peak_month=int(pars["peak_month"]),
        dt_month=float(pars["dt_month"]),
    )

    # Fixed real-world constants
    p_nr = float(getattr(base_inputs, "p_nr", 0.0))
    tau = float(getattr(base_inputs, "tau", 6.0))
    theta = float(getattr(base_inputs, "theta", 0.65))

    rows: List[Dict[str, Any]] = []

    for d66 in deaths66_values:
        targets = {
            "out": float(d66),
            "event60": float(base_inputs.event60_target),
            "event72": float(base_inputs.event72_target),
        }

        # run_meta is persisted to each output row via result_to_row()
        run_meta = {
            "deaths_at_66": float(d66),
            "avg_age": float(avg_age),
            "mu_bg_month": float(mu_base_month),
        }

        # --- calibration results ---
        if cfg.multistart:
            res_out = multistart_calibrate(
                patients,
                anchors,
                targets,
                weights,
                bounds=bounds,
                n_starts=int(cfg.n_starts),
                seed=int(cfg.seed),
                method=str(cfg.method),
                maxiter=int(cfg.maxiter),
                sampling=str(cfg.sampling),
                return_all=False,
                top_k=int(top_k),
                seasonality=pars,
                seasonal_stress_test=bool(seasonal_stress_test),
            )
            results = res_out if isinstance(res_out, list) else [res_out]
        else:
            res_one = calibrate(
                patients,
                anchors,
                targets,
                weights,
                x0=x0,
                bounds=bounds,
                method=str(cfg.method),
                maxiter=int(cfg.maxiter),
                seasonality=pars,
                seasonal_stress_test=bool(seasonal_stress_test),
            )
            results = [res_one]

        # --- build output rows for each basin/minimum ---
        for basin_rank, res in enumerate(results):
            row = result_to_row(run_meta, res)
            row["basin_rank"] = int(basin_rank)

            # HR metrics (calendar-aware hazard model)
            hr = compute_hr_metrics(
                kB=row["kB"],
                kR=row["kR"],
                mB=row["mB"],
                mR=row["mR"],
                p_nr=p_nr,
                tau=tau,
                theta=theta,
                rand_dates=patients["rand_date"],
                seasonality=pars,
                seasonal_stress_test=bool(seasonal_stress_test),
            )
            row.update(hr)

            # Modeled date errors + D80 (for reporting)
            errs = modeled_date_errors_months(
                patients=patients,
                kB=row["kB"],
                kR=row["kR"],
                mB=row["mB"],
                mR=row["mR"],
                anchors=anchors,
                targets=targets,
                seasonality=pars,
                seasonal_stress_test=bool(seasonal_stress_test),
            )
            row["error_months_sumabs"] = float(errs["error_months_sumabs"])
            row["date_80"] = errs.get("d80_date_iso", "")

            rows.append(row)

    return pd.DataFrame(rows)