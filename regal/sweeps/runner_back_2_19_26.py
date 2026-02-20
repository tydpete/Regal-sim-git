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
    # Optional D80 constraints for calibration
    d80_min_date: Any | None = None,
    d80_target_date: Any | None = None,
    d80_future_weight: float = 0.0,
    d80_target_weight: float = 0.0,
) -> pd.DataFrame:
    """
    Run a sweep over Deaths@66 targets.

    D80 handling:
      * D80 is now computed inside the calibration layer using a calendar-aware
        model that respects accrual and the background hazard.
      * If d80_* parameters are provided, they are passed down into calibration
        as soft constraints (penalties) that influence which minima are selected.
    """
    # Build patients with accrual / rand_dates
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

    # Precompute seasonal background cumulative hazard per patient to each anchor
    patients = patients.copy()
    patients["bg_cumhaz_out"] = bg_cumhaz_for_patients_to_anchor(
        patients["rand_date"], anchors["out_cutoff"],
        amp=float(pars["amp"]), peak_month=int(pars["peak_month"]), dt_month=float(pars["dt_month"])
    )
    patients["bg_cumhaz_event60"] = bg_cumhaz_for_patients_to_anchor(
        patients["rand_date"], anchors["event60_date"],
        amp=float(pars["amp"]), peak_month=int(pars["peak_month"]), dt_month=float(pars["dt_month"])
    )
    patients["bg_cumhaz_event72"] = bg_cumhaz_for_patients_to_anchor(
        patients["rand_date"], anchors["event72_date"],
        amp=float(pars["amp"]), peak_month=int(pars["peak_month"]), dt_month=float(pars["dt_month"])
    )

    # Pull constants (non-editable real-world values)
    N_total = float(getattr(base_inputs, "N", len(patients)))
    p_nr = float(getattr(base_inputs, "p_nr", 0.0))
    tau = float(getattr(base_inputs, "tau", 6.0))
    theta = float(getattr(base_inputs, "theta", 0.65))

    # D80 configuration passed into calibration
    max_anchor_date = max(anchors.values())
    d80_config: Dict[str, Any] = {
        "N_total": N_total,
        "frac_bat": 0.5,  # fixed BAT fraction
        "p_nr": p_nr,
        "max_anchor_date": max_anchor_date,
        "d80_min_date": d80_min_date,
        "d80_target_date": d80_target_date,
        "w_future": float(d80_future_weight),
        "w_target": float(d80_target_weight),
    }

    rows: List[Dict[str, Any]] = []

    for d66 in deaths66_values:
        targets = {
            "out": float(d66),
            "event60": float(base_inputs.event60_target),
            "event72": float(base_inputs.event72_target),
        }
        run_meta = {"deaths_at_66": float(d66)}

        # --- calibration results ---
        if cfg.multistart:
            res_out = multistart_calibrate(
                patients, anchors, targets, weights,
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
                d80_config=d80_config,
            )
            results = res_out if isinstance(res_out, list) else [res_out]
        else:
            res_one = calibrate(
                patients, anchors, targets, weights,
                x0=x0, bounds=bounds,
                method=str(cfg.method),
                maxiter=int(cfg.maxiter),
                seasonality=pars,
                seasonal_stress_test=bool(seasonal_stress_test),
                d80_config=d80_config,
            )
            results = [res_one]

        # --- build output rows for each basin/minimum ---
        for basin_rank, res in enumerate(results):
            # matches result_to_row(run_meta, calib) signature
            row = result_to_row(run_meta, res)

            # add basin rank here (0 = best)
            row["basin_rank"] = int(basin_rank)

            # HR metrics (calendar-aware when rand_dates provided)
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

            # modeled-date errors (still uses invert_curve.py machinery
            # for anchor residual diagnostics)
            errs = modeled_date_errors_months(
                patients=patients,
                kB=row["kB"],
                kR=row["kR"],
                mB=row["mB"],
                mR=row["mR"],
                anchors=anchors,
                targets=targets,
            )
            row["error_months_sumabs"] = float(errs["error_months_sumabs"])

            # D80 date now comes from calibration's calendar-aware engine
            d80_date = getattr(res, "d80_date", None)
            if d80_date is not None:
                d80_ts = pd.to_datetime(d80_date)
                row["date_80"] = d80_ts.isoformat()
                row["d80_date_iso"] = d80_ts.isoformat()
            else:
                row["date_80"] = ""
                row["d80_date_iso"] = ""

            # Also expose augmented objective if present
            if getattr(res, "d80_objective", None) is not None:
                row["objective_aug"] = float(res.d80_objective)

            rows.append(row)

    return pd.DataFrame(rows)
