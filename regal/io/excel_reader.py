from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Any, Tuple, List, Optional
import openpyxl

from .schema import RegalInputs

@dataclass(frozen=True)
class ExcelCellMap:
    # Inputs sheet
    N: str = "B4"
    accrual_start: str = "B6"
    milestone1_date: str = "B12"
    milestone1_cumN: str = "B13"
    milestone2_date: str = "B14"
    milestone2_cumN: str = "B15"
    milestone3_date: str = "B16"
    milestone3_cumN: str = "B17"

    out_cutoff: str = "B7"
    out_target: str = "B8"
    event60_date: str = "B42"
    event60_target: str = "B43"
    event72_date: str = "B44"
    event72_target: str = "B45"

    deaths_at_66: str = "B53"

    # Solver4P sheet (initial guess / bounds)
    x0_kB: str = "B17"
    x0_kR: str = "B18"
    x0_mR: str = "B19"
    x0_mB: str = "B22"

    p_nr: str = "B28"
    tau: str = "B59"
    theta: str = "B65"


    bnd_kB_lo: str = "E18"
    bnd_kB_hi: str = "F18"
    bnd_kR_lo: str = "E19"
    bnd_kR_hi: str = "F19"
    bnd_mR_lo: str = "E20"
    bnd_mR_hi: str = "F20"
    bnd_mB_lo: str = "E21"
    bnd_mB_hi: str = "F21"

def _as_dt(v) -> datetime:
    if isinstance(v, datetime):
        return v
    raise ValueError(f"Expected datetime, got {type(v)}={v!r}")

def load_regal_inputs_from_workbook(path: str, cellmap: ExcelCellMap = ExcelCellMap()) -> RegalInputs:
    wb = openpyxl.load_workbook(path, data_only=True, keep_vba=True)
    ws_in = wb["Inputs"]
    ws_s4 = wb["Solver4P"]

    N = int(ws_in[cellmap.N].value)
    accrual_start = _as_dt(ws_in[cellmap.accrual_start].value)

    milestones: List[Tuple[datetime, float]] = [
        (_as_dt(ws_in[cellmap.milestone1_date].value), float(ws_in[cellmap.milestone1_cumN].value)),
        (_as_dt(ws_in[cellmap.milestone2_date].value), float(ws_in[cellmap.milestone2_cumN].value)),
        (_as_dt(ws_in[cellmap.milestone3_date].value), float(ws_in[cellmap.milestone3_cumN].value)),
    ]

    out_cutoff = _as_dt(ws_in[cellmap.out_cutoff].value)
    out_target = float(ws_in[cellmap.out_target].value)

    event60_date = _as_dt(ws_in[cellmap.event60_date].value)
    event60_target = float(ws_in[cellmap.event60_target].value)

    event72_date = _as_dt(ws_in[cellmap.event72_date].value)
    event72_target = float(ws_in[cellmap.event72_target].value)

    deaths_at_66 = float(ws_in[cellmap.deaths_at_66].value)

    p_nr = float(ws_in[cellmap.p_nr].value)
    tau = float(ws_in[cellmap.tau].value)
    theta = float(ws_in[cellmap.theta].value)


    x0 = {
        "kB": float(ws_s4[cellmap.x0_kB].value),
        "kR": float(ws_s4[cellmap.x0_kR].value),
        "mR": float(ws_s4[cellmap.x0_mR].value),
        "mB": float(ws_s4[cellmap.x0_mB].value),
    }

    bounds = {
        "kB": (float(ws_s4[cellmap.bnd_kB_lo].value), float(ws_s4[cellmap.bnd_kB_hi].value)),
        "kR": (float(ws_s4[cellmap.bnd_kR_lo].value), float(ws_s4[cellmap.bnd_kR_hi].value)),
        "mR": (float(ws_s4[cellmap.bnd_mR_lo].value), float(ws_s4[cellmap.bnd_mR_hi].value)),
        "mB": (float(ws_s4[cellmap.bnd_mB_lo].value), float(ws_s4[cellmap.bnd_mB_hi].value)),
    }

    return RegalInputs(
        N=N,
        accrual_start=accrual_start,
        milestones=milestones,
        out_cutoff=out_cutoff,
        out_target=out_target,
        event60_date=event60_date,
        event60_target=event60_target,
        event72_date=event72_date,
        event72_target=event72_target,
        deaths_at_66=deaths_at_66,
	p_nr=p_nr,
	tau=tau,
	theta=theta,
        x0=x0,
        bounds=bounds,
        workbook_path=path,
    )
