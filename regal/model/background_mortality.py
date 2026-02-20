# regal/model/background_mortality.py
from __future__ import annotations
import math

def mu_year_from_qx(qx_year: float) -> float:
    """Convert annual probability of death qx to annual hazard (force of mortality)."""
    q = max(0.0, min(float(qx_year), 0.999999))
    return -math.log(1.0 - q)

def mu_month_from_qx(qx_year: float) -> float:
    return mu_year_from_qx(qx_year) / 12.0

