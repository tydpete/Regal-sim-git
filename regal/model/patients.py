from __future__ import annotations
import pandas as pd
import numpy as np
from datetime import datetime
from typing import List, Tuple

from .accrual import build_rand_dates_from_milestones

def build_patients(N: int, milestones: List[Tuple[datetime, float]]) -> pd.DataFrame:
    """Build a deterministic patient table similar to the Excel Patients sheet.

    Arms are assigned alternating: 1=BAT, 2=GPS, 3=BAT, ...
    """
    rand_dates = build_rand_dates_from_milestones(N=N, milestones=milestones)
    pt = np.arange(1, N + 1, dtype=int)
    arm = np.where(pt % 2 == 1, "BAT", "GPS")
    df = pd.DataFrame({"pt": pt, "arm": arm, "rand_date": rand_dates})
    return df
