from __future__ import annotations

import numpy as np
import pandas as pd


def seasonal_factor_for_month(month_1_12: np.ndarray, amp: float = 0.15, peak_month: int = 1) -> np.ndarray:
    """
    Smooth, mean-1 seasonal multiplier.
      f = 1 + amp * cos(2π*(m - peak)/12)

    - peak_month=1 means peak in January
    - amp=0.15 means ±15% seasonal swing around mean
    """
    m = np.asarray(month_1_12, dtype=float)
    peak = float(int(peak_month))
    a = float(amp)
    return 1.0 + a * np.cos(2.0 * np.pi * (m - peak) / 12.0)


def seasonal_factor_for_dates(dates: pd.DatetimeIndex, amp: float = 0.15, peak_month: int = 1) -> np.ndarray:
    m = dates.month.to_numpy(dtype=float)
    return seasonal_factor_for_month(m, amp=amp, peak_month=peak_month)
