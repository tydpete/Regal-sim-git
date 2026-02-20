from __future__ import annotations

from datetime import datetime
from typing import List, Tuple

import numpy as np
import pandas as pd


def build_rand_dates_from_milestones(
    N: int,
    milestones: List[Tuple[datetime, float]],
) -> pd.Series:
    """
    Piecewise-linear accrual schedule from (date, cumulative_N) milestones.

    Supports *plateaus* (non-decreasing cumulative counts). Plateaus represent periods
    of no enrollment.

    milestones:
        list of (date, cumulative_N) sorted by date.
        cumulative_N must be non-decreasing, and final cumulative_N must be >= N.

    Returns:
        pd.Series length N with per-patient randomization dates (date resolution).
    """
    if N <= 0:
        raise ValueError("N must be positive")
    if len(milestones) < 2:
        raise ValueError("Need at least 2 milestones")

    milestones = sorted(milestones, key=lambda x: x[0])

    dates_ord = np.array([pd.Timestamp(d).toordinal() for d, _ in milestones], dtype=float)
    cums = np.array([float(c) for _, c in milestones], dtype=float)

    if not np.all(np.diff(dates_ord) >= 0):
        raise ValueError("milestone dates must be non-decreasing after sorting")

    if not np.all(np.diff(cums) >= 0):
        raise ValueError("milestone cumulative N values must be non-decreasing (plateaus allowed)")

    if cums[-1] + 1e-9 < float(N):
        raise ValueError(f"final milestone cumulative_N ({cums[-1]}) must be >= N ({N})")

    # Patient targets: 0.5, 1.5, ..., N-0.5
    targets = (np.arange(1, N + 1, dtype=float) - 0.5)

    ords = np.full(N, np.nan, dtype=float)

    # Fill per segment where cum increases
    for i in range(len(milestones) - 1):
        c0, c1 = cums[i], cums[i + 1]
        if c1 <= c0:
            continue  # plateau or zero increment

        d0, d1 = dates_ord[i], dates_ord[i + 1]
        mask = (targets > c0) & (targets <= c1)
        if not np.any(mask):
            continue

        frac = (targets[mask] - c0) / (c1 - c0)
        ords[mask] = d0 + frac * (d1 - d0)

    # If any are unfilled (usually because the first milestone has cum>0),
    # map them to the earliest filled date.
    if np.any(~np.isfinite(ords)):
        if np.any(np.isfinite(ords)):
            first = float(np.nanmin(ords[np.isfinite(ords)]))
        else:
            first = float(dates_ord[0])
        ords[~np.isfinite(ords)] = first

    # Convert to date-resolution datetimes
    rand_dates = pd.to_datetime(pd.Series(ords).apply(lambda x: datetime.fromordinal(int(x))))
    return rand_dates
