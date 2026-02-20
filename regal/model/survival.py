from __future__ import annotations
import numpy as np

DAYS_PER_MONTH = 30.4375

def weibull_cdf(t_months: np.ndarray, lam: float, k: float) -> np.ndarray:
    t = np.maximum(0.0, t_months)
    lam = max(float(lam), 1e-12)
    k = max(float(k), 1e-12)
    return 1.0 - np.exp(- (t / lam) ** k)

def lambda_from_median(m: float, k: float) -> float:
    """Mapping used throughout the workbook for 'm' as a median-like value:
    lam = m / ln(2)^(1/k)
    """
    m = max(float(m), 1e-12)
    k = max(float(k), 1e-12)
    return m / (np.log(2.0) ** (1.0 / k))

def followup_months(anchor_ord: float, rand_ord: np.ndarray, days_per_month: float = DAYS_PER_MONTH) -> np.ndarray:
    return np.maximum(0.0, (anchor_ord - rand_ord) / float(days_per_month))
