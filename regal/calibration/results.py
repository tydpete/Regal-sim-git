from __future__ import annotations
from typing import Dict, Any
import pandas as pd

def result_to_row(run_meta: Dict[str, Any], calib) -> Dict[str, Any]:
    row = dict(run_meta)
    row.update({
        "success": calib.success,
        "message": calib.message,
        "objective": calib.fun,
        "nfev": calib.nfev,
        "kB": calib.x["kB"],
        "kR": calib.x["kR"],
        "mR": calib.x["mR"],
        "mB": calib.x["mB"],
        "model_out": calib.breakdown["model_counts"]["out"],
        "model_event60": calib.breakdown["model_counts"]["event60"],
        "model_event72": calib.breakdown["model_counts"]["event72"],
        "resid_out": calib.breakdown["residuals"]["out"],
        "resid_event60": calib.breakdown["residuals"]["event60"],
        "resid_event72": calib.breakdown["residuals"]["event72"],
        "sse": calib.breakdown["sse"],
    })
    return row

def rows_to_df(rows: list[Dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(rows)
