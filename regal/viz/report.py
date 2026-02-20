from __future__ import annotations
from pathlib import Path
import pandas as pd
from regal.viz.plots import line_params_vs_deaths66, line_objective_vs_deaths66, scatter_residuals

def export_html_bundle(df: pd.DataFrame, outdir: str | Path) -> None:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    figs = {
        "params_vs_deaths66.html": line_params_vs_deaths66(df),
        "objective_vs_deaths66.html": line_objective_vs_deaths66(df),
        "residuals_out.html": scatter_residuals(df),
    }
    for name, fig in figs.items():
        fig.write_html(outdir / name, include_plotlyjs="cdn")
