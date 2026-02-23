from __future__ import annotations

# --- bootstrap so `import regal...` works regardless of cwd/Streamlit launch context
import sys
import json
import subprocess
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

REPO_ROOT = Path(__file__).resolve().parents[2]  # .../regal-sim
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from regal.io.serialization import read_json
from regal.io.schema import RegalInputs
from regal.sweeps.runner import SweepConfig

from regal.viz.plots import (
    line_params_vs_deaths66,
    line_objective_vs_deaths66,
    scatter_residuals,
    assign_basin_ids_by_proximity,
    scatter_d80_vs_deaths,
    animated_scatter2d_over_deaths,
    scatter3d_combined_km,
    animated_scatter3d_d80_over_deaths,
    survival_surface_for_basin,
)

st.set_page_config(page_title="REGAL Calibration Dashboard", layout="wide")
st.title("REGAL Calibration Dashboard")

st.markdown(
"""This dashboard launches sweeps as a **background process** so UI interactions do not cancel them.
You can review previous runs while a new sweep is running."""
)

inputs_path = st.text_input("Inputs JSON path", value="data/interim/inputs_extracted.json")
if not Path(inputs_path).exists():
    st.warning("Inputs JSON not found. Run the extractor script first, or update the path.")
    st.stop()

inp = RegalInputs.from_dict(read_json(inputs_path))

# Fixed, real-world values (non-editable)
FRAC_BAT = 0.5
P_NR = float(getattr(inp, "p_nr", 0.20))  # GPS non-response fraction (real-world constant)

# -------------------------
# Active sweep status panel
# -------------------------
st.subheader("Background sweep status")

active_run_dir_str = st.session_state.get("active_run_dir")
active_pid = st.session_state.get("active_run_pid")

status_box = st.container()

with status_box:
    if not active_run_dir_str:
        st.info("No background sweep started in this session yet.")
    else:
        run_dir = Path(active_run_dir_str)
        st.write(f"Active run dir: `{run_dir}`")
        if active_pid is not None:
            st.write(f"PID (reported): `{active_pid}`")

        status_path = run_dir / "status.json"
        results_parquet = run_dir / "results.parquet"
        results_csv = run_dir / "results.csv"

        if status_path.exists():
            status = json.loads(status_path.read_text())
            state = status.get("state", "unknown")

            # indicator
            if state == "running" or state == "starting":
                st.warning(f"Status: **{state}**")
            elif state == "done":
                st.success("Status: **done**")
            elif state == "error":
                st.error("Status: **error**")
            else:
                st.info(f"Status: **{state}**")

            # progress bar if fields available
            total_steps = status.get("total_steps")
            completed_steps = status.get("completed_steps")
            cur_d66 = status.get("current_deaths_at_66")

            if isinstance(total_steps, int) and total_steps > 0 and isinstance(completed_steps, int):
                p = min(1.0, max(0.0, completed_steps / float(total_steps)))
                st.progress(p)
                st.caption(
                    f"Progress: {completed_steps}/{total_steps} steps completed"
                    + (f" | currently computing Deaths@66={cur_d66}" if cur_d66 is not None else "")
                )

            with st.expander("status.json"):
                st.json(status)

            if state == "error":
                st.caption("Check `stderr.log` in the run directory for details.")

        else:
            st.info("No status.json yet (job may still be starting).")

        cA, cB, cC = st.columns(3)
        with cA:
            if results_parquet.exists():
                st.success("results.parquet is present")
            else:
                st.info("results.parquet not present yet")

        with cB:
            if results_csv.exists():
                st.success("results.csv is present")
            else:
                st.info("results.csv not present yet")

        with cC:
            if st.button("Load active run results into this page"):
                if results_parquet.exists():
                    st.session_state["df"] = pd.read_parquet(results_parquet)
                    st.success("Loaded results.parquet into session.")
                elif results_csv.exists():
                    st.session_state["df"] = pd.read_csv(results_csv)
                    st.success("Loaded results.csv into session.")
                else:
                    st.warning("No results file found yet.")

st.divider()

# -------------------------
# Sweep settings
# -------------------------
st.subheader("Start a new sweep (background)")

c1, c2, c3, c4, c5, c6 = st.columns(6)
with c1:
    d_start = st.number_input("Deaths@66 start", value=5.0, step=1.0)
with c2:
    d_stop = st.number_input("Deaths@66 stop", value=55.0, step=1.0)
with c3:
    d_step = st.number_input("Step", value=1.0, step=1.0)
with c4:
    n_starts = st.number_input("Multistart #starts", value=20, min_value=1, step=1)
with c5:
    sampling = st.selectbox("Multistart sampling", options=["random", "lhs"], index=1)
with c6:
    top_k = st.number_input("Keep top-K minima", value=5, min_value=1, step=1)

# NEW: Avg age selector to drive actuarial background hazard
avg_age = st.slider(
    "Average patient age (years)",
    min_value=45,
    max_value=80,
    value=65,
    step=1,
    help="Used to parameterize background mortality hazard (actuarial) in calibration/sweeps.",
)

multistart = st.checkbox("Use multistart", value=True)
seasonal_stress_test = st.checkbox(
    "Seasonal stress test (exploratory: scales TOTAL hazard by seasonal ratio)",
    value=False,
)

st.caption(
    f"Fixed trial constants: BAT fraction = {FRAC_BAT:.2f} | GPS non-response p_nr = {P_NR:.2f} | N = {int(inp.N)}"
)

# -------------------------
# D80 constraints (optional)
# -------------------------
st.subheader("D80 constraints (optional)")

# One-sided: D80 must be after some date (e.g. 'today')
enforce_d80_future = st.checkbox("Constrain D80 to be after a date", value=False)
if enforce_d80_future:
    d80_min_date_input = st.date_input("Minimum D80 date", value=pd.Timestamp.today().date())
    d80_min_date = pd.to_datetime(d80_min_date_input)
    d80_future_weight = st.number_input(
        "Weight for future D80 constraint",
        min_value=0.0,
        max_value=100.0,
        value=1.0,
        step=0.5,
        help="Penalty increases as D80 occurs earlier than this date (in months).",
    )
else:
    d80_min_date = None
    d80_future_weight = 0.0

# Two-sided: match a known announced 80th-event date
use_known_d80 = st.checkbox("Constrain D80 to a known 80th-event date", value=False)
if use_known_d80:
    d80_target_date_input = st.date_input("Announced 80th-event date")
    d80_target_date = pd.to_datetime(d80_target_date_input)
    d80_target_weight = st.number_input(
        "Weight for D80 target constraint",
        min_value=0.0,
        max_value=100.0,
        value=1.0,
        step=0.5,
        help="Penalty increases with squared months difference from this date.",
    )
else:
    d80_target_date = None
    d80_target_weight = 0.0

# -------------------------
# Basin tracking (visual)
# -------------------------
st.subheader("Basin tracking")
basin_sep = st.slider("Basin separation (normalized distance threshold)", 0.01, 1.0, 0.25, 0.01)

# -------------------------
# Parameter bounds
# -------------------------
st.subheader("Parameter bounds")

K_MIN, K_MAX, K_STEP = 0.1, 5.0, 0.1
M_MIN, M_MAX, M_STEP = 1.0, 200.0, 0.5

UI_DEFAULT_BOUNDS = {
    "kB": (0.6, 3.0),
    "kR": (0.6, 3.0),
    "mB": (3.0, 30.0),
    "mR": (3.0, 120.0),
}

cA, cB = st.columns(2)
with cA:
    kB_min, kB_max = st.slider("kB bounds", K_MIN, K_MAX, UI_DEFAULT_BOUNDS["kB"], step=K_STEP)
    kR_min, kR_max = st.slider("kR bounds", K_MIN, K_MAX, UI_DEFAULT_BOUNDS["kR"], step=K_STEP)
with cB:
    mB_min, mB_max = st.slider("mB bounds", M_MIN, M_MAX, UI_DEFAULT_BOUNDS["mB"], step=M_STEP)
    mR_min, mR_max = st.slider("mR bounds", M_MIN, M_MAX, UI_DEFAULT_BOUNDS["mR"], step=M_STEP)

bounds = {
    "kB": (float(kB_min), float(kB_max)),
    "kR": (float(kR_min), float(kR_max)),
    "mB": (float(mB_min), float(mB_max)),
    "mR": (float(mR_min), float(mR_max)),
}

default_x0 = inp.x0 or {"kB": 0.8, "kR": 0.8, "mR": 40.0, "mB": 12.0}
x0 = default_x0

# -------------------------
# Start background job
# -------------------------
if st.button("Start Sweep (background)"):
    deaths_vals = list(np.arange(float(d_start), float(d_stop) + 1e-9, float(d_step)).astype(float))

    cfg = SweepConfig(
        multistart=bool(multistart),
        n_starts=int(n_starts),
        seed=123,
        method="L-BFGS-B",
        maxiter=2000,
        sampling=str(sampling),
    )

    from regal.io.paths import ProjectPaths
    paths = ProjectPaths(REPO_ROOT)
    run_dir = paths.new_run_dir("dashboard")
    run_dir.mkdir(parents=True, exist_ok=True)

    job = {
        "inputs_path": inputs_path,
        "deaths_vals": [float(x) for x in deaths_vals],
        "weights": {"out": 1.0, "event60": 1.0, "event72": 1.0},
        "bounds": bounds,
        "x0": x0,
        "cfg": {
            "multistart": cfg.multistart,
            "n_starts": cfg.n_starts,
            "seed": cfg.seed,
            "method": cfg.method,
            "maxiter": cfg.maxiter,
            "sampling": cfg.sampling,
        },
        "top_k": int(top_k),
        "seasonal_stress_test": bool(seasonal_stress_test),
        # NEW: age parameter persisted for provenance + calibration background hazard
        "avg_age": int(avg_age),
        # D80 constraints passed through to cli_run -> run_deaths66_sweep
        "d80_min_date": d80_min_date.isoformat() if d80_min_date is not None else None,
        "d80_target_date": d80_target_date.isoformat() if d80_target_date is not None else None,
        "d80_future_weight": float(d80_future_weight),
        "d80_target_weight": float(d80_target_weight),
    }

    job_path = run_dir / "job.json"
    job_path.write_text(json.dumps(job, indent=2))

    # Launch detached process so Streamlit reruns don't kill it
    p = subprocess.Popen(
        ["python3", "-m", "regal.sweeps.cli_run", "--job", str(job_path)],
        cwd=str(REPO_ROOT),
        stdout=(run_dir / "stdout.log").open("w"),
        stderr=(run_dir / "stderr.log").open("w"),
        start_new_session=True,
    )

    st.session_state["active_run_dir"] = str(run_dir)
    st.session_state["active_run_pid"] = int(p.pid)

    st.success(f"Started background sweep (PID {p.pid}). Run dir: {run_dir}")

st.divider()

# -------------------------
# Display results currently loaded into session_state (optional)
# -------------------------
df = st.session_state.get("df")
if df is not None:
    st.subheader("Loaded results (this page)")

    bounds_used = st.session_state.get("bounds", bounds)
    basin_sep_used = float(st.session_state.get("basin_sep", basin_sep))

    if "objective" not in df.columns and "fun" in df.columns:
        df = df.copy()
        df["objective"] = df["fun"]

    has_basins = "basin_rank" in df.columns

    if has_basins:
        ranks0 = sorted([int(x) for x in df["basin_rank"].dropna().unique().tolist()])
        default_sel = ranks0 if len(ranks0) <= 8 else ranks0[:8]
        selected_ranks0 = st.multiselect("Show basin ranks (0 = best)", ranks0, default=default_sel)
        if len(selected_ranks0) == 0:
            st.warning("Select at least one basin rank to display.")
            st.stop()
        df_show = df[df["basin_rank"].isin(selected_ranks0)].copy()

        which_points = st.radio(
            "Which solutions to plot",
            options=["Best only (rank 0)", "Selected basins"],
            index=1,
            horizontal=True,
        )
        if which_points == "Best only (rank 0)":
            df_plot = df[df["basin_rank"] == 0].copy()
            group_col = None
        else:
            df_plot = df_show.copy()
            group_col = "basin_rank"
    else:
        df_show = df.copy()
        df_plot = df.copy()
        group_col = None

    # Table
    display_cols = [
        "deaths_at_66", "basin_rank", "success", "error_months_sumabs", "max_hr",
        "model_out", "model_event60", "model_event72", "date_80",
        "hr_LR_24", "hr_LR_30", "hr_LR_36",
        "hr_FH01_24", "hr_FH01_30", "hr_FH01_36",
        "hr_FH02_24", "hr_FH02_30", "hr_FH02_36",
        "message",
    ]
    display_cols = [c for c in display_cols if c in df_show.columns]
    df_view = df_show[display_cols].copy()

    if "date_80" in df_view.columns:
        s = pd.to_datetime(df_view["date_80"], format="%Y-%m-%d", errors="coerce")
        df_view["date_80"] = s.dt.strftime("%m-%d-%y").fillna("not reached")

    rename_map = {
        "deaths_at_66": "Deaths@66",
        "basin_rank": "BasinRank(0=best)",
        "success": "Success",
        "error_months_sumabs": "Error",
        "max_hr": "HRmax",
        "model_out": "D@66",
        "model_event60": "event60",
        "model_event72": "event72",
        "date_80": "D80 date",
        "message": "Message",
    }
    st.dataframe(df_view.rename(columns=rename_map), use_container_width=True)

    # Plots
    st.subheader("Plots")
    plot_style = st.radio(
        "Plot style",
        options=["Lines", "Scatter"],
        index=1 if (has_basins and group_col is not None) else 0,
        horizontal=True,
    )

    if plot_style == "Scatter":
        if "objective" in df_plot.columns:
            st.plotly_chart(
                px.scatter(df_plot, x="deaths_at_66", y="objective", color=group_col, title="Objective vs Deaths@66"),
                use_container_width=True,
            )
        if "max_hr" in df_plot.columns:
            st.plotly_chart(
                px.scatter(df_plot, x="deaths_at_66", y="max_hr", color=group_col, title="HRmax vs Deaths@66"),
                use_container_width=True,
            )
    else:
        c1p, c2p = st.columns(2)
        with c1p:
            st.plotly_chart(line_objective_vs_deaths66(df_plot, group_col=group_col), use_container_width=True)
        with c2p:
            st.plotly_chart(line_params_vs_deaths66(df_plot, group_col=group_col), use_container_width=True)

    st.plotly_chart(scatter_residuals(df_plot, group_col=group_col), use_container_width=True)

    st.subheader("Forecast diagnostics")
    if "date_80" in df_plot.columns:
        st.plotly_chart(scatter_d80_vs_deaths(df_plot, color_col=group_col or "basin_rank"), use_container_width=True)

    st.subheader("Advanced basin visuals")
    if has_basins and group_col is not None:
        df_track = assign_basin_ids_by_proximity(df_plot, bounds=bounds_used, max_norm_jump=float(basin_sep_used))

        st.markdown("#### 2D animation (locked axes): kR vs mR")
        st.plotly_chart(
            animated_scatter2d_over_deaths(
                df_track,
                x="kR",
                y="mR",
                frame_col="deaths_at_66",
                color="basin_id",
                x_range=(0.0, 3.5),
                y_range=(0.0, 120.0),
                title="2D animated: kR vs mR over Deaths@66 (axes locked)",
            ),
            use_container_width=True,
        )

        st.markdown("#### 3D animation: shade by Deaths@66; BAT oranges / RESP blues")
        st.plotly_chart(
            animated_scatter3d_d80_over_deaths(
                df_track,
                frame_col="deaths_at_66",
                scale_mB_to_mR=True,
                mR_ref_max=120.0,
                mB_ref_max=30.0,
                x_range=(0.0, 3.5),
                y_range=(0.0, 120.0),
                title="3D animated: shade by Deaths@66; BAT oranges / RESP blues",
            ),
            use_container_width=True,
        )

        st.markdown("#### 3D combined: shade by Deaths@66; BAT oranges / RESP blues")
        scale_mb = st.checkbox("Scale mB so 0–30 maps to 0–120 (visual parity with mR)", value=True)

        scene_ranges = {
            "x": [0.0, 3.5],
            "y": [0.0, 120.0],
            "z": [float(df_track["deaths_at_66"].min()), float(df_track["deaths_at_66"].max())],
        }

        st.plotly_chart(
            scatter3d_combined_km(
                df_track,
                z_col="deaths_at_66",
                scale_mB_to_mR=bool(scale_mb),
                mR_ref_max=120.0,
                mB_ref_max=30.0,
                title="3D combined: shade by Deaths@66; BAT oranges / RESP blues",
                scene_ranges=scene_ranges,
            ),
            use_container_width=True,
        )

        st.markdown("#### Survivor surface by basin rank (counts, mixture-correct)")
        ranks0_all = sorted([int(x) for x in df_track["basin_rank"].dropna().unique().tolist()])
        ranks1_all = [r + 1 for r in ranks0_all]

        rank1_pick = st.selectbox(
            "Select basin rank (1 = most probable)", options=ranks1_all, index=0 if ranks1_all else None
        )
        arm_pick = st.selectbox("Arm", options=["BAT", "RESP", "GPS", "COMBINED", "SUM"], index=3)

        tmax = st.slider("Surface horizon (months)", min_value=30, max_value=240, value=60, step=6)
        dt = st.slider("Surface step (months)", min_value=0.25, max_value=3.0, value=1.0, step=0.25)

        if rank1_pick is not None:
            rank0 = int(rank1_pick) - 1

            deaths_all = sorted([float(x) for x in df_track["deaths_at_66"].dropna().unique().tolist()])
            deaths_rank = sorted(
                [float(x) for x in df_track[df_track["basin_rank"] == rank0]["deaths_at_66"].dropna().unique().tolist()]
            )
            if deaths_all:
                coverage = len(deaths_rank) / max(1, len(deaths_all))
                st.caption(
                    f"Rank {rank1_pick} coverage across Deaths@66: {coverage:.1%}  ({len(deaths_rank)}/{len(deaths_all)} points)"
                )

            st.plotly_chart(
                survival_surface_for_basin(
                    df_track,
                    basin_value=int(rank0),
                    basin_col="basin_rank",
                    arm=str(arm_pick),
                    t_max=float(tmax),
                    dt=float(dt),
                    title=f"Survivor surface | basin_rank={rank1_pick} | arm={arm_pick}",
                    N_total=int(inp.N),
                    frac_bat=float(FRAC_BAT),
                    frac_gps_nonresp=float(P_NR),
                ),
                use_container_width=True,
            )
    else:
        st.info("Advanced visuals require multiple solutions per Deaths@66 (top_k > 1 and plotting selected basins).")

    st.download_button(
        "Download loaded results CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="regal_loaded_results.csv",
        mime="text/csv",
    )