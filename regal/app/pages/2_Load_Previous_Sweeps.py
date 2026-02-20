from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# Regal imports (best-effort)
try:
    from regal.viz.plots import (
        line_objective_vs_deaths66,
        line_params_vs_deaths66,
        scatter_residuals,
        scatter_d80_vs_deaths,
        scatter3d_combined_km,
        survival_surface_for_basin,
    )
except Exception:
    line_objective_vs_deaths66 = None
    line_params_vs_deaths66 = None
    scatter_residuals = None
    scatter_d80_vs_deaths = None
    scatter3d_combined_km = None
    survival_surface_for_basin = None

try:
    from regal.model.patients import build_patients
except Exception:
    build_patients = None

try:
    from regal.model.invert_curve import calendar_death_curve
except Exception:
    calendar_death_curve = None

try:
    from regal.model.survival_floor import MU_BG_MONTH
except Exception:
    MU_BG_MONTH = 0.0006528842140489997  # fallback


# -------------------------
# Page config
# -------------------------
st.set_page_config(page_title="Load Previous Sweeps", layout="wide")

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNS_ROOT = REPO_ROOT / "data" / "output" / "runs"

_MONTH_DAYS = 365.25 / 12.0


# -------------------------
# IO + helpers
# -------------------------
def _read_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def _load_df(p: Path) -> pd.DataFrame:
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    if p.suffix.lower() == ".csv":
        return pd.read_csv(p)
    return pd.read_parquet(p)


def _unique_minima_counts(df: pd.DataFrame) -> pd.Series | None:
    if "deaths_at_66" not in df.columns:
        return None
    if "objective" not in df.columns and "fun" not in df.columns:
        return None
    d = df.copy()
    if "objective" not in d.columns and "fun" in d.columns:
        d["objective"] = d["fun"]

    out = []
    for dv, g in d.groupby("deaths_at_66"):
        vals = pd.to_numeric(g["objective"], errors="coerce").dropna().values
        if len(vals) == 0:
            out.append((dv, 0))
            continue
        mn = float(np.min(vals))
        tol = max(1e-12, 1e-6 * abs(mn))
        out.append((dv, int(np.sum(np.abs(vals - mn) <= tol))))
    return pd.Series({k: v for k, v in out})


def _ts(x) -> pd.Timestamp | None:
    try:
        if x is None:
            return None
        if isinstance(x, str) and not x.strip():
            return None
        return pd.to_datetime(x)
    except Exception:
        return None


def _fmt_date(x) -> str:
    try:
        if x is None:
            return ""
        return pd.to_datetime(x).strftime("%Y-%m-%d")
    except Exception:
        return str(x) if x is not None else ""


def _sanitize_for_arrow(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if "stress_test" in out.columns:
        s = out["stress_test"]

        def _to_bool(v):
            if pd.isna(v):
                return False
            if isinstance(v, bool):
                return v
            if isinstance(v, (int, np.integer)):
                return bool(int(v))
            if isinstance(v, str):
                t = v.strip().lower()
                if t in ("", "none", "nan"):
                    return False
                if t in ("true", "t", "1", "yes", "y"):
                    return True
                if t in ("false", "f", "0", "no", "n"):
                    return False
            return bool(v)

        out["stress_test"] = s.map(_to_bool).astype(bool)

    for col in out.columns:
        if out[col].dtype == object and col != "stress_test":
            ser = out[col]
            sample = ser.dropna()
            if len(sample) == 0:
                continue
            types = {type(v) for v in sample.head(500).tolist()}
            if len(types) > 1:
                out[col] = ser.astype(str).replace("nan", "")

    return out


def _modeled_date_for_deaths(date_grid, deaths_curve: np.ndarray, target_deaths: float) -> pd.Timestamp | None:
    idx = np.where(np.asarray(deaths_curve, dtype=float) >= float(target_deaths))[0]
    if len(idx) == 0:
        return None
    dg = pd.to_datetime(date_grid)
    return pd.to_datetime(dg[int(idx[0])])


def _days_residual(modeled: pd.Timestamp | None, reference: pd.Timestamp | None) -> int | None:
    if modeled is None or reference is None:
        return None
    try:
        return int((pd.to_datetime(modeled) - pd.to_datetime(reference)).days)
    except Exception:
        return None


def _align_curve_to_grid(date_src, y_src: np.ndarray, date_tgt) -> np.ndarray:
    """Align a monotone cumulative curve onto target dates using last-known value."""
    src = pd.to_datetime(date_src).to_numpy(dtype="datetime64[ns]")
    tgt = pd.to_datetime(date_tgt).to_numpy(dtype="datetime64[ns]")
    y = np.asarray(y_src, dtype=float)
    idx = np.searchsorted(src, tgt, side="right") - 1
    idx = np.clip(idx, 0, len(y) - 1)
    return y[idx]


def _weibull_survival_with_bg(t_months: np.ndarray, m_median: float, k: float, mu_bg_month: float) -> np.ndarray:
    """
    Weibull survival with additive constant background hazard:
      S(t) = exp(-(t/lambda)^k - mu*t)
    with lambda = m / (ln 2)^(1/k) (so that median is m).
    """
    t = np.asarray(t_months, dtype=float)
    t = np.maximum(t, 0.0)
    k = max(float(k), 1e-12)
    m = max(float(m_median), 1e-12)
    lam = m / (np.log(2.0) ** (1.0 / k))
    H = (t / lam) ** k + float(mu_bg_month) * t
    return np.exp(-H)


def _approx_study_month_for_calendar_date(enroll_dates: pd.Series, cal_date: pd.Timestamp) -> float | None:
    enroll = pd.to_datetime(enroll_dates)
    t_days = (pd.to_datetime(cal_date) - enroll) / np.timedelta64(1, "D")
    t_days = t_days[t_days >= 0.0]
    if len(t_days) == 0:
        return None
    return float(t_days.median() / _MONTH_DAYS)


# -------------------------
# Run discovery + selector
# -------------------------
if not RUNS_ROOT.exists():
    st.error(f"Runs folder not found at: {RUNS_ROOT}")
    st.stop()

run_dirs = [p for p in RUNS_ROOT.iterdir() if p.is_dir()]
if not run_dirs:
    st.info("No run directories found in data/output/runs.")
    st.stop()

run_dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)

cA, cB, cC = st.columns([2, 1, 1])
with cA:
    run_dir = st.selectbox("Select a run directory", options=run_dirs, format_func=lambda p: p.name)
with cB:
    show_manifest = st.checkbox("Show run_manifest.json", value=False)
with cC:
    show_status = st.checkbox("Show status.json", value=False)

manifest_path = run_dir / "run_manifest.json"
status_path = run_dir / "status.json"
manifest = _read_json(manifest_path) if manifest_path.exists() else {}
status = _read_json(status_path) if status_path.exists() else {}

results_file = None
for cand in [run_dir / "results.parquet", run_dir / "results.csv"]:
    if cand.exists():
        results_file = cand
        break
if results_file is None:
    st.error("Could not find results.parquet or results.csv in the selected run directory.")
    st.stop()

with st.expander("Run metadata"):
    if show_manifest and manifest:
        st.markdown("**run_manifest.json**")
        st.json(manifest)
    if show_status and status:
        st.markdown("**status.json**")
        st.json(status)

# -------------------------
# Load dataframe
# -------------------------
df = _load_df(results_file)
if "objective" not in df.columns and "fun" in df.columns:
    df = df.copy()
    df["objective"] = df["fun"]

st.success(f"Loaded {len(df):,} rows and {len(df.columns):,} columns.")

# -------------------------
# Basin selection
# -------------------------
basin_col = None
if "basin_rank" in df.columns:
    basin_col = "basin_rank"
elif "basin_id" in df.columns:
    basin_col = "basin_id"

df_plot = df.copy()
selected_basins: list[int] | None = None
if basin_col:
    basin_values = sorted([int(x) for x in pd.Series(df[basin_col]).dropna().unique().tolist()])
    default_sel = [0] if 0 in basin_values else (basin_values[:1] if basin_values else [])
    selected_basins = st.multiselect(
        f"Select {basin_col}(s) to include (applies to all plots/curves)",
        options=basin_values,
        default=default_sel,
    )
    if selected_basins:
        df_plot = df[df[basin_col].isin([int(x) for x in selected_basins])].copy()
    else:
        df_plot = df.copy()
        selected_basins = None

# Summary
st.subheader("Run summary (current basin filter applied)")
uniq = _unique_minima_counts(df_plot)

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric("Deaths@66 points", int(df_plot["deaths_at_66"].nunique()) if "deaths_at_66" in df_plot.columns else 0)
with c2:
    st.metric("Basins in view", int(df_plot[basin_col].nunique()) if basin_col else 0)
with c3:
    st.metric("Avg unique minima / D@66", f"{uniq.mean():.2f}" if uniq is not None else "n/a")
with c4:
    st.metric("Stress test", str(bool(manifest.get("seasonal_stress_test"))) if "seasonal_stress_test" in manifest else "unknown")

st.divider()

# -------------------------
# Saved run visuals
# -------------------------
st.subheader("Saved run visuals (filtered by basin selection)")

c1v, c2v = st.columns(2)
with c1v:
    try:
        if line_objective_vs_deaths66 is None:
            raise RuntimeError("viz function not available")
        st.plotly_chart(line_objective_vs_deaths66(df_plot, group_col=basin_col), use_container_width=True)
    except Exception as e:
        st.info(f"Objective plot unavailable: {e}")
with c2v:
    try:
        if line_params_vs_deaths66 is None:
            raise RuntimeError("viz function not available")
        st.plotly_chart(line_params_vs_deaths66(df_plot, group_col=basin_col), use_container_width=True)
    except Exception as e:
        st.info(f"Params plot unavailable: {e}")

try:
    if scatter_residuals is None:
        raise RuntimeError("viz function not available")
    st.plotly_chart(scatter_residuals(df_plot, group_col=basin_col), use_container_width=True)
except Exception as e:
    st.info(f"Residuals plot unavailable: {e}")

if "date_80" in df_plot.columns or "d80_date_iso" in df_plot.columns:
    try:
        if scatter_d80_vs_deaths is None:
            raise RuntimeError("viz function not available")
        st.plotly_chart(scatter_d80_vs_deaths(df_plot, color_col=basin_col or "basin_rank"), use_container_width=True)
    except Exception as e:
        st.info(f"D80 plot unavailable: {e}")

st.subheader("MaxHR scatter (filtered by basin selection)")
if "max_hr" in df_plot.columns and "deaths_at_66" in df_plot.columns:
    dmh = df_plot.copy()
    color_arg = basin_col if (basin_col and basin_col in dmh.columns) else None
    fig_mh = px.scatter(
        dmh,
        x="deaths_at_66",
        y="max_hr",
        color=color_arg,
        hover_data=[c for c in ["objective", "kB", "kR", "mB", "mR", "basin_rank", "basin_id", "d80_date_iso"] if c in dmh.columns],
        title="MaxHR vs Deaths@66",
    )
    fig_mh.update_xaxes(title="Deaths@66 (target)")
    fig_mh.update_yaxes(title="MaxHR")
    st.plotly_chart(fig_mh, use_container_width=True)
else:
    st.info("max_hr column not found in this run output.")

st.divider()

st.subheader("3D scatter: combined (k,m) vs Deaths@66 (filtered by basin selection)")
try:
    if scatter3d_combined_km is None:
        raise RuntimeError("viz function not available")
    st.plotly_chart(scatter3d_combined_km(df_plot, z_col="deaths_at_66"), use_container_width=True)
except Exception as e:
    st.info(f"3D scatter unavailable: {e}")

st.divider()

st.subheader("Survival surface (filtered by basin selection)")
if basin_col is None:
    st.info("No basin column found in this run output.")
else:
    unique_basins_in_view = sorted([int(x) for x in pd.Series(df_plot[basin_col]).dropna().unique().tolist()])
    if len(unique_basins_in_view) != 1:
        st.info("To view the surface plot, select exactly ONE basin in the multiselect above.")
    else:
        basin_value = int(unique_basins_in_view[0])
        cS1, cS2, cS3 = st.columns([1, 1, 1])
        with cS1:
            arm_surface = st.selectbox("Surface arm", options=["BAT", "RESP", "Combined"], index=2)
        with cS2:
            t_max = st.slider("Duration (months)", min_value=30, max_value=240, value=120, step=5)
        with cS3:
            dt = st.slider("dt (months)", min_value=0.5, max_value=6.0, value=2.0, step=0.5)

        try:
            if survival_surface_for_basin is None:
                raise RuntimeError("viz function not available")
            fig_surf = survival_surface_for_basin(
                df_plot,
                basin_value=int(basin_value),
                basin_col=str(basin_col),
                arm=str(arm_surface),
                death_col="deaths_at_66",
                t_max=float(t_max),
                dt=float(dt),
            )
            st.plotly_chart(fig_surf, use_container_width=True)
        except Exception as e:
            st.info(f"Surface plot unavailable: {e}")

st.divider()

# -------------------------
# Survival curves + time series
# -------------------------
st.subheader("Survival curves (Calendar time + Study time)")

required = {"deaths_at_66", "kB", "kR", "mB", "mR"}
missing = [c for c in sorted(required) if c not in df_plot.columns]
if missing:
    st.warning(f"Cannot build survival curves (missing columns: {missing})")
    st.stop()

if build_patients is None or calendar_death_curve is None:
    st.warning("Required modeling functions (build_patients/calendar_death_curve) are not available in this environment.")
    st.stop()

# Fixed study constants
N_TOTAL = float(manifest.get("N", 126) or 126)
FRAC_BAT = 0.5
P_NR = float(manifest.get("p_nr", 0.20) or 0.20)

# Milestones from inputs
inputs_payload = None
inputs_path = manifest.get("inputs_path", None)
if inputs_path:
    ip = Path(inputs_path)
    if not ip.is_absolute():
        ip = (REPO_ROOT / ip).resolve()
    inputs_payload = _read_json(ip)

milestones = None
if inputs_payload and "milestones" in inputs_payload:
    try:
        milestones = [(pd.to_datetime(d).to_pydatetime(), float(n)) for d, n in inputs_payload["milestones"]]
    except Exception:
        milestones = None

if milestones is None:
    st.warning("Calendar-time curve needs accrual milestones. Could not read milestones for this run.")
    st.stop()

# Anchors from manifest / inputs
out_raw = manifest.get("out_cutoff") or (inputs_payload.get("out_cutoff") if inputs_payload else None)
event60_raw = manifest.get("event60_date") or (inputs_payload.get("event60_date") if inputs_payload else None)
event72_raw = manifest.get("event72_date") or (inputs_payload.get("event72_date") if inputs_payload else None)

anchors_for_curve = {"out_cutoff": out_raw, "event60_date": event60_raw, "event72_date": event72_raw}

# Reference dates
out_cutoff_ref = _ts(out_raw)
event60_ref = _ts(event60_raw)
event72_ref = _ts(event72_raw)

event60_target_deaths = float(manifest.get("event60_target", 60.0) or 60.0)
event72_target_deaths = float(manifest.get("event72_target", 72.0) or 72.0)
event80_target_deaths = 80.0

seasonality_params = manifest.get("seasonality", {}) or {}
seasonal_stress = bool(manifest.get("seasonal_stress_test", False))

# D@66 selector
d66_values = sorted([float(x) for x in df_plot["deaths_at_66"].dropna().unique().tolist()])
d66_pick = st.selectbox("Select Deaths@66 for curves", options=d66_values, index=0)

df_d = df_plot[df_plot["deaths_at_66"] == float(d66_pick)].copy()
if len(df_d) == 0:
    st.warning("No rows found for that Deaths@66 selection under the current basin filter.")
    st.stop()

if "objective_aug" in df_d.columns:
    df_d = df_d.sort_values("objective_aug")
elif "objective" in df_d.columns:
    df_d = df_d.sort_values("objective")
row = df_d.iloc[0].to_dict()

kB = float(row["kB"])
mB = float(row["mB"])
kR = float(row["kR"])
mR = float(row["mR"])

# D80 (if stored)
d80_stored = None
for key in ("d80_date_iso", "date_80"):
    v = row.get(key, "")
    if isinstance(v, str) and v.strip():
        d80_stored = _ts(v)
        break

tabs = st.tabs(["Calendar time", "Study time"])

# Build patients once (used for all calendar curves)
patients_tmp = build_patients(int(N_TOTAL), milestones).copy()
patients_tmp["rand_date"] = pd.to_datetime(patients_tmp["rand_date"], errors="coerce")
enroll_dates = patients_tmp["rand_date"]

# Canonical total curve for selected D@66
date_grid_cal, deaths_total = calendar_death_curve(
    patients_tmp,
    anchors_for_curve,
    kB=kB, kR=kR, mB=mB, mR=mR,
    seasonality=seasonality_params,
    seasonal_stress_test=seasonal_stress,
)
date_grid_cal = pd.to_datetime(date_grid_cal)
deaths_total = np.asarray(deaths_total, dtype=float)
surv_total = float(N_TOTAL) - deaths_total


def _rep_row_for_d66(dv: float) -> dict:
    dtmp = df_plot[df_plot["deaths_at_66"] == float(dv)].copy()
    if len(dtmp) == 0:
        return {}
    if "objective_aug" in dtmp.columns:
        dtmp = dtmp.sort_values("objective_aug")
    elif "objective" in dtmp.columns:
        dtmp = dtmp.sort_values("objective")
    return dtmp.iloc[0].to_dict()


with tabs[0]:
    st.subheader("Calendar time: survival + enrollment & events")

    # Milestone dates (modeled from selected D@66)
    event60_model = _modeled_date_for_deaths(date_grid_cal, deaths_total, event60_target_deaths)
    event72_model = _modeled_date_for_deaths(date_grid_cal, deaths_total, event72_target_deaths)
    resid60 = _days_residual(event60_model, event60_ref)
    resid72 = _days_residual(event72_model, event72_ref)

    # Survival plot (total)
    fig_surv = go.Figure()
    fig_surv.add_trace(go.Scatter(
        x=date_grid_cal, y=surv_total, mode="lines",
        name="Survivors (total)",
        line=dict(width=3),
    ))

    prot_x, prot_y, prot_text = [], [], []
    if out_cutoff_ref is not None:
        prot_x.append(out_cutoff_ref)
        prot_y.append(float(N_TOTAL) - float(d66_pick))
        prot_text.append(f"66-out: {_fmt_date(out_cutoff_ref)} | D@66={float(d66_pick):g}")
    if event60_ref is not None:
        prot_x.append(event60_ref)
        prot_y.append(float(N_TOTAL) - float(event60_target_deaths))
        prot_text.append(f"event60: {_fmt_date(event60_ref)}")
    if event72_ref is not None:
        prot_x.append(event72_ref)
        prot_y.append(float(N_TOTAL) - float(event72_target_deaths))
        prot_text.append(f"event72: {_fmt_date(event72_ref)}")

    if prot_x:
        fig_surv.add_trace(go.Scatter(
            x=prot_x, y=prot_y, mode="markers",
            marker=dict(color="black", size=10),
            name="Protocol markers",
            text=prot_text,
            hovertemplate="%{text}<extra></extra>",
        ))

    mod_x, mod_y, mod_text = [], [], []
    if event60_model is not None:
        mod_x.append(event60_model)
        mod_y.append(float(N_TOTAL) - float(event60_target_deaths))
        mod_text.append(f"event60 modeled: {_fmt_date(event60_model)}" + (f" | resid={resid60}d" if resid60 is not None else ""))
    if event72_model is not None:
        mod_x.append(event72_model)
        mod_y.append(float(N_TOTAL) - float(event72_target_deaths))
        mod_text.append(f"event72 modeled: {_fmt_date(event72_model)}" + (f" | resid={resid72}d" if resid72 is not None else ""))
    if d80_stored is not None:
        mod_x.append(d80_stored)
        mod_y.append(float(N_TOTAL) - float(event80_target_deaths))
        mod_text.append(f"D80 (calibration): {_fmt_date(d80_stored)}")

    if mod_x:
        fig_surv.add_trace(go.Scatter(
            x=mod_x, y=mod_y, mode="markers",
            marker=dict(color="gray", size=10, symbol="circle-open"),
            name="Modeled/D80 markers",
            text=mod_text,
            hovertemplate="%{text}<extra></extra>",
        ))

    fig_surv.update_layout(
        title=f"Calendar time survival | Deaths@66={float(d66_pick):g}",
        xaxis_title="Calendar date",
        yaxis_title="Survivors (count)",
        yaxis=dict(range=[0, float(N_TOTAL)]),
        legend=dict(orientation="h"),
    )
    st.plotly_chart(fig_surv, use_container_width=True)

    # Enrollment + events (2D)
    st.subheader("Enrollment and events vs calendar date (true-to-world)")

    show_arm_events = st.checkbox(
        "Show arm-specific events (orange palette)",
        value=False,
        help="Adds BAT vs GPS expected cumulative deaths. Enrollment remains total only.",
    )

    enroll_series = pd.to_datetime(enroll_dates).dropna().sort_values().to_numpy(dtype="datetime64[ns]")
    grid_np = pd.to_datetime(date_grid_cal).to_numpy(dtype="datetime64[ns]")
    enroll_counts = (enroll_series[:, None] <= grid_np[None, :]).sum(axis=0).astype(float)

    fig_ev = go.Figure()
    fig_ev.add_trace(go.Scatter(
        x=date_grid_cal,
        y=enroll_counts,
        mode="lines",
        name="Cumulative enrollment",
    ))
    fig_ev.add_trace(go.Scatter(
        x=date_grid_cal,
        y=deaths_total,
        mode="lines",
        name="Expected cumulative deaths",
    ))

    if show_arm_events and ("arm" in patients_tmp.columns):
        bat_pat = patients_tmp[patients_tmp["arm"].astype(str) == "BAT"].copy()
        gps_pat = patients_tmp[patients_tmp["arm"].astype(str) != "BAT"].copy()

        dg_b, d_b = calendar_death_curve(
            bat_pat, anchors_for_curve,
            kB=kB, kR=kR, mB=mB, mR=mR,
            seasonality=seasonality_params,
            seasonal_stress_test=seasonal_stress,
        )
        dg_g, d_g = calendar_death_curve(
            gps_pat, anchors_for_curve,
            kB=kB, kR=kR, mB=mB, mR=mR,
            seasonality=seasonality_params,
            seasonal_stress_test=seasonal_stress,
        )

        deaths_bat = _align_curve_to_grid(dg_b, np.asarray(d_b, dtype=float), date_grid_cal)
        deaths_gps = _align_curve_to_grid(dg_g, np.asarray(d_g, dtype=float), date_grid_cal)

        # Aesthetics: GPS solid, BAT dot. No arm enrollment traces.
        fig_ev.add_trace(go.Scatter(
            x=date_grid_cal,
            y=deaths_gps,
            mode="lines",
            name="Deaths (GPS)",
            line=dict(color="darkorange", width=2),
        ))
        fig_ev.add_trace(go.Scatter(
            x=date_grid_cal,
            y=deaths_bat,
            mode="lines",
            name="Deaths (BAT)",
            line=dict(color="orange", width=2, dash="dot"),
        ))

        diff = deaths_total - (deaths_bat + deaths_gps)
        st.caption(f"Additivity check: max |total − (BAT+GPS)| = {float(np.max(np.abs(diff))):.6g}")

    for y_line, label in [
        (event60_target_deaths, "60 deaths"),
        (event72_target_deaths, "72 deaths"),
        (event80_target_deaths, "80 deaths"),
    ]:
        fig_ev.add_hline(
            y=float(y_line),
            line_dash="dot",
            line_color="gray",
            annotation_text=label,
            annotation_position="bottom right",
        )

    for date, label in [
        (out_cutoff_ref, "66-out"),
        (event60_ref, "event60"),
        (event72_ref, "event72"),
        (d80_stored, "D80 (calibration)"),
    ]:
        if date is not None:
            x_val = pd.to_datetime(date)
            fig_ev.add_trace(go.Scatter(
                x=[x_val, x_val],
                y=[0.0, float(N_TOTAL)],
                mode="lines",
                line=dict(dash="dash", width=1, color="gray"),
                hoverinfo="skip",
                showlegend=False,
            ))
            fig_ev.add_annotation(
                x=x_val,
                y=float(N_TOTAL),
                text=label,
                showarrow=False,
                xanchor="left",
                yanchor="bottom",
                yshift=10,
            )

    fig_ev.update_layout(
        title=f"Enrollment and events vs calendar date | Deaths@66={float(d66_pick):g}",
        xaxis_title="Calendar date",
        yaxis_title="Count (patients / deaths)",
        yaxis=dict(range=[0, float(N_TOTAL)]),
        legend=dict(orientation="h"),
    )
    st.plotly_chart(fig_ev, use_container_width=True)

    # 3D enrollment/events vs calendar time vs D@66
    st.subheader("3D: enrollment + events vs calendar date across Deaths@66")

    max_d66 = st.slider(
        "Max Deaths@66 curves (3D)",
        min_value=3,
        max_value=min(30, len(d66_values)),
        value=min(10, len(d66_values)),
        step=1,
    )

    # choose subset (best objective per D@66 if available)
    if "objective" in df_plot.columns:
        best = df_plot.groupby("deaths_at_66", as_index=False)["objective"].min().sort_values("objective")
        d66_subset = [float(x) for x in best["deaths_at_66"].tolist()][: int(max_d66)]
    else:
        d66_subset = d66_values[: int(max_d66)]

    # z extents for reference lines
    z_min = float(min(d66_subset)) if d66_subset else float(min(d66_values))
    z_max = float(max(d66_subset)) if d66_subset else float(max(d66_values))

    x_grid = pd.to_datetime(date_grid_cal)
    y_enroll = enroll_counts.astype(float)

    fig3d = go.Figure()

    # Add per-D@66 traces
    for dv in d66_subset:
        rr = _rep_row_for_d66(float(dv))
        if not rr:
            continue

        kB_i = float(rr["kB"])
        mB_i = float(rr["mB"])
        kR_i = float(rr["kR"])
        mR_i = float(rr["mR"])

        dg_i, deaths_i = calendar_death_curve(
            patients_tmp,
            anchors_for_curve,
            kB=kB_i, kR=kR_i, mB=mB_i, mR=mR_i,
            seasonality=seasonality_params,
            seasonal_stress_test=seasonal_stress,
        )
        dg_i = pd.to_datetime(dg_i)
        deaths_i = np.asarray(deaths_i, dtype=float)

        # Enrollment line at this D@66 (same enrollment curve replicated along z)
        fig3d.add_trace(go.Scatter3d(
            x=x_grid,
            y=y_enroll,
            z=np.full(len(x_grid), float(dv)),
            mode="lines",
            showlegend=False,
            line=dict(width=2),
            hoverinfo="skip",
        ))

        # Deaths line at this D@66
        fig3d.add_trace(go.Scatter3d(
            x=dg_i,
            y=deaths_i,
            z=np.full(len(dg_i), float(dv)),
            mode="lines",
            showlegend=False,
            line=dict(width=3),
        ))

        # Highlight D80
        idx80 = np.where(deaths_i >= float(event80_target_deaths))[0]
        if len(idx80) > 0:
            i0 = int(idx80[0])
            fig3d.add_trace(go.Scatter3d(
                x=[dg_i[i0]],
                y=[float(event80_target_deaths)],
                z=[float(dv)],
                mode="markers",
                marker=dict(size=6, symbol="circle"),
                showlegend=False,
                hovertemplate=f"D80 | D@66={float(dv):g}<br>%{{x|%Y-%m-%d}}<extra></extra>",
            ))

    # event60 / event72 as lines parallel to D@66 axis (using reference/protocol dates)
    if event60_ref is not None:
        fig3d.add_trace(go.Scatter3d(
            x=[event60_ref, event60_ref],
            y=[float(event60_target_deaths), float(event60_target_deaths)],
            z=[z_min, z_max],
            mode="lines",
            line=dict(width=4, dash="dash"),
            name="event60",
        ))
    if event72_ref is not None:
        fig3d.add_trace(go.Scatter3d(
            x=[event72_ref, event72_ref],
            y=[float(event72_target_deaths), float(event72_target_deaths)],
            z=[z_min, z_max],
            mode="lines",
            line=dict(width=4, dash="dash"),
            name="event72",
        ))

    # D@66 diagonal at 66-out: x fixed at out_cutoff, y=z=D@66
    if out_cutoff_ref is not None and d66_subset:
        zz = np.array(d66_subset, dtype=float)
        fig3d.add_trace(go.Scatter3d(
            x=[out_cutoff_ref for _ in zz],
            y=zz,
            z=zz,
            mode="lines+markers",
            line=dict(width=5),
            marker=dict(size=3),
            name="D@66 at 66-out",
        ))

    fig3d.update_layout(
        title="Enrollment + expected deaths vs calendar date across Deaths@66",
        scene=dict(
            xaxis_title="Calendar date",
            yaxis_title="Count (enrollment / deaths)",
            zaxis_title="Deaths@66",
        ),
        legend=dict(orientation="h"),
        height=650,
    )
    st.plotly_chart(fig3d, use_container_width=True)

with tabs[1]:
    st.subheader("Study time: survivor count vs months (protocol dates as vlines)")

    t_grid = np.linspace(0.0, 240.0, 1201)
    SB = _weibull_survival_with_bg(t_grid, m_median=mB, k=kB, mu_bg_month=float(MU_BG_MONTH))
    SR = _weibull_survival_with_bg(t_grid, m_median=mR, k=kR, mu_bg_month=float(MU_BG_MONTH))

    N_bat = N_TOTAL * FRAC_BAT
    N_gps = N_TOTAL - N_bat
    N_nr = N_gps * P_NR
    N_r = N_gps - N_nr

    surv_bat_nr_study = (N_bat + N_nr) * SB
    surv_resp_study = N_r * SR
    surv_sum_study = surv_bat_nr_study + surv_resp_study

    vlines = []
    for nm, dref in [("66-out", out_cutoff_ref), ("event60", event60_ref), ("event72", event72_ref)]:
        if dref is None:
            continue
        t_ref = _approx_study_month_for_calendar_date(enroll_dates, pd.to_datetime(dref))
        if t_ref is not None:
            vlines.append((nm, float(t_ref), _fmt_date(dref)))

    deaths_study = float(N_TOTAL) - surv_sum_study
    idx80 = np.where(deaths_study >= float(event80_target_deaths))[0]
    t80 = float(t_grid[int(idx80[0])]) if len(idx80) > 0 else 60.0
    x_max = float(min(240.0, max([60.0, t80] + [t for _, t, _ in vlines])))

    mask = t_grid <= x_max
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=t_grid[mask], y=surv_bat_nr_study[mask], mode="lines", name="BAT + Non-Responders (count)"))
    fig2.add_trace(go.Scatter(x=t_grid[mask], y=surv_resp_study[mask], mode="lines", name="Responders (count)"))
    fig2.add_trace(go.Scatter(x=t_grid[mask], y=surv_sum_study[mask], mode="lines", name="Sum (count)"))

    for nm, t_ref, dstr in vlines:
        fig2.add_vline(
            x=float(t_ref),
            line_width=2,
            line_dash="dash",
            line_color="gray",
            annotation_text=f"{nm} ({dstr})",
            annotation_position="top left",
        )

    fig2.update_layout(
        title=f"Study time survival | Deaths@66={float(d66_pick):g}",
        xaxis_title="Study time (months on study)",
        yaxis_title="Survivors (count)",
        yaxis=dict(range=[0, float(N_TOTAL)]),
        xaxis=dict(range=[0, float(x_max)]),
        legend=dict(orientation="h"),
    )
    st.plotly_chart(fig2, use_container_width=True)

st.divider()

st.subheader("Raw results table (filtered by basin selection)")
df_display = _sanitize_for_arrow(df_plot)
st.dataframe(df_display, use_container_width=True)

st.download_button(
    "Download filtered results CSV",
    data=df_plot.to_csv(index=False).encode("utf-8"),
    file_name=f"{run_dir.name}_filtered_results.csv",
    mime="text/csv",
)