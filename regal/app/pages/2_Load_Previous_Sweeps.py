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
    from regal.model.invert_curve import calendar_death_curve, expected_deaths_by_date
except Exception:
    calendar_death_curve = None
    expected_deaths_by_date = None

try:
    from regal.model.survival_floor import MU_BG_MONTH, mu_bg_month_from_avg_age
except Exception:
    MU_BG_MONTH = 0.0006528842140489997  # fallback

    def mu_bg_month_from_avg_age(avg_age: float, **_) -> float:  # type: ignore
        return float(MU_BG_MONTH)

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

    # Streamlit's Arrow conversion can choke on nested objects; stringify remaining object cols
    for c in out.columns:
        if out[c].dtype == "object":
            try:
                out[c] = out[c].astype(str)
            except Exception:
                pass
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

@st.cache_data(show_spinner=False, max_entries=64)
def _build_3d_surfaces_cached(
    run_key: str,
    d66_subset: tuple[float, ...],
    grid_dates_iso: tuple[str, ...],
    include_arm: bool,
    # per-slice params (same order as d66_subset)
    kB_seq: tuple[float, ...],
    kR_seq: tuple[float, ...],
    mB_seq: tuple[float, ...],
    mR_seq: tuple[float, ...],
    # model config
    seasonality_params_json: str,
    seasonal_stress: bool,
) -> dict:
    """
    Returns dict with keys: Z_total, Z_bat, Z_gps
    Arrays are shape (len(d66_subset), len(grid_dates_iso)).
    Cached so UI-only changes (opacity, camera, etc.) don't recompute.
    """
    if expected_deaths_by_date is None:
        return {"Z_total": None, "Z_bat": None, "Z_gps": None}

    seasonality_params = json.loads(seasonality_params_json) if seasonality_params_json else {}
    x_dates = pd.to_datetime(list(grid_dates_iso))
    grid_list = list(x_dates.to_pydatetime())

    # Build patients inside cache to keep keying simple and deterministic
    patients_tmp = build_patients(int(N_TOTAL), milestones).copy()
    patients_tmp["rand_date"] = pd.to_datetime(patients_tmp["rand_date"], errors="coerce")

    if include_arm and ("arm" in patients_tmp.columns):
        bat_pat = patients_tmp[patients_tmp["arm"].astype(str) == "BAT"].copy()
        gps_pat = patients_tmp[patients_tmp["arm"].astype(str) != "BAT"].copy()
    else:
        bat_pat = None
        gps_pat = None

    Z_total = np.full((len(d66_subset), len(x_dates)), np.nan, dtype=float)
    Z_bat = np.full_like(Z_total, np.nan) if include_arm else None
    Z_gps = np.full_like(Z_total, np.nan) if include_arm else None

    for i in range(len(d66_subset)):
        kB_i = float(kB_seq[i]); kR_i = float(kR_seq[i]); mB_i = float(mB_seq[i]); mR_i = float(mR_seq[i])

        Z_total[i, :] = np.asarray(
            expected_deaths_by_date(
                patients_tmp,
                grid_list,
                kB=kB_i, kR=kR_i, mB=mB_i, mR=mR_i,
                seasonality=seasonality_params,
                seasonal_stress_test=seasonal_stress,
            ),
            dtype=float,
        )

        if include_arm and (bat_pat is not None) and (gps_pat is not None):
            Z_bat[i, :] = np.asarray(
                expected_deaths_by_date(
                    bat_pat,
                    grid_list,
                    kB=kB_i, kR=kR_i, mB=mB_i, mR=mR_i,
                    seasonality=seasonality_params,
                    seasonal_stress_test=seasonal_stress,
                ),
                dtype=float,
            )
            Z_gps[i, :] = np.asarray(
                expected_deaths_by_date(
                    gps_pat,
                    grid_list,
                    kB=kB_i, kR=kR_i, mB=mB_i, mR=mR_i,
                    seasonality=seasonality_params,
                    seasonal_stress_test=seasonal_stress,
                ),
                dtype=float,
            )

    return {"Z_total": Z_total, "Z_bat": Z_bat, "Z_gps": Z_gps}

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

run_dirs = sorted([p for p in RUNS_ROOT.iterdir() if p.is_dir()], key=lambda p: p.name)
if len(run_dirs) == 0:
    st.info("No run directories found in data/output/runs.")
    st.stop()

with st.sidebar:
    st.header("Run selection")
    run_dir = st.selectbox("Select run folder", options=run_dirs, index=len(run_dirs) - 1, format_func=lambda p: p.name)

    show_manifest = st.checkbox("Show run_manifest.json", value=False)

manifest_path = run_dir / "run_manifest.json"
manifest = _read_json(manifest_path) if manifest_path.exists() else {}

if show_manifest:
    st.markdown("**run_manifest.json**")
    st.json(manifest)

# Load results (csv or parquet)
results_parquet = run_dir / "results.parquet"
results_csv = run_dir / "results.csv"
if results_parquet.exists():
    df = _load_df(results_parquet)
elif results_csv.exists():
    df = _load_df(results_csv)
else:
    st.error("No results.csv or results.parquet found in run folder.")
    st.stop()

if df is None or len(df) == 0:
    st.error("Results are empty.")
    st.stop()

df_plot = df.copy()

# Basin selection controls (if present)
basin_col = None
for c in ["basin_rank", "basin", "basin_id"]:
    if c in df_plot.columns:
        basin_col = c
        break

if basin_col:
    basins = sorted(pd.Series(df_plot[basin_col]).dropna().unique().tolist())
    with st.sidebar:
        st.header("Filters")
        basin_sel = st.multiselect("Select basins", options=basins, default=basins[:1] if basins else [])
    if basin_sel:
        df_plot = df_plot[df_plot[basin_col].isin(basin_sel)].copy()
else:
    basin_sel = []
    with st.sidebar:
        st.info("No basin column found; basin filtering disabled.")

st.title("Load Previous Sweeps")
st.subheader("Sweep summary")

# Read run metadata for tracking (job.json written by Home.py)
job_path = run_dir / "job.json"
job = _read_json(job_path) if job_path.exists() else {}
avg_age = job.get("avg_age", None)
mu_bg = None
if avg_age is not None:
    try:
        mu_bg = float(mu_bg_month_from_avg_age(float(avg_age)))
    except Exception:
        mu_bg = None

c1, c2, c3, c4, c5, c6 = st.columns([1, 1, 1, 1, 1, 2])
with c1:
    st.metric("Rows", int(len(df_plot)))
with c2:
    st.metric("Basins", int(len(df_plot[basin_col].unique())) if basin_col else "—")
with c3:
    st.metric("Run folder", run_dir.name)
with c4:
    st.metric("Avg age", f"{int(avg_age)}" if avg_age is not None else "—")
with c5:
    st.metric("mu_bg (1/mo)", f"{mu_bg:.6g}" if mu_bg is not None else "—")
with c6:
    st.write("Manifest:")
    st.json(manifest)

st.divider()

# Objective + params plots (if available)
st.subheader("Objective / parameter diagnostics")

if line_objective_vs_deaths66 is not None:
    try:
        fig = line_objective_vs_deaths66(df_plot)
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.info(f"Objective plot unavailable: {e}")

if line_params_vs_deaths66 is not None:
    try:
        fig = line_params_vs_deaths66(df_plot)
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.info(f"Params plot unavailable: {e}")

c_diag1, c_diag2 = st.columns(2)
with c_diag1:
    if scatter_residuals is not None:
        try:
            fig = scatter_residuals(df_plot)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.info(f"Residual scatter unavailable: {e}")

with c_diag2:
    if scatter_d80_vs_deaths is not None:
        try:
            fig = scatter_d80_vs_deaths(df_plot)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.info(f"D80 scatter unavailable: {e}")

st.subheader("3D scatter: combined (k,m) vs Deaths@66 (filtered by basin selection)")
if scatter3d_combined_km is not None:
    try:
        fig3 = scatter3d_combined_km(df_plot)
        st.plotly_chart(fig3, use_container_width=True)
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
def _map_abs_to_repo(p: Path) -> Path:
    """Map captured absolute paths from prior machines into this repo checkout when possible."""
    try:
        s = str(p).replace("\\", "/")
        # Prefer to remap anything that contains "/data/" to REPO_ROOT/data/<rest>
        marker = "/data/"
        if marker in s:
            rel = s.split(marker, 1)[1]  # e.g. "interim/inputs_extracted.json"
            return (REPO_ROOT / "data" / rel).resolve()
    except Exception:
        pass
    return p

inputs_payload = None
inputs_path_raw = manifest.get("inputs_path", None)

inputs_candidates: list[Path] = []
if inputs_path_raw:
    inputs_candidates.append(_map_abs_to_repo(Path(inputs_path_raw)))

# fallbacks (useful if manifest is incomplete)
inputs_candidates += [
    run_dir / "inputs.json",
    REPO_ROOT / "data" / "interim" / "inputs_extracted.json",
]

inputs_path = next((p for p in inputs_candidates if p.exists()), None)
if inputs_path is not None:
    inputs_payload = _read_json(inputs_path)

milestones = None
if inputs_payload and "milestones" in inputs_payload:
    try:
        milestones = [(pd.to_datetime(d).to_pydatetime(), float(n)) for d, n in inputs_payload["milestones"]]
    except Exception:
        milestones = None

if milestones is None:
    st.warning(
        "Calendar-time curve needs accrual milestones. Could not read milestones for this run. "
        f"Checked inputs at: {', '.join(str(p) for p in inputs_candidates)}"
    )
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

    extend_months = st.slider(
        "Extend horizon (months)",
        min_value=0,
        max_value=360,
        value=0,
        step=6,
        help="Extends the calendar-time survival curve and the 3D surfaces beyond the default grid.",
    )

    def _extend_daily_grid(base_dates: pd.Series | pd.DatetimeIndex, extra_months: int) -> pd.DatetimeIndex:
        base = pd.to_datetime(base_dates)
        if int(extra_months) <= 0:
            return pd.DatetimeIndex(base)
        extra_days = int(round(float(extra_months) * _MONTH_DAYS))
        end = pd.to_datetime(base.max()) + pd.Timedelta(days=extra_days)
        return pd.date_range(start=pd.to_datetime(base.min()), end=end, freq="D")

    # Extended grid + total deaths for the selected Deaths@66 solution
    date_grid_cal_ext = _extend_daily_grid(date_grid_cal, int(extend_months))

    if int(extend_months) > 0 and expected_deaths_by_date is not None:
        deaths_total_ext = np.asarray(
            expected_deaths_by_date(
                patients_tmp,
                list(date_grid_cal_ext.to_pydatetime()),
                kB=kB, kR=kR, mB=mB, mR=mR,
                seasonality=seasonality_params,
                seasonal_stress_test=seasonal_stress,
            ),
            dtype=float,
        )
    else:
        # fall back to the curve returned by calendar_death_curve
        date_grid_cal_ext = pd.to_datetime(date_grid_cal)
        deaths_total_ext = np.asarray(deaths_total, dtype=float)

    surv_total_ext = float(N_TOTAL) - deaths_total_ext

    # Milestone dates (modeled from selected D@66)
    event60_model = _modeled_date_for_deaths(date_grid_cal_ext, deaths_total_ext, event60_target_deaths)
    event72_model = _modeled_date_for_deaths(date_grid_cal_ext, deaths_total_ext, event72_target_deaths)
    resid60 = _days_residual(event60_model, event60_ref)
    resid72 = _days_residual(event72_model, event72_ref)

    # -------------------------
    # Survival plot (total)
    # -------------------------
    fig_surv = go.Figure()
    fig_surv.add_trace(go.Scatter(
        x=date_grid_cal_ext, y=surv_total_ext, mode="lines",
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
        mod_text.append(
            f"event60 modeled: {_fmt_date(event60_model)}" + (f" | resid={resid60}d" if resid60 is not None else "")
        )
    if event72_model is not None:
        mod_x.append(event72_model)
        mod_y.append(float(N_TOTAL) - float(event72_target_deaths))
        mod_text.append(
            f"event72 modeled: {_fmt_date(event72_model)}" + (f" | resid={resid72}d" if resid72 is not None else "")
        )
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

    # -------------------------
    # Enrollment and events (2D)
    # -------------------------
    st.subheader("Enrollment and events vs calendar date (true-to-world)")

    show_arm_events = st.checkbox(
        "Show arm-specific events (2D)",
        value=False,
        help="Adds BAT vs GPS expected cumulative deaths to the 2D chart. Enrollment remains total only.",
    )

    enroll_series = pd.to_datetime(enroll_dates).dropna().sort_values().to_numpy(dtype="datetime64[ns]")
    grid_np = pd.to_datetime(date_grid_cal_ext).to_numpy(dtype="datetime64[ns]")
    enroll_counts_ext = (enroll_series[:, None] <= grid_np[None, :]).sum(axis=0).astype(float)

    fig_ev = go.Figure()
    fig_ev.add_trace(go.Scatter(
        x=date_grid_cal_ext,
        y=enroll_counts_ext,
        mode="lines",
        name="Cumulative enrollment",
    ))
    fig_ev.add_trace(go.Scatter(
        x=date_grid_cal_ext,
        y=deaths_total_ext,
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

        deaths_bat = _align_curve_to_grid(dg_b, np.asarray(d_b, dtype=float), date_grid_cal_ext)
        deaths_gps = _align_curve_to_grid(dg_g, np.asarray(d_g, dtype=float), date_grid_cal_ext)

        fig_ev.add_trace(go.Scatter(
            x=date_grid_cal_ext,
            y=deaths_gps,
            mode="lines",
            name="Deaths (GPS)",
            line=dict(color="darkorange", width=2),
        ))
        fig_ev.add_trace(go.Scatter(
            x=date_grid_cal_ext,
            y=deaths_bat,
            mode="lines",
            name="Deaths (BAT)",
            line=dict(color="orange", width=2, dash="dot"),
        ))

        diff = deaths_total_ext - (deaths_bat + deaths_gps)
        st.caption(f"Additivity check (2D): max |total − (BAT+GPS)| = {float(np.max(np.abs(diff))):.6g}")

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

    # -------------------------
    # 3D: enrollment/events vs calendar time vs D@66 (as surfaces)
    # -------------------------
    st.subheader("3D: enrollment + events vs calendar date across Deaths@66")

    c3a, c3b, c3c, c3d = st.columns([1, 1, 1, 1])
    with c3a:
        max_d66 = st.slider(
            "Number of Deaths@66 curves (3D)",
            min_value=3,
            max_value=max(3, len(d66_values)),
            value=min(10, len(d66_values)),
            step=1,
            help="Upper bound is the number of Deaths@66 iterations available in this sweep.",
        )
    with c3b:
        include_arm_death_surfaces = st.toggle(
            "Include arm death surfaces",
            value=False,
            help="Adds BAT and GPS death surfaces (no arm accrual surfaces).",
        )
    with c3c:
        accrual_opacity = st.slider(
            "Accrual surface opacity",
            min_value=0.02,
            max_value=0.50,
            value=0.10,
            step=0.02,
            help="Overall accrual surface is intended to be more transparent than the deaths surfaces.",
        )
    with c3d:
        death_op_total = st.slider(
            "Deaths opacity (Total)",
            min_value=0.10,
            max_value=0.95,
            value=0.65,
            step=0.05,
        )

    c3e, c3f = st.columns([1, 1])
    with c3e:
        death_op_gps = st.slider(
            "Deaths opacity (GPS)",
            min_value=0.05,
            max_value=0.95,
            value=min(0.55, float(death_op_total)),
            step=0.05,
            disabled=not include_arm_death_surfaces,
        )
    with c3f:
        death_op_bat = st.slider(
            "Deaths opacity (BAT)",
            min_value=0.05,
            max_value=0.95,
            value=min(0.55, float(death_op_total)),
            step=0.05,
            disabled=not include_arm_death_surfaces,
        )

    # choose subset (best objective per D@66 if available)
    if "objective" in df_plot.columns:
        best = df_plot.groupby("deaths_at_66", as_index=False)["objective"].min().sort_values("objective")
        d66_subset = [float(x) for x in best["deaths_at_66"].tolist()][: int(max_d66)]
    else:
        d66_subset = d66_values[: int(max_d66)]

    # after you build d66_subset and y_d66 and fill Z_* ...




    if not d66_subset:
        st.info("No Deaths@66 values available for the 3D view under the current filters.")
    else:
        # enforce monotonic Deaths@66 ordering for surface stability
        y_d66 = np.sort(np.asarray(d66_subset, dtype=float))
        y_min = float(np.min(y_d66))
        y_max = float(np.max(y_d66))

        x_dates = pd.to_datetime(date_grid_cal_ext)
        grid_list = list(x_dates.to_pydatetime())

        # Enrollment surface: replicate enrollment curve over all D@66 slices
        Z_enroll = np.tile(enroll_counts_ext[None, :], (len(y_d66), 1))


        # Build param sequences in the same order as y_d66
        kB_seq, kR_seq, mB_seq, mR_seq = [], [], [], []
        for dv in y_d66:
            rr = _rep_row_for_d66(float(dv))
            kB_seq.append(float(rr["kB"]))
            kR_seq.append(float(rr["kR"]))
            mB_seq.append(float(rr["mB"]))
            mR_seq.append(float(rr["mR"]))

        cache_out = _build_3d_surfaces_cached(
            run_key=str(run_dir),
            d66_subset=tuple(float(v) for v in y_d66),
            grid_dates_iso=tuple(pd.to_datetime(x_dates).strftime("%Y-%m-%d").tolist()),
            include_arm=bool(include_arm_death_surfaces),
            kB_seq=tuple(kB_seq),
            kR_seq=tuple(kR_seq),
            mB_seq=tuple(mB_seq),
            mR_seq=tuple(mR_seq),
            seasonality_params_json=json.dumps(seasonality_params, sort_keys=True),
            seasonal_stress=bool(seasonal_stress),
        )

        Z_total = cache_out["Z_total"]
        Z_bat = cache_out["Z_bat"]
        Z_gps = cache_out["Z_gps"]

        # --- surface stabilization ---
        valid = np.isfinite(Z_total).any(axis=1)
        y_d66 = y_d66[valid]
        Z_enroll = Z_enroll[valid, :]
        Z_total = Z_total[valid, :]
        if Z_bat is not None:
            Z_bat = Z_bat[valid, :]
        if Z_gps is not None:
            Z_gps = Z_gps[valid, :]

        fig3d = go.Figure()

        fig3d.add_trace(go.Surface(
            x=x_dates,
            y=y_d66,
            z=Z_enroll,
            opacity=float(accrual_opacity),
            showscale=False,
            name="Enrollment surface",
            hovertemplate="Enroll=%{z:.0f}<br>%{x|%Y-%m-%d}<br>D@66=%{y:g}<extra></extra>",
        ))

        fig3d.add_trace(go.Surface(
            x=x_dates,
            y=y_d66,
            z=Z_total,
            opacity=float(death_op_total),
            showscale=False,
            colorscale="Reds",
            name="Deaths surface (total)",
            hovertemplate="Deaths=%{z:.1f}<br>%{x|%Y-%m-%d}<br>D@66=%{y:g}<extra></extra>",
        ))

        if include_arm_death_surfaces and (Z_bat is not None) and (Z_gps is not None):
            fig3d.add_trace(go.Surface(
                x=x_dates,
                y=y_d66,
                z=Z_gps,
                opacity=float(death_op_gps),
                showscale=False,
                colorscale="Blues",
                name="Deaths surface (GPS)",
                hovertemplate="GPS deaths=%{z:.1f}<br>%{x|%Y-%m-%d}<br>D@66=%{y:g}<extra></extra>",
            ))
            fig3d.add_trace(go.Surface(
                x=x_dates,
                y=y_d66,
                z=Z_bat,
                opacity=float(death_op_bat),
                showscale=False,
                colorscale="Greens",
                name="Deaths surface (BAT)",
                hovertemplate="BAT deaths=%{z:.1f}<br>%{x|%Y-%m-%d}<br>D@66=%{y:g}<extra></extra>",
            ))

            # D80 markers for each D@66 slice (from total deaths surface)
            xs80, ys80, zs80 = [], [], []
            for i in range(len(y_d66)):
                rowz = Z_total[i, :]
                if not np.isfinite(rowz).any():
                    continue
                idx = np.where(rowz >= float(event80_target_deaths))[0]
                if len(idx) == 0:
                    continue
                j = int(idx[0])
                xs80.append(x_dates[j])
                ys80.append(float(y_d66[i]))
                zs80.append(float(event80_target_deaths))

            if xs80:
                fig3d.add_trace(go.Scatter3d(
                    x=xs80,
                    y=ys80,
                    z=zs80,
                    mode="markers",
                    marker=dict(size=4),
                    name="D80 points",
                    hovertemplate="D80<br>%{x|%Y-%m-%d}<br>D@66=%{y:g}<extra></extra>",
                ))


            # event60 / event72 reference lines (thicker, like D@66 line)
            if event60_ref is not None:
                fig3d.add_trace(go.Scatter3d(
                    x=[event60_ref, event60_ref],
                    y=[y_min, y_max],
                    z=[float(event60_target_deaths), float(event60_target_deaths)],
                    mode="lines",
                    line=dict(width=7),
                    name="event60",
                ))
            if event72_ref is not None:
                fig3d.add_trace(go.Scatter3d(
                    x=[event72_ref, event72_ref],
                    y=[y_min, y_max],
                    z=[float(event72_target_deaths), float(event72_target_deaths)],
                    mode="lines",
                    line=dict(width=7),
                    name="event72",
                ))

            # D@66 diagonal at 66-out: x fixed at out_cutoff, y=D@66, z=D@66 (deaths count)
            if out_cutoff_ref is not None and len(y_d66) > 0:
                fig3d.add_trace(go.Scatter3d(
                    x=[out_cutoff_ref for _ in y_d66],
                    y=y_d66,
                    z=y_d66,
                    mode="lines+markers",
                    line=dict(width=5),
                    marker=dict(size=3),
                    name="D@66 at 66-out",
                ))

            fig3d.update_layout(
                title="Enrollment + expected deaths (surfaces) vs calendar date across Deaths@66",
                scene=dict(
                    xaxis_title="Calendar date",
                    yaxis_title="Deaths@66",
                    zaxis_title="Count (enrollment / deaths)",
                    aspectmode="data",
                ),
                scene_dragmode="orbit",
                legend=dict(orientation="h"),
                height=700,
                uirevision="calendar_3d_surfaces",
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
st.subheader("Raw results table (filtered)")

df_display = _sanitize_for_arrow(df_plot)
st.dataframe(df_display, use_container_width=True)

st.download_button(
    "Download filtered results CSV",
    data=df_plot.to_csv(index=False).encode("utf-8"),
    file_name=f"{run_dir.name}_filtered_results.csv",
    mime="text/csv",
)