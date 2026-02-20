from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------
def _sorted_df(df: pd.DataFrame) -> pd.DataFrame:
    if "deaths_at_66" in df.columns:
        return df.sort_values("deaths_at_66").reset_index(drop=True)
    return df.copy()


def _iter_groups(df: pd.DataFrame, group_col: str):
    if group_col not in df.columns:
        yield None, _sorted_df(df)
        return

    groups = df[group_col].dropna().unique().tolist()
    try:
        groups = sorted(groups, key=lambda x: float(x))
    except Exception:
        groups = sorted(groups, key=lambda x: str(x))

    for g in groups:
        gdf = df[df[group_col] == g].copy()
        yield g, _sorted_df(gdf)


def _frame_label(v) -> str:
    try:
        return f"{float(v):g}"
    except Exception:
        return str(v)


def _add_d80_dt(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds:
      - d80_dt: datetime
      - d80_fmt: mm-dd-yy or 'not reached'
    """
    d = df.copy()
    if "date_80" not in d.columns:
        d["d80_dt"] = pd.NaT
        d["d80_fmt"] = "missing"
        return d

    d["d80_dt"] = pd.to_datetime(d["date_80"], errors="coerce")
    d["d80_fmt"] = d["d80_dt"].dt.strftime("%m-%d-%y")
    d["d80_fmt"] = d["d80_fmt"].fillna("not reached")
    return d


# ---------------------------------------------------------------------
# Line plots
# ---------------------------------------------------------------------
def line_params_vs_deaths66(df: pd.DataFrame, group_col: str | None = None):
    fig = go.Figure()

    if group_col is None or group_col not in df.columns:
        d = _sorted_df(df)

        if "mB" in d.columns:
            fig.add_trace(go.Scatter(x=d["deaths_at_66"], y=d["mB"], mode="lines+markers", name="mB", yaxis="y1"))
        if "mR" in d.columns:
            fig.add_trace(go.Scatter(x=d["deaths_at_66"], y=d["mR"], mode="lines+markers", name="mR", yaxis="y1"))
        if "kB" in d.columns:
            fig.add_trace(go.Scatter(x=d["deaths_at_66"], y=d["kB"], mode="lines+markers", name="kB", yaxis="y2"))
        if "kR" in d.columns:
            fig.add_trace(go.Scatter(x=d["deaths_at_66"], y=d["kR"], mode="lines+markers", name="kR", yaxis="y2"))

        if "max_hr" in d.columns:
            fig.add_trace(go.Scatter(x=d["deaths_at_66"], y=d["max_hr"], mode="lines+markers", name="HRmax", yaxis="y2"))
    else:
        for g, gdf in _iter_groups(df, group_col):
            tag = f"{group_col}={g}"
            lg = str(g)
            if "mB" in gdf.columns:
                fig.add_trace(go.Scatter(x=gdf["deaths_at_66"], y=gdf["mB"], mode="lines+markers", name=f"mB ({tag})", yaxis="y1", legendgroup=lg))
            if "mR" in gdf.columns:
                fig.add_trace(go.Scatter(x=gdf["deaths_at_66"], y=gdf["mR"], mode="lines+markers", name=f"mR ({tag})", yaxis="y1", legendgroup=lg))
            if "kB" in gdf.columns:
                fig.add_trace(go.Scatter(x=gdf["deaths_at_66"], y=gdf["kB"], mode="lines+markers", name=f"kB ({tag})", yaxis="y2", legendgroup=lg))
            if "kR" in gdf.columns:
                fig.add_trace(go.Scatter(x=gdf["deaths_at_66"], y=gdf["kR"], mode="lines+markers", name=f"kR ({tag})", yaxis="y2", legendgroup=lg))
            if "max_hr" in gdf.columns:
                fig.add_trace(go.Scatter(x=gdf["deaths_at_66"], y=gdf["max_hr"], mode="lines+markers", name=f"HRmax ({tag})", yaxis="y2", legendgroup=lg))

    fig.update_layout(
        title="Calibrated Parameters vs Deaths@66",
        xaxis=dict(title="Deaths@66 (target)"),
        yaxis=dict(title="m parameters (mB, mR)", side="left"),
        yaxis2=dict(title="k parameters (kB, kR) + HRmax", overlaying="y", side="right"),
        legend=dict(orientation="h"),
        height=450,
    )
    return fig


def line_objective_vs_deaths66(df: pd.DataFrame, group_col: str | None = None):
    if "objective" not in df.columns or "deaths_at_66" not in df.columns:
        return go.Figure()

    fig = go.Figure()

    if group_col is None or group_col not in df.columns:
        d = _sorted_df(df)
        fig.add_trace(go.Scatter(x=d["deaths_at_66"], y=d["objective"], mode="lines+markers", name="objective"))
    else:
        for g, gdf in _iter_groups(df, group_col):
            fig.add_trace(go.Scatter(x=gdf["deaths_at_66"], y=gdf["objective"], mode="lines+markers", name=f"objective ({group_col}={g})", legendgroup=str(g)))

    fig.update_layout(
        title="Objective vs Deaths@66",
        xaxis=dict(title="Deaths@66 (target)"),
        yaxis=dict(title="Objective"),
        legend=dict(orientation="h"),
        height=350,
    )
    return fig


def scatter_residuals(df: pd.DataFrame, group_col: str | None = None):
    """
    Primary: resid_out
    Fallback: first numeric resid_* column
    """
    if "deaths_at_66" not in df.columns:
        return go.Figure()

    resid_col = None
    if "resid_out" in df.columns:
        resid_col = "resid_out"
        title = "Out-anchor residual vs Deaths@66"
        y_title = "Residual (normalized)"
    else:
        cand = [c for c in df.columns if c.startswith("resid_")]
        for c in cand:
            try:
                pd.to_numeric(df[c], errors="raise")
                resid_col = c
                break
            except Exception:
                continue
        if resid_col is None:
            fig = go.Figure()
            fig.update_layout(title="Residuals (no resid_* columns found)")
            return fig
        title = f"{resid_col} vs Deaths@66"
        y_title = resid_col

    hover = [c for c in ["objective", "kB", "kR", "mB", "mR", "max_hr", "basin_rank", "basin_id", "date_80"] if c in df.columns]
    d = _add_d80_dt(df)
    if "d80_fmt" in d.columns:
        hover = [c if c != "date_80" else "d80_fmt" for c in hover]

    if group_col is not None and group_col in d.columns:
        fig = px.scatter(d, x="deaths_at_66", y=resid_col, color=group_col, hover_data=hover)
    else:
        fig = px.scatter(d, x="deaths_at_66", y=resid_col, hover_data=hover)

    fig.update_layout(title=title, xaxis_title="Deaths@66", yaxis_title=y_title)
    return fig


# ---------------------------------------------------------------------
# Basin assignment by proximity
# ---------------------------------------------------------------------
def assign_basin_ids_by_proximity(
    df: pd.DataFrame,
    bounds: dict,
    max_norm_jump: float = 0.25,
    basin_col: str = "basin_id",
) -> pd.DataFrame:
    required = {"deaths_at_66", "kB", "kR", "mB", "mR"}
    if not required.issubset(set(df.columns)):
        out = df.copy()
        out[basin_col] = 0
        return out

    d = df.copy().reset_index(drop=True)

    def norm_vec_row(r):
        return np.array(
            [
                (float(r["kB"]) - bounds["kB"][0]) / (bounds["kB"][1] - bounds["kB"][0] + 1e-12),
                (float(r["kR"]) - bounds["kR"][0]) / (bounds["kR"][1] - bounds["kR"][0] + 1e-12),
                (float(r["mB"]) - bounds["mB"][0]) / (bounds["mB"][1] - bounds["mB"][0] + 1e-12),
                (float(r["mR"]) - bounds["mR"][0]) / (bounds["mR"][1] - bounds["mR"][0] + 1e-12),
            ],
            dtype=float,
        )

    deaths = sorted(d["deaths_at_66"].dropna().unique().tolist())
    if len(deaths) == 0:
        out = d.copy()
        out[basin_col] = 0
        return out

    basin_ids = np.full(len(d), fill_value=-1, dtype=int)
    next_id = 1

    for di, death in enumerate(deaths):
        rows = d.index[d["deaths_at_66"] == death].tolist()
        if not rows:
            continue

        if "objective" in d.columns:
            rows = sorted(rows, key=lambda idx: float(d.loc[idx, "objective"]))
        else:
            rows = sorted(rows)

        if di == 0:
            for r in rows:
                basin_ids[r] = next_id
                next_id += 1
            continue

        prev_rows = d.index[d["deaths_at_66"] == deaths[di - 1]].tolist()
        prev_rows = [r for r in prev_rows if basin_ids[r] >= 0]
        prev_vecs = {r: norm_vec_row(d.loc[r]) for r in prev_rows}

        used_prev = set()

        for cur_row in rows:
            cur_vec = norm_vec_row(d.loc[cur_row])

            best_prev = None
            best_dist = None
            for pr in prev_rows:
                if pr in used_prev:
                    continue
                dist = float(np.linalg.norm(cur_vec - prev_vecs[pr]))
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best_prev = pr

            if best_prev is not None and best_dist is not None and best_dist <= float(max_norm_jump):
                basin_ids[cur_row] = basin_ids[best_prev]
                used_prev.add(best_prev)
            else:
                basin_ids[cur_row] = next_id
                next_id += 1

    out = d.copy()
    out[basin_col] = basin_ids
    return out


# ---------------------------------------------------------------------
# D80 vs Deaths@66
# ---------------------------------------------------------------------
def scatter_d80_vs_deaths(df: pd.DataFrame, color_col: str | None = "basin_rank"):
    if "date_80" not in df.columns or "deaths_at_66" not in df.columns:
        return go.Figure()

    d = _add_d80_dt(df)

    fig = px.scatter(
        d,
        x="deaths_at_66",
        y="d80_dt",
        color=(color_col if (color_col is not None and color_col in d.columns) else None),
        title="Predicted D80 vs Deaths@66",
        hover_data=[c for c in ["d80_fmt", "objective", "max_hr", "kB", "kR", "mB", "mR", "basin_rank", "basin_id"] if c in d.columns],
    )
    fig.update_yaxes(title="D80 date", tickformat="%b %d, %Y")
    fig.update_xaxes(title="Deaths@66 (target)")
    return fig


# ---------------------------------------------------------------------
# 2D animation
# ---------------------------------------------------------------------
def animated_scatter2d_over_deaths(
    df: pd.DataFrame,
    x: str,
    y: str,
    frame_col: str = "deaths_at_66",
    color: str | None = "basin_rank",
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] | None = None,
    title: str | None = None,
):
    d = df.copy()
    if title is None:
        title = f"Animated scatter: {y} vs {x} over {frame_col}"

    if frame_col in d.columns:
        d["_frame"] = d[frame_col].map(_frame_label)
    else:
        d["_frame"] = "all"

    fig = px.scatter(
        d,
        x=x,
        y=y,
        color=(color if (color is not None and color in d.columns) else None),
        animation_frame="_frame",
        hover_data=[c for c in ["deaths_at_66", "objective", "max_hr", "kB", "kR", "mB", "mR", "basin_rank", "basin_id"] if c in d.columns],
        title=title,
    )

    if x_range is not None:
        fig.update_xaxes(range=list(x_range), title=f"{x} (fixed)")
    if y_range is not None:
        fig.update_yaxes(range=list(y_range), title=f"{y} (fixed)")
    return fig


# ---------------------------------------------------------------------
# 3D combined (shade by deaths@66; BAT=Oranges, RESP=Blues)
# ---------------------------------------------------------------------
def scatter3d_combined_km(
    df: pd.DataFrame,
    z_col: str = "deaths_at_66",
    scale_mB_to_mR: bool = True,
    mR_ref_max: float = 120.0,
    mB_ref_max: float = 30.0,
    title: str = "3D combined (k,m) for both arms",
    scene_ranges: dict | None = None,
):
    needed = {"kB", "mB", "kR", "mR", z_col}
    if not needed.issubset(set(df.columns)):
        return go.Figure()

    d = df.copy()
    scale = (mR_ref_max / mB_ref_max) if scale_mB_to_mR else 1.0
    y_title = f"m (BAT scaled x{scale:g})" if scale_mB_to_mR else "m"

    z = pd.to_numeric(d[z_col], errors="coerce").to_numpy(dtype=float)
    cmin = float(np.nanmin(z)) if np.isfinite(np.nanmin(z)) else 0.0
    cmax = float(np.nanmax(z)) if np.isfinite(np.nanmax(z)) else 1.0
    if cmax <= cmin:
        cmax = cmin + 1.0

    hover_common = [c for c in ["objective", "max_hr", "basin_rank", "basin_id", "deaths_at_66", "date_80"] if c in d.columns]
    d2 = _add_d80_dt(d)
    if "d80_fmt" in d2.columns:
        hover_common = [c if c != "date_80" else "d80_fmt" for c in hover_common]

    fig = go.Figure()

    fig.add_trace(
        go.Scatter3d(
            x=d2["kB"],
            y=d2["mB"] * scale,
            z=d2[z_col],
            mode="markers",
            name="BAT",
            marker=dict(
                size=5,
                color=d2[z_col],
                cmin=cmin,
                cmax=cmax,
                colorscale="Oranges",
                showscale=False,
                opacity=0.85,
            ),
            customdata=d2[hover_common].to_numpy() if hover_common else None,
            hovertemplate=(
                "ARM=BAT<br>"
                "k=%{x:.4g}<br>"
                "m=%{y:.4g}<br>"
                f"{z_col}=%{{z:.4g}}<br>"
                + "".join([f"{c}=%{{customdata[{i}]}}<br>" for i, c in enumerate(hover_common)])
                + "<extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=d2["kR"],
            y=d2["mR"],
            z=d2[z_col],
            mode="markers",
            name="RESP",
            marker=dict(
                size=5,
                color=d2[z_col],
                cmin=cmin,
                cmax=cmax,
                colorscale="Blues",
                showscale=True,
                colorbar=dict(title=str(z_col)),
                opacity=0.85,
            ),
            customdata=d2[hover_common].to_numpy() if hover_common else None,
            hovertemplate=(
                "ARM=RESP<br>"
                "k=%{x:.4g}<br>"
                "m=%{y:.4g}<br>"
                f"{z_col}=%{{z:.4g}}<br>"
                + "".join([f"{c}=%{{customdata[{i}]}}<br>" for i, c in enumerate(hover_common)])
                + "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="k (BAT kB / RESP kR)",
            yaxis_title=y_title,
            zaxis_title=z_col,
        ),
        height=700,
    )

    if scene_ranges:
        if "x" in scene_ranges:
            fig.update_layout(scene=dict(xaxis=dict(range=list(scene_ranges["x"]))))
        if "y" in scene_ranges:
            fig.update_layout(scene=dict(yaxis=dict(range=list(scene_ranges["y"]))))
        if "z" in scene_ranges:
            fig.update_layout(scene=dict(zaxis=dict(range=list(scene_ranges["z"]))))

    return fig


# ---------------------------------------------------------------------
# 3D animated (fixes hover formatting bug by avoiding %-formatting entirely)
# ---------------------------------------------------------------------
def animated_scatter3d_d80_over_deaths(
    df: pd.DataFrame,
    frame_col: str = "deaths_at_66",
    scale_mB_to_mR: bool = True,
    mR_ref_max: float = 120.0,
    mB_ref_max: float = 30.0,
    x_range: tuple[float, float] = (0.0, 3.5),
    y_range: tuple[float, float] = (0.0, 120.0),
    title: str | None = None,
):
    needed = {"kB", "mB", "kR", "mR", "date_80"}
    if not needed.issubset(set(df.columns)):
        return go.Figure()

    d = _add_d80_dt(df)

    d = d.copy()
    d["_z"] = pd.to_datetime(d["date_80"], errors="coerce").map(lambda x: float(x.toordinal()) if pd.notna(x) else np.nan)

    scale = (mR_ref_max / mB_ref_max) if scale_mB_to_mR else 1.0
    y_title = f"m (BAT scaled x{scale:g})" if scale_mB_to_mR else "m"

    if frame_col not in d.columns:
        d["_frame"] = "all"
    else:
        d["_frame"] = d[frame_col].map(_frame_label)

    cvals = pd.to_numeric(d[frame_col], errors="coerce") if frame_col in d.columns else pd.Series([0.0] * len(d))
    cmin = float(np.nanmin(cvals.to_numpy(dtype=float))) if len(cvals) else 0.0
    cmax = float(np.nanmax(cvals.to_numpy(dtype=float))) if len(cvals) else 1.0
    if cmax <= cmin:
        cmax = cmin + 1.0

    frames = sorted(
        d["_frame"].dropna().unique().tolist(),
        key=lambda x: float(x) if str(x).replace(".", "", 1).isdigit() else str(x),
    )

    hover_cols = [c for c in ["objective", "max_hr", "basin_rank", "basin_id", "deaths_at_66", "d80_fmt"] if c in d.columns]

    def _mk_trace(sub: pd.DataFrame, arm: str, show_scale: bool):
        if arm == "BAT":
            x = sub["kB"]
            y = sub["mB"] * scale
            colorscale = "Oranges"
        else:
            x = sub["kR"]
            y = sub["mR"]
            colorscale = "Blues"

        custom = sub[hover_cols].to_numpy() if hover_cols else None

        hover_lines = [f"ARM={arm}", "k=%{x:.4g}", "m=%{y:.4g}"]
        if "d80_fmt" in hover_cols:
            idx = hover_cols.index("d80_fmt")
            # IMPORTANT: escape braces for Plotly tokens by doubling them in f-strings
            hover_lines.append(f"D80=%{{customdata[{idx}]}}")
        for i, c in enumerate(hover_cols):
            if c == "d80_fmt":
                continue
            hover_lines.append(f"{c}=%{{customdata[{i}]}}")
        hovertemplate = "<br>".join(hover_lines) + "<extra></extra>"

        return go.Scatter3d(
            x=x,
            y=y,
            z=sub["_z"],
            mode="markers",
            name=arm,
            marker=dict(
                size=5,
                color=sub[frame_col] if frame_col in sub.columns else 0.0,
                cmin=cmin,
                cmax=cmax,
                colorscale=colorscale,
                showscale=show_scale,
                colorbar=dict(title=str(frame_col)) if show_scale else None,
                opacity=0.9,
            ),
            customdata=custom,
            hovertemplate=hovertemplate,
        )

    if title is None:
        title = f"3D animated: shade by {frame_col}; BAT oranges / RESP blues"

    init = d[d["_frame"] == frames[0]].copy() if frames else d.copy()

    fig = go.Figure()
    fig.add_trace(_mk_trace(init, "BAT", show_scale=False))
    fig.add_trace(_mk_trace(init, "RESP", show_scale=True))

    fig_frames = []
    for fr in frames:
        sub = d[d["_frame"] == fr].copy()
        fig_frames.append(go.Frame(name=str(fr), data=[_mk_trace(sub, "BAT", False), _mk_trace(sub, "RESP", True)]))
    fig.frames = fig_frames

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis=dict(title="k (fixed)", range=list(x_range)),
            yaxis=dict(title=f"{y_title} (fixed)", range=list(y_range)),
            zaxis=dict(title="D80 (ordinal; see hover)"),
        ),
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0.05,
                y=1.08,
                xanchor="left",
                yanchor="top",
                buttons=[
                    dict(label="Play", method="animate", args=[None, {"frame": {"duration": 400, "redraw": True}, "fromcurrent": True}]),
                    dict(label="Pause", method="animate", args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]),
                ],
            )
        ],
        sliders=[
            dict(
                active=0,
                x=0.05,
                y=1.02,
                xanchor="left",
                yanchor="top",
                len=0.9,
                pad=dict(t=0, b=10),
                steps=[dict(label=str(fr), method="animate", args=[[str(fr)], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}]) for fr in frames],
            )
        ],
        height=700,
    )

    return fig


# ---------------------------------------------------------------------
# Survival surfaces in survivor COUNTS, mixture-correct
# ---------------------------------------------------------------------
def _survival_weibull_with_mu(t: np.ndarray, k: float, lam: float, mu: float) -> np.ndarray:
    return np.exp(-((t / lam) ** k + mu * t))


def survival_surface_for_basin(
    df: pd.DataFrame,
    basin_value: int,
    basin_col: str = "basin_rank",
    arm: str = "RESP",  # "BAT", "RESP", "GPS", "SUM", "COMBINED"
    death_col: str = "deaths_at_66",
    t_max: float = 60.0,
    dt: float = 1.0,
    title: str | None = None,
    N_total: int | None = None,
    frac_bat: float = 0.5,
    frac_gps_nonresp: float = 0.20,
):
    if basin_col not in df.columns:
        return go.Figure()

    d = df[df[basin_col] == basin_value].copy()
    if len(d) == 0 or death_col not in d.columns:
        return go.Figure()

    from regal.model.survival import lambda_from_median
    from regal.model.survival_floor import MU_BG_MONTH

    d = d.sort_values(death_col)

    if N_total is None:
        if "N" in df.columns and len(df):
            try:
                N_total = int(df["N"].iloc[0])
            except Exception:
                N_total = 100
        else:
            N_total = 100

    frac_bat = max(0.0, min(1.0, float(frac_bat)))
    frac_gps_nonresp = max(0.0, min(1.0, float(frac_gps_nonresp)))

    N_bat = float(N_total) * frac_bat
    N_gps = float(N_total) * (1.0 - frac_bat)
    N_resp = N_gps * (1.0 - frac_gps_nonresp)
    N_gps_nonresp = N_gps * frac_gps_nonresp

    t = np.arange(0.0, float(t_max) + 1e-12, float(dt))
    t_safe = np.maximum(t, 1e-9)
    y = d[death_col].to_numpy(dtype=float)

    def _S_arm(row, which: str) -> np.ndarray:
        if which.upper() == "BAT":
            k = float(row["kB"])
            m = float(row["mB"])
        else:
            k = float(row["kR"])
            m = float(row["mR"])
        lam = float(lambda_from_median(m, k))
        return _survival_weibull_with_mu(t_safe, k, lam, float(MU_BG_MONTH))

    def _Z_counts(mode: str) -> np.ndarray:
        Z = []
        for _, row in d.iterrows():
            S_b = _S_arm(row, "BAT")
            S_r = _S_arm(row, "RESP")

            if mode == "BAT":
                Z.append(N_bat * S_b)
            elif mode == "RESP":
                Z.append(N_resp * S_r)
            elif mode == "GPS":
                Z.append(N_gps_nonresp * S_b + N_resp * S_r)
            elif mode == "SUM":
                Z.append(N_bat * S_b + (N_gps_nonresp * S_b + N_resp * S_r))
            else:
                Z.append(N_gps_nonresp * S_b + N_resp * S_r)

        return np.array(Z, dtype=float)

    arm_u = str(arm).upper()
    if title is None:
        title = f"Survivor surface | {basin_col}={basin_value} | arm={arm_u}"

    fig = go.Figure()

    if arm_u == "COMBINED":
        Z_bat = _Z_counts("BAT")
        Z_gps = _Z_counts("GPS")
        fig.add_trace(go.Surface(x=t, y=y, z=Z_bat, name="BAT", showscale=False, opacity=0.85))
        fig.add_trace(go.Surface(x=t, y=y, z=Z_gps, name="GPS", showscale=True, opacity=0.65))
        z_title = "Survivors (counts)"
    elif arm_u == "SUM":
        Z = _Z_counts("SUM")
        fig.add_trace(go.Surface(x=t, y=y, z=Z, showscale=True))
        z_title = "Survivors (TOTAL)"
    elif arm_u == "GPS":
        Z = _Z_counts("GPS")
        fig.add_trace(go.Surface(x=t, y=y, z=Z, showscale=True))
        z_title = "Survivors (GPS overall)"
    elif arm_u == "BAT":
        Z = _Z_counts("BAT")
        fig.add_trace(go.Surface(x=t, y=y, z=Z, showscale=True))
        z_title = "Survivors (BAT)"
    else:
        Z = _Z_counts("RESP")
        fig.add_trace(go.Surface(x=t, y=y, z=Z, showscale=True))
        z_title = "Survivors (RESP)"

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="Time (months)",
            yaxis_title="Deaths@66",
            zaxis_title=z_title,
        ),
        height=700,
    )
    return fig
