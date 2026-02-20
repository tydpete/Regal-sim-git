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


def _add_d80_ordinal(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds:
      - d80_dt: datetime
      - d80_ord: ordinal float (NaN if not reached)
      - d80_fmt: mm-dd-yy or 'not reached'
    """
    d = df.copy()
    if "date_80" not in d.columns:
        d["d80_dt"] = pd.NaT
        d["d80_ord"] = np.nan
        d["d80_fmt"] = "missing"
        return d

    d["d80_dt"] = pd.to_datetime(d["date_80"], errors="coerce")
    d["d80_ord"] = d["d80_dt"].map(lambda x: float(x.toordinal()) if pd.notna(x) else np.nan)
    d["d80_fmt"] = d["d80_dt"].dt.strftime("%m-%d-%y")
    d["d80_fmt"] = d["d80_fmt"].fillna("not reached")
    return d


# ---------------------------------------------------------------------
# Existing plots (line charts) with optional grouping
# ---------------------------------------------------------------------
def line_params_vs_deaths66(df: pd.DataFrame, group_col: str | None = None):
    fig = go.Figure()

    if group_col is None or group_col not in df.columns:
        d = _sorted_df(df)

        fig.add_trace(go.Scatter(x=d["deaths_at_66"], y=d["mB"], mode="lines+markers", name="mB", yaxis="y1"))
        fig.add_trace(go.Scatter(x=d["deaths_at_66"], y=d["mR"], mode="lines+markers", name="mR", yaxis="y1"))
        fig.add_trace(go.Scatter(x=d["deaths_at_66"], y=d["kB"], mode="lines+markers", name="kB", yaxis="y2"))
        fig.add_trace(go.Scatter(x=d["deaths_at_66"], y=d["kR"], mode="lines+markers", name="kR", yaxis="y2"))

        if "max_hr" in d.columns:
            fig.add_trace(go.Scatter(x=d["deaths_at_66"], y=d["max_hr"], mode="lines+markers", name="HRmax", yaxis="y2"))
    else:
        for g, gdf in _iter_groups(df, group_col):
            tag = f"{group_col}={g}"
            if "mB" in gdf.columns:
                fig.add_trace(go.Scatter(x=gdf["deaths_at_66"], y=gdf["mB"], mode="lines+markers", name=f"mB ({tag})", yaxis="y1", legendgroup=str(g)))
            if "mR" in gdf.columns:
                fig.add_trace(go.Scatter(x=gdf["deaths_at_66"], y=gdf["mR"], mode="lines+markers", name=f"mR ({tag})", yaxis="y1", legendgroup=str(g)))
            if "kB" in gdf.columns:
                fig.add_trace(go.Scatter(x=gdf["deaths_at_66"], y=gdf["kB"], mode="lines+markers", name=f"kB ({tag})", yaxis="y2", legendgroup=str(g)))
            if "kR" in gdf.columns:
                fig.add_trace(go.Scatter(x=gdf["deaths_at_66"], y=gdf["kR"], mode="lines+markers", name=f"kR ({tag})", yaxis="y2", legendgroup=str(g)))
            if "max_hr" in gdf.columns:
                fig.add_trace(go.Scatter(x=gdf["deaths_at_66"], y=gdf["max_hr"], mode="lines+markers", name=f"HRmax ({tag})", yaxis="y2", legendgroup=str(g)))

    fig.update_layout(
        title="Calibrated Parameters vs Deaths@66",
        xaxis=dict(title="Deaths@66 (target)"),
        yaxis=dict(title="m parameters (mB, mR)", side="left"),
        yaxis2=dict(title="k parameters (kB, kR) + HRmax", overlaying="y", side="right"),
        legend=dict(x=0.01, y=0.99),
    )
    return fig


def line_objective_vs_deaths66(df: pd.DataFrame, group_col: str | None = None):
    fig = go.Figure()

    if group_col is None or group_col not in df.columns:
        d = _sorted_df(df)
        if "objective" in d.columns:
            fig.add_trace(go.Scatter(x=d["deaths_at_66"], y=d["objective"], mode="lines+markers", name="Objective", yaxis="y1"))
        if "max_hr" in d.columns:
            fig.add_trace(go.Scatter(x=d["deaths_at_66"], y=d["max_hr"], mode="lines+markers", name="HRmax", yaxis="y2"))
    else:
        for g, gdf in _iter_groups(df, group_col):
            tag = f"{group_col}={g}"
            if "objective" in gdf.columns:
                fig.add_trace(go.Scatter(x=gdf["deaths_at_66"], y=gdf["objective"], mode="lines+markers", name=f"Objective ({tag})", yaxis="y1", legendgroup=str(g)))
            if "max_hr" in gdf.columns:
                fig.add_trace(go.Scatter(x=gdf["deaths_at_66"], y=gdf["max_hr"], mode="lines+markers", name=f"HRmax ({tag})", yaxis="y2", legendgroup=str(g)))

    fig.update_layout(
        title="Objective and HRmax vs Deaths@66",
        xaxis=dict(title="Deaths@66 (target)"),
        yaxis=dict(title="Objective (SSE)", side="left"),
        yaxis2=dict(title="HRmax", overlaying="y", side="right"),
        legend=dict(x=0.01, y=0.99),
    )
    return fig


def scatter_residuals(df: pd.DataFrame, group_col: str | None = None):
    hover = [c for c in ["objective", "kB", "kR", "mB", "mR", "max_hr", "basin_rank", "basin_id", "d80_fmt"] if c in df.columns]
    if group_col is not None and group_col in df.columns:
        fig = px.scatter(df, x="deaths_at_66", y="resid_out", color=group_col, hover_data=hover)
    else:
        fig = px.scatter(df, x="deaths_at_66", y="resid_out", hover_data=hover)

    fig.update_layout(title="Out-anchor residual vs Deaths@66", xaxis_title="Deaths@66", yaxis_title="Residual (normalized)")
    return fig


# ---------------------------------------------------------------------
# Basin tracking by proximity (for trajectories)
# ---------------------------------------------------------------------
def assign_basin_ids_by_proximity(
    df: pd.DataFrame,
    param_cols: list[str] | None = None,
    death_col: str = "deaths_at_66",
    rank_col: str = "basin_rank",
    basin_col: str = "basin_id",
    bounds: dict[str, tuple[float, float]] | None = None,
    max_norm_jump: float = 0.25,
) -> pd.DataFrame:
    """
    Assign stable basin_id across Deaths@66 by matching solutions between consecutive steps
    with minimum-cost assignment in normalized parameter space.
    """
    if param_cols is None:
        param_cols = [c for c in ["kB", "kR", "mB", "mR"] if c in df.columns]

    if death_col not in df.columns or rank_col not in df.columns:
        out = df.copy()
        out[basin_col] = 0
        return out

    d = df.copy().sort_values([death_col, rank_col]).reset_index(drop=True)

    if bounds is not None and all(k in bounds for k in param_cols):
        lo = np.array([bounds[k][0] for k in param_cols], dtype=float)
        hi = np.array([bounds[k][1] for k in param_cols], dtype=float)
    else:
        lo = np.array([d[k].min() for k in param_cols], dtype=float)
        hi = np.array([d[k].max() for k in param_cols], dtype=float)

    denom = (hi - lo) + 1e-12

    def norm_vec(sub: pd.DataFrame) -> np.ndarray:
        X = sub[param_cols].to_numpy(dtype=float)
        return (X - lo) / denom

    steps = sorted(d[death_col].dropna().unique().tolist())
    if len(steps) == 0:
        out = d.copy()
        out[basin_col] = 0
        return out

    basin_ids = np.full(len(d), -1, dtype=int)
    next_id = 0

    first = d[d[death_col] == steps[0]]
    for idx in first.index.to_numpy():
        basin_ids[idx] = next_id
        next_id += 1

    try:
        from scipy.optimize import linear_sum_assignment
        have_hungarian = True
    except Exception:
        have_hungarian = False

    for s_prev, s_cur in zip(steps[:-1], steps[1:]):
        prev = d[d[death_col] == s_prev].copy()
        cur = d[d[death_col] == s_cur].copy()
        if len(prev) == 0 or len(cur) == 0:
            continue

        prev_idx = prev.index.to_numpy()
        cur_idx = cur.index.to_numpy()

        A = norm_vec(prev)
        B = norm_vec(cur)
        cost = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)

        if have_hungarian:
            r_ind, c_ind = linear_sum_assignment(cost)
        else:
            pairs = [(cost[i, j], i, j) for i in range(cost.shape[0]) for j in range(cost.shape[1])]
            pairs.sort(key=lambda x: x[0])
            used_i, used_j = set(), set()
            r_ind, c_ind = [], []
            for _, i, j in pairs:
                if i in used_i or j in used_j:
                    continue
                used_i.add(i)
                used_j.add(j)
                r_ind.append(i)
                c_ind.append(j)
            r_ind = np.array(r_ind, dtype=int)
            c_ind = np.array(c_ind, dtype=int)

        matched_cur = set()

        for i, j in zip(r_ind, c_ind):
            dist_ij = float(cost[i, j])
            prev_row = prev_idx[i]
            cur_row = cur_idx[j]
            matched_cur.add(cur_row)

            prev_basin = basin_ids[prev_row]
            if prev_basin < 0:
                prev_basin = next_id
                next_id += 1

            if dist_ij <= float(max_norm_jump):
                basin_ids[cur_row] = prev_basin
            else:
                basin_ids[cur_row] = next_id
                next_id += 1

        for cur_row in cur_idx:
            if cur_row not in matched_cur:
                basin_ids[cur_row] = next_id
                next_id += 1

    out = d.copy()
    out[basin_col] = basin_ids
    return out


# ---------------------------------------------------------------------
# D80 vs Deaths@66 by basin
# ---------------------------------------------------------------------
def scatter_d80_vs_deaths(df: pd.DataFrame, color_col: str | None = "basin_rank"):
    if "date_80" not in df.columns or "deaths_at_66" not in df.columns:
        return go.Figure()

    d = _add_d80_ordinal(df)

    fig = px.scatter(
        d,
        x="deaths_at_66",
        y="d80_ord",
        color=(color_col if (color_col is not None and color_col in d.columns) else None),
        title="Predicted D80 vs Deaths@66",
        hover_data=[c for c in ["d80_fmt", "objective", "max_hr", "kB", "kR", "mB", "mR", "basin_rank", "basin_id"] if c in d.columns],
    )
    fig.update_yaxes(title="D80 date (ordinal; see hover)")
    fig.update_xaxes(title="Deaths@66 (target)")
    return fig


# ---------------------------------------------------------------------
# 2D animation with fixed axis ranges
# ---------------------------------------------------------------------
def animated_scatter2d_over_deaths(
    df: pd.DataFrame,
    x: str = "kR",
    y: str = "mR",
    frame_col: str = "deaths_at_66",
    color: str | None = "basin_rank",
    x_range: tuple[float, float] = (0.0, 3.5),
    y_range: tuple[float, float] = (0.0, 120.0),
    title: str | None = None,
):
    if title is None:
        title = f"2D animation over {frame_col}: {y} vs {x}"

    d = df.copy()
    d["_frame"] = d[frame_col].map(_frame_label) if frame_col in d.columns else "all"

    fig = px.scatter(
        d,
        x=x,
        y=y,
        color=(color if (color is not None and color in d.columns) else None),
        animation_frame="_frame",
        hover_data=[c for c in ["deaths_at_66", "objective", "max_hr", "date_80", "d80_fmt", "kB", "kR", "mB", "mR", "basin_rank", "basin_id"] if c in d.columns],
        title=title,
    )

    # Lock axes for every frame
    fig.update_xaxes(range=list(x_range), title=f"{x} (fixed)")
    fig.update_yaxes(range=list(y_range), title=f"{y} (fixed)")
    return fig


# ---------------------------------------------------------------------
# 3D combined (k,m) for both arms, with optional mB scaling
# ---------------------------------------------------------------------
def scatter3d_combined_km(
    df: pd.DataFrame,
    z_col: str = "deaths_at_66",
    color_col: str | None = "basin_rank",
    scale_mB_to_mR: bool = True,
    mR_ref_max: float = 120.0,
    mB_ref_max: float = 30.0,
    title: str = "3D combined (k,m) for both arms",
    scene_ranges: dict | None = None,
):
    needed = {"kB", "mB", "kR", "mR", z_col}
    if not needed.issubset(set(df.columns)):
        return go.Figure()

    scale = (mR_ref_max / mB_ref_max) if scale_mB_to_mR else 1.0

    d = df.copy()
    long = pd.DataFrame({
        "arm": np.repeat(["BAT", "RESP"], len(d)),
        "k": np.concatenate([d["kB"].to_numpy(), d["kR"].to_numpy()]),
        "m_raw": np.concatenate([d["mB"].to_numpy(), d["mR"].to_numpy()]),
        "m_plot": np.concatenate([d["mB"].to_numpy() * scale, d["mR"].to_numpy()]),
        z_col: np.concatenate([d[z_col].to_numpy(), d[z_col].to_numpy()]),
    })

    for c in ["objective", "max_hr", "basin_rank", "basin_id", "deaths_at_66", "date_80", "d80_fmt"]:
        if c in d.columns:
            long[c] = np.concatenate([d[c].to_numpy(), d[c].to_numpy()])

    y_title = f"m (BAT scaled x{scale:g})" if scale_mB_to_mR else "m"

    fig = px.scatter_3d(
        long,
        x="k",
        y="m_plot",
        z=z_col,
        color=(color_col if (color_col is not None and color_col in long.columns) else "arm"),
        symbol="arm",
        hover_data=[c for c in ["arm", "k", "m_raw", "objective", "max_hr", "basin_rank", "basin_id", "deaths_at_66", "d80_fmt"] if c in long.columns],
        title=title,
    )

    fig.update_layout(scene=dict(
        xaxis_title="k (BAT kB / RESP kR)",
        yaxis_title=y_title,
        zaxis_title=z_col,
    ))

    # Optional fixed ranges so the full volume is visible from the start
    if scene_ranges:
        scene = fig.layout.scene
        if "x" in scene_ranges:
            scene.xaxis.range = list(scene_ranges["x"])
        if "y" in scene_ranges:
            scene.yaxis.range = list(scene_ranges["y"])
        if "z" in scene_ranges:
            scene.zaxis.range = list(scene_ranges["z"])

    return fig


# ---------------------------------------------------------------------
# 3D animation over Deaths@66 with Z = D80 ordinal
# ---------------------------------------------------------------------
def animated_scatter3d_d80_over_deaths(
    df: pd.DataFrame,
    x: str = "kR",
    y: str = "mR",
    frame_col: str = "deaths_at_66",
    color: str | None = "basin_rank",
    x_range: tuple[float, float] = (0.0, 3.5),
    y_range: tuple[float, float] = (0.0, 120.0),
    title: str | None = None,
):
    """
    Animate 3D scatter over Deaths@66 where:
      x = kR, y = mR, z = D80 date ordinal (d80_ord)

    Axes are fixed so the animation starts fully zoomed-out over the entire volume.
    """
    d = _add_d80_ordinal(df)

    if title is None:
        title = f"3D animated: ({x}, {y}, D80) over {frame_col}"

    if frame_col in d.columns:
        d["_frame"] = d[frame_col].map(_frame_label)
    else:
        d["_frame"] = "all"

    z_col = "d80_ord"

    fig = px.scatter_3d(
        d,
        x=x,
        y=y,
        z=z_col,
        color=(color if (color is not None and color in d.columns) else None),
        animation_frame="_frame",
        hover_data=[c for c in ["d80_fmt", "deaths_at_66", "objective", "max_hr", "kB", "kR", "mB", "mR", "basin_rank", "basin_id"] if c in d.columns],
        title=title,
    )

    # Fixed axis ranges (full volume on first render)
    z_vals = d[z_col].to_numpy(dtype=float)
    z_min = float(np.nanmin(z_vals)) if np.isfinite(np.nanmin(z_vals)) else 0.0
    z_max = float(np.nanmax(z_vals)) if np.isfinite(np.nanmax(z_vals)) else 1.0
    if z_max <= z_min:
        z_max = z_min + 1.0

    fig.update_layout(scene=dict(
        xaxis=dict(title=f"{x} (fixed)", range=list(x_range)),
        yaxis=dict(title=f"{y} (fixed)", range=list(y_range)),
        zaxis=dict(title="D80 (ordinal; see hover)", range=[z_min, z_max]),
    ))

    return fig


# ---------------------------------------------------------------------
# Survival surface plots (per basin)
# ---------------------------------------------------------------------
def _survival_weibull_with_mu(t: np.ndarray, k: float, lam: float, mu: float) -> np.ndarray:
    return np.exp(-((t / lam) ** k + mu * t))


def survival_surface_for_basin(
    df: pd.DataFrame,
    basin_value: int,
    basin_col: str = "basin_id",
    arm: str = "RESP",  # "BAT" or "RESP"
    death_col: str = "deaths_at_66",
    t_max: float = 60.0,
    dt: float = 1.0,
    title: str | None = None,
):
    if basin_col not in df.columns:
        return go.Figure()

    d = df[df[basin_col] == basin_value].copy()
    if len(d) == 0 or "deaths_at_66" not in d.columns:
        return go.Figure()

    from regal.model.survival import lambda_from_median
    from regal.model.survival_floor import MU_BG_MONTH

    d = d.sort_values(death_col)

    t = np.arange(0.0, float(t_max) + 1e-12, float(dt))
    t_safe = np.maximum(t, 1e-9)
    y = d[death_col].to_numpy(dtype=float)

    Z = []
    for _, row in d.iterrows():
        if arm.upper() == "BAT":
            k = float(row["kB"])
            m = float(row["mB"])
        else:
            k = float(row["kR"])
            m = float(row["mR"])

        lam = float(lambda_from_median(m, k))
        S = _survival_weibull_with_mu(t_safe, k, lam, float(MU_BG_MONTH))
        Z.append(S)

    Z = np.array(Z, dtype=float)

    if title is None:
        title = f"Survival surface | {basin_col}={basin_value} | arm={arm}"

    fig = go.Figure(data=[go.Surface(x=t, y=y, z=Z, showscale=True)])
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="Time (months)",
            yaxis_title="Deaths@66",
            zaxis_title="Survival S(t)",
        ),
        height=700,
    )
    return fig
