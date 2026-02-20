from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, List

import pandas as pd

from regal.io.serialization import read_json
from regal.io.schema import RegalInputs
from regal.sweeps.runner import run_deaths66_sweep, SweepConfig
from regal.viz.report import export_html_bundle


def _utc_ts() -> str:
    # timezone-aware UTC timestamp
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2))


def _write_status(run_dir: Path, **fields) -> None:
    payload = {"ts": _utc_ts(), **fields}
    _write_json(run_dir / "status.json", payload)


def _safe_int(x, default=0) -> int:
    try:
        return int(x)
    except Exception:
        return default


def _safe_float(x, default=0.0) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def _iso_or_none(x) -> str | None:
    if x is None:
        return None
    try:
        return x.isoformat()
    except Exception:
        s = str(x)
        return s if s else None


def _canonical_runs_root(repo_root: Path) -> Path:
    return repo_root / "data" / "output" / "runs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, help="Path to job.json created by Streamlit")
    args = ap.parse_args()

    job_path = Path(args.job).resolve()
    run_dir = job_path.parent
    repo_root = Path(__file__).resolve().parents[2]  # .../regal-sim
    runs_root = _canonical_runs_root(repo_root)

    try:
        job: Dict[str, Any] = json.loads(job_path.read_text())

        # IMPORTANT: don't use key name 'run_dir' here; it conflicts with _write_status(run_dir, ...)
        run_meta: Dict[str, Any] = {
            "job_path": str(job_path),
            "run_dir_path": str(run_dir),
            "runs_root_expected": str(runs_root),
            "run_dir_under_expected_root": str(run_dir).startswith(str(runs_root)),
            "started_utc": _utc_ts(),
        }

        _write_status(run_dir, state="starting", **run_meta)

        inputs_path = Path(job["inputs_path"])
        if not inputs_path.is_absolute():
            inputs_path = (repo_root / inputs_path).resolve()

        inp = RegalInputs.from_dict(read_json(str(inputs_path)))

        cfg = SweepConfig(
            multistart=bool(job["cfg"]["multistart"]),
            n_starts=_safe_int(job["cfg"]["n_starts"], 20),
            seed=_safe_int(job["cfg"]["seed"], 123),
            method=str(job["cfg"]["method"]),
            maxiter=_safe_int(job["cfg"]["maxiter"], 2000),
            sampling=str(job["cfg"]["sampling"]),
        )

        deaths_vals: List[float] = [float(x) for x in job["deaths_vals"]]
        weights = {k: float(v) for k, v in job["weights"].items()}
        bounds = {k: (float(v[0]), float(v[1])) for k, v in job["bounds"].items()}
        x0 = {k: float(v) for k, v in job["x0"].items()}
        top_k = _safe_int(job.get("top_k", 1), 1)
        seasonal_stress_test = bool(job.get("seasonal_stress_test", False))

        # Embed anchor dates/targets directly into manifest (so loader page doesn't chase inputs_path)
        accrual_start = _iso_or_none(getattr(inp, "accrual_start", None))
        out_cutoff = _iso_or_none(getattr(inp, "out_cutoff", None))
        event60_date = _iso_or_none(getattr(inp, "event60_date", None))
        event72_date = _iso_or_none(getattr(inp, "event72_date", None))
        event60_target = getattr(inp, "event60_target", None)
        event72_target = getattr(inp, "event72_target", None)

        manifest = {
            **run_meta,
            "inputs_path": str(inputs_path),
            "N": _safe_int(getattr(inp, "N", 0), 0),
            "multistart": bool(cfg.multistart),
            "n_starts": int(cfg.n_starts),
            "seed": int(cfg.seed),
            "sampling": str(cfg.sampling),
            "method": str(cfg.method),
            "maxiter": int(cfg.maxiter),
            "top_k": int(top_k),
            "seasonal_stress_test": bool(seasonal_stress_test),
            "deaths_vals": [float(x) for x in deaths_vals],
            "bounds": {k: [float(v[0]), float(v[1])] for k, v in bounds.items()},
            "x0": {k: float(v) for k, v in x0.items()},
            "weights": {k: float(v) for k, v in weights.items()},
            # anchors + targets
            "accrual_start": accrual_start,
            "out_cutoff": out_cutoff,
            "event60_date": event60_date,
            "event60_target": _safe_float(event60_target, 60.0) if event60_target is not None else None,
            "event72_date": event72_date,
            "event72_target": _safe_float(event72_target, 72.0) if event72_target is not None else None,
        }
        _write_json(run_dir / "run_manifest.json", manifest)

        all_parts: List[pd.DataFrame] = []

        _write_status(
            run_dir,
            state="running",
            mode="seasonal_stress_test" if seasonal_stress_test else "baseline",
            total_steps=len(deaths_vals),
            completed_steps=0,
            current_deaths_at_66=None,
        )

        for i, d66 in enumerate(deaths_vals, start=1):
            _write_status(
                run_dir,
                state="running",
                mode="seasonal_stress_test" if seasonal_stress_test else "baseline",
                total_steps=len(deaths_vals),
                completed_steps=i - 1,
                current_deaths_at_66=float(d66),
            )

            df_part = run_deaths66_sweep(
                inp,
                deaths66_values=[float(d66)],
                weights=weights,
                bounds=bounds,
                x0=x0,
                cfg=cfg,
                top_k=int(top_k),
                seasonal_stress_test=bool(seasonal_stress_test),
            )
            all_parts.append(df_part)

            df_all = pd.concat(all_parts, ignore_index=True)
            df_all.to_parquet(run_dir / "results.parquet", index=False)
            df_all.to_csv(run_dir / "results.csv", index=False)

        df_final = pd.concat(all_parts, ignore_index=True)

        fig_dir = run_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        export_html_bundle(df_final, fig_dir)

        _write_status(
            run_dir,
            state="done",
            mode="seasonal_stress_test" if seasonal_stress_test else "baseline",
            total_steps=len(deaths_vals),
            completed_steps=len(deaths_vals),
            rows=int(len(df_final)),
            cols=int(len(df_final.columns)),
            finished_utc=_utc_ts(),
        )

    except Exception as e:
        _write_status(
            run_dir,
            state="error",
            error=str(e),
            traceback=traceback.format_exc(),
            finished_utc=_utc_ts(),
        )
        raise


if __name__ == "__main__":
    main()
