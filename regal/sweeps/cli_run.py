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
        avg_age = _safe_float(job.get("avg_age", 65.0), 65.0)

        # IMPORTANT: don't use key name 'run_dir' here; it conflicts with _write_status(run_dir, ...)
        run_meta: Dict[str, Any] = {
            "job_path": str(job_path),
            "run_dir_path": str(run_dir),
            "runs_root_expected": str(runs_root),
            "run_dir_under_expected_root": str(run_dir).startswith(str(runs_root)),
            "started_utc": _utc_ts(),
        }

        _write_status(run_dir, state="starting", **run_meta)

        # Inputs
        inputs_path = Path(job["inputs_path"]).resolve()
        inp = RegalInputs.from_dict(read_json(inputs_path))

        # D66 grid
        deaths_vals: List[float] = [float(x) for x in job["deaths_vals"]]

        # Objective weights (including D80 optional weights)
        weights = dict(job.get("weights", {}))
        d80_future_weight = _safe_float(job.get("d80_future_weight", 0.0), 0.0)
        d80_target_weight = _safe_float(job.get("d80_target_weight", 0.0), 0.0)
        if d80_future_weight > 0.0:
            weights["d80_future"] = float(d80_future_weight)
        if d80_target_weight > 0.0:
            weights["d80_target"] = float(d80_target_weight)

        # Bounds / x0
        bounds = job["bounds"]
        x0 = job["x0"]

        # Sweep config
        cfgd = job["cfg"]
        cfg = SweepConfig(
            multistart=bool(cfgd.get("multistart", True)),
            n_starts=_safe_int(cfgd.get("n_starts", 20), 20),
            seed=_safe_int(cfgd.get("seed", 123), 123),
            method=str(cfgd.get("method", "L-BFGS-B")),
            maxiter=_safe_int(cfgd.get("maxiter", 2000), 2000),
            sampling=str(cfgd.get("sampling", "lhs")),
        )
        top_k = _safe_int(job.get("top_k", 1), 1)
        seasonal_stress_test = bool(job.get("seasonal_stress_test", False))

        # D80 date constraints
        d80_min_date = job.get("d80_min_date")
        d80_target_date = job.get("d80_target_date")
        if d80_min_date:
            inp = RegalInputs.from_dict({**inp.to_dict(), "d80_min_date": d80_min_date})
        if d80_target_date:
            inp = RegalInputs.from_dict({**inp.to_dict(), "d80_target_date": d80_target_date})

        all_parts = []
        total_steps = len(deaths_vals)
        for step_i, d66 in enumerate(deaths_vals, start=1):
            _write_status(
                run_dir,
                state="running",
                total_steps=int(total_steps),
                completed_steps=int(step_i - 1),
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
                avg_age=float(avg_age),
            )
            all_parts.append(df_part)

            df_all = pd.concat(all_parts, ignore_index=True)

            # write rolling results
            df_all.to_csv(run_dir / "results.csv", index=False)
            try:
                df_all.to_parquet(run_dir / "results.parquet", index=False)
            except Exception:
                pass

        # final status
        _write_status(run_dir, state="done", total_steps=int(total_steps), completed_steps=int(total_steps))

        # optional report bundle
        try:
            export_html_bundle(run_dir, df_all)
        except Exception:
            pass

    except Exception as e:
        tb = traceback.format_exc()
        (run_dir / "stderr.log").write_text(tb)
        _write_status(run_dir, state="error", error=str(e), traceback=tb)
        raise


if __name__ == "__main__":
    main()