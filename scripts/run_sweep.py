from __future__ import annotations
import argparse
from pathlib import Path

from regal.io.serialization import read_json, write_json, write_yaml
from regal.io.schema import RegalInputs
from regal.io.paths import ProjectPaths
from regal.sweeps.runner import run_deaths66_sweep, SweepConfig
from regal.viz.report import export_html_bundle

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True, help="Path to extracted inputs JSON")
    ap.add_argument("--deaths66", nargs=3, type=float, metavar=("START","STOP","STEP"),
                    default=[10.0, 50.0, 1.0], help="Sweep range for Deaths@66")
    ap.add_argument("--tag", default="sweep", help="Run folder tag")
    ap.add_argument("--no_multistart", action="store_true")
    ap.add_argument("--n_starts", type=int, default=20)
    args = ap.parse_args()

    inp = RegalInputs.from_dict(read_json(args.inputs))

    start, stop, step = args.deaths66
    deaths_vals = []
    v = start
    while v <= stop + 1e-9:
        deaths_vals.append(float(v))
        v += step

    weights = {"out": 1.0, "event60": 1.0, "event72": 1.0}
    bounds = inp.bounds or {"kB": (0.6,1.1), "kR": (0.2,0.9), "mR": (5,120), "mB": (3,20)}
    x0 = inp.x0 or {"kB": 0.8, "kR": 0.5, "mR": 40, "mB": 12}

    cfg = SweepConfig(multistart=not args.no_multistart, n_starts=args.n_starts)

    # Run dir
    root = Path(__file__).resolve().parents[1]
    paths = ProjectPaths(root)
    run_dir = paths.new_run_dir(args.tag)

    df = run_deaths66_sweep(inp, deaths_vals, weights=weights, bounds=bounds, x0=x0, cfg=cfg)

    # Save
    (run_dir / "config.yaml").write_text(
        f"inputs={args.inputs}\nrange={args.deaths66}\nmultistart={not args.no_multistart}\nn_starts={args.n_starts}\n",
        encoding="utf-8"
    )

    try:
        df.to_parquet(run_dir / "results.parquet", index=False)
    except Exception:
        df.to_csv(run_dir / "results.csv", index=False)

    export_html_bundle(df, run_dir / "figures")
    print(f"Run outputs written to: {run_dir}")

if __name__ == "__main__":
    main()
