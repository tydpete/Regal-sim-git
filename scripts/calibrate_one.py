from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

from regal.io.serialization import read_json, write_json
from regal.io.schema import RegalInputs
from regal.model.patients import build_patients
from regal.calibration.optimizers import multistart_calibrate, calibrate

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--deaths66", type=float, default=None, help="Override Deaths@66 target")
    ap.add_argument("--out", default="data/output/calibrate_one_result.json")
    ap.add_argument("--multistart", action="store_true", help="Use multistart")
    ap.add_argument("--n_starts", type=int, default=20)
    args = ap.parse_args()

    inp = RegalInputs.from_dict(read_json(args.inputs))
    if args.deaths66 is not None:
        inp = RegalInputs(**{**inp.__dict__, "deaths_at_66": float(args.deaths66)})

    patients = build_patients(inp.N, inp.milestones)

    anchors = {"out_cutoff": inp.out_cutoff, "event60_date": inp.event60_date, "event72_date": inp.event72_date}
    targets = {"out": float(inp.deaths_at_66), "event60": float(inp.event60_target), "event72": float(inp.event72_target)}
    weights = {"out": 1.0, "event60": 1.0, "event72": 1.0}

    bounds = inp.bounds or {"kB": (0.6,1.1), "kR": (0.2,0.9), "mR": (5,120), "mB": (3,20)}
    x0 = inp.x0 or {"kB": 0.8, "kR": 0.5, "mR": 40, "mB": 12}

    if args.multistart:
        res = multistart_calibrate(patients, anchors, targets, weights, bounds=bounds, n_starts=args.n_starts)
    else:
        res = calibrate(patients, anchors, targets, weights, x0=x0, bounds=bounds)

    out = {
        "success": res.success,
        "message": res.message,
        "objective": res.fun,
        "params": res.x,
        "breakdown": res.breakdown,
        "targets": targets,
        "anchors": {k: str(v) for k, v in anchors.items()},
    }
    write_json(args.out, out)
    print(f"Wrote {args.out}")

if __name__ == "__main__":
    main()
