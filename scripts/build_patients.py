from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

from regal.io.serialization import read_json
from regal.io.schema import RegalInputs
from regal.model.patients import build_patients

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", default="data/interim/patients_base.parquet")
    args = ap.parse_args()

    inp = RegalInputs.from_dict(read_json(args.inputs))
    df = build_patients(inp.N, inp.milestones)
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)

    try:
        df.to_parquet(outp, index=False)
        print(f"Wrote {outp}")
    except Exception:
        csvp = outp.with_suffix(".csv")
        df.to_csv(csvp, index=False)
        print(f"Parquet unavailable; wrote {csvp}")

if __name__ == "__main__":
    main()
