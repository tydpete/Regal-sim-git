from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="Path to data/output/runs/<run>")
    ap.add_argument("--out", default="data/output/exports/results.xlsx")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    if (run_dir / "results.parquet").exists():
        df = pd.read_parquet(run_dir / "results.parquet")
    elif (run_dir / "results.csv").exists():
        df = pd.read_csv(run_dir / "results.csv")
    else:
        raise FileNotFoundError("No results.parquet or results.csv found in run_dir")

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(outp, index=False)
    print(f"Wrote {outp}")

if __name__ == "__main__":
    main()
