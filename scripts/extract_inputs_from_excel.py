from __future__ import annotations
import argparse
from pathlib import Path

from regal.io.excel_reader import load_regal_inputs_from_workbook
from regal.io.serialization import write_json
from regal.io.paths import ProjectPaths

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workbook", required=True, help="Path to REGAL .xlsm workbook")
    ap.add_argument("--out", default="data/interim/inputs_extracted.json", help="Output JSON path")
    args = ap.parse_args()

    inp = load_regal_inputs_from_workbook(args.workbook)
    write_json(args.out, inp.to_dict())
    print(f"Wrote {args.out}")

if __name__ == "__main__":
    main()
