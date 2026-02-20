# REGAL Simulation / Calibration Toolkit (Python)

This project replaces fragile Excel Solver macros with a repeatable Python calibration engine,
scenario sweeps, Plotly visualizations, and an optional Streamlit dashboard.

## Quickstart

1) Create a virtual environment and install deps:

```bash
cd regal-sim
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -U pip
pip install -e .
```

2) Extract inputs from your Excel `.xlsm`:

```bash
python scripts/extract_inputs_from_excel.py --workbook "data/raw/REGAL_Solver_SolverProof_4P_neutral_priors_D_hybrid.xlsm"
```

This writes:
- `data/interim/inputs_extracted.json`

3) Calibrate one scenario (single optimization):

```bash
python scripts/calibrate_one.py --inputs data/interim/inputs_extracted.json
```

4) Run a sweep (e.g., vary Deaths@66):

```bash
python scripts/run_sweep.py --inputs data/interim/inputs_extracted.json --deaths66 10 50 1
```

5) Launch dashboard:

```bash
streamlit run regal/app/Home.py
```

## Notes

- The Python model recreates the accrual curve + patient randomization schedule from milestone inputs.
- Survival is modeled using Weibull CDF (per-arm k and λ), with λ derived from (m,k) using the same mapping
  commonly used when m is a median-like parameter: `λ = m / ln(2)^(1/k)`.
- The objective (by default) is SSE on three anchors: out-cutoff deaths (Deaths@66), 60 events by date, 72 events by date.
  You can extend `regal/calibration/objective.py` to mirror Excel penalty/prior terms exactly.

