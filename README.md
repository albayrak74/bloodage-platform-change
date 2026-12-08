# Chemistry platform change and blood-based biological age (NHANES 1999–2023)

Analysis code, results tables and the fitted BloodAge-EN model for the manuscript
"Chemistry platform change and blood-based biological age: a natural experiment with penalized and machine-learning survival models"
(İrem Alkan, Mehmet Albayrak).

## Contents
- `bloodage_en_model.json` – fitted elastic-net Cox model (coefficients, centring and scaling constants, baseline cumulative hazards, sex-specific reference age models)
- `en_coefficients.csv`, `gb_final.json` – coefficients and the gradient-boosted comparator
- `*.py`, `assoc_v4.R` – analysis scripts; `results/` – result tables reported in the paper and supplement
- `NOTES.txt` – description of each script

## Data
All data are public: NHANES files from the National Center for Health Statistics (https://wwwn.cdc.gov/nchs/nhanes/) and the 2019 public-use linked mortality files.
`dl.py` downloads them into `data/`.

## Run order
`dl.py` (in `data/`), `build_v4.py`, `models_v4.py`, `eval_v4.py`, `harm_v4.py`, then the `v5_*.py`, `v6_*.py`, `v7_fixes.py`, `v8_extra.py`, `v9_*.py` and `v11_ph_check.py` scripts.
Python 3.13 (pandas, numpy, scipy, scikit-survival, xgboost, lifelines, statsmodels, numba, pyreadstat) and R 4.3 (survey, mice, survival).
