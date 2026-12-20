# Analyser and laboratory changes and blood-based biological age (NHANES 1999–2023)

Analysis code, results tables and the fitted BloodAge-EN model for the manuscript
"Analyser and laboratory changes and the classification of biological age in NHANES: machine-learning and established ageing measures"
(İrem Alkan, Mehmet Albayrak).

## Contents
- `bloodage_en_model.json` – fitted elastic-net Cox model (coefficients, centring and scaling constants, baseline cumulative hazards, sex-specific reference age models)
- `en_coefficients.csv`, `gb_final.json` – coefficients and the gradient-boosted comparator
- `*.py`, `assoc_v4.R` – analysis scripts; `results/` – result tables reported in the paper and supplement
- `NOTES.txt` – description of each script

## Correction, December 2026
Design-based 95% intervals in the earlier version (`v13_t_measures.csv`, `v13_t_oe_psu.csv`, `v8_t_joint_psu_bootstrap.csv`) were about 30% too narrow, because n of the n primary sampling units of each stratum were drawn. They now use the rescaled bootstrap of Rao and Wu (`rw.py`). Point estimates are unchanged.

## Data
All data are public: NHANES files from the National Center for Health Statistics (https://wwwn.cdc.gov/nchs/nhanes/) and the 2019 public-use linked mortality files.
`dl.py` downloads them into `data/`.

## Run order
`dl.py` (in `data/`), `build_v4.py`, `models_v4.py`, `eval_v4.py`, `harm_v4.py`, then the `v5_*.py`, `v6_*.py`, `v7_fixes.py`, `v8_extra.py`, `v9_*.py` and `v11_ph_check.py` scripts, and finally `v13_measures.py 500` (PhenoAge, KDM biological age and homeostatic dysregulation at the documented boundaries), `v13_oe_psu.py 1000` and `v13_fig5.py`, `v14_consequences.py`, `v14_trend.py`, `v14_pooled.py`, `v14_robust.py`, `v16_strength.py`, `v16_fig1.py`, `v17_persistence.py 500`, `v17_residual.py` and `v17_fig_design.py`.
Scripts write to `out/`; the tables reported in the paper are copied to `results/`.
The v13 scripts need only pandas, numpy and scipy and, in `data/`, the 2017–March 2020 and 2021–2023 files that `dl.py` does not fetch: `P_DEMO`, `P_BIOPRO`, `P_CBC`, `P_BMX`, `P_SMQ`, `P_HSCRP` (https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/) and `DEMO_L`, `BIOPRO_L`, `CBC_L`, `BMX_L`, `SMQ_L`, `HSCRP_L` (https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/), all as `.xpt`.
Python 3.13 (pandas, numpy, scipy, scikit-survival, xgboost, lifelines, statsmodels, numba, pyreadstat) and R 4.3 (survey, mice, survival).
