# Calibration transfer across a change of clinical chemistry platform (NHANES 1999–2023)

Analysis code, results tables and the fitted BloodAge-EN model for the manuscript
"Calibration transfer for machine-learning models across a change of clinical chemistry platform: fitting on a reference group or on the target group"
(İrem Alkan, Mehmet Albayrak). Earlier title of the project: "Analyser and laboratory changes and the classification of biological age in NHANES".

## Calibration transfer analyses (v21–v23)
- `v22/v22_reference_vs_target.py` – five alignment algorithms fitted on the target group (adults) or on the reference group (adolescents); 2012 change of haematology analyser
- `v22/v22_extended.py` – known added changes with analytes spread within their reporting units, predicted risk, calibration, repetition in 2021–2023, earlier boundaries, size of the reference group
- `v22/v22_fetch.sh`, `v22/v22_dataset.py` – download of the public NHANES files and construction of the analysis file `v22_data.csv.gz`
- `v23/v23_simulation.py`, `v23/v23_fig5.py` – simulation and closed-form check; `v23/v23_spread21.py` – second programme of the added-change experiment (run from `v22/`)
- `v21/` – earlier comparison with other implementations
- result files (`*_t_*.csv`) are next to the scripts

Run: `cd v22 && python3 v22_reference_vs_target.py v22_data.csv.gz . out 500 8 && python3 v22_extended.py v22_data.csv.gz . out 500 8`; `cd ../v23 && python3 v23_simulation.py . 300 v22_t_size2.csv && python3 v23_fig5.py . Fig5`.

## Contents
- `bloodage_en_model.json` – fitted elastic-net Cox model (coefficients, centring and scaling constants, baseline cumulative hazards, sex-specific reference age models)
- `en_coefficients.csv`, `gb_final.json` – coefficients and the gradient-boosted comparator
- `*.py`, `assoc_v4.R` – analysis scripts; `results/` – result tables reported in the paper and supplement
- `NOTES.txt` – description of each script
- `nhanes_chem/` – tool (Python and R) that corrects NHANES chemistry results from 2017 onward to the level of 2015–2016
- `check/` – recalculation of the main results with separate code

## Correction, December 2026
Design-based 95% intervals in the earlier version (`v13_t_measures.csv`, `v13_t_oe_psu.csv`, `v8_t_joint_psu_bootstrap.csv`) were about 30% too narrow, because n of the n primary sampling units of each stratum were drawn. They now use the rescaled bootstrap of Rao and Wu (`rw.py`). Point estimates are unchanged.

## Data
All data are public: NHANES files from the National Center for Health Statistics (https://wwwn.cdc.gov/nchs/nhanes/) and the 2019 public-use linked mortality files.
`dl.py` downloads them into `data/`.

## Run order
`dl.py` (in `data/`), `build_v4.py`, `models_v4.py`, `eval_v4.py`, `harm_v4.py`, then the `v5_*.py`, `v6_*.py`, `v7_fixes.py`, `v8_extra.py`, `v9_*.py` and `v11_ph_check.py` scripts, and finally `v13_measures.py 500` (PhenoAge, KDM biological age and homeostatic dysregulation at the documented boundaries), `v13_oe_psu.py 1000` and `v13_fig5.py`, `v14_consequences.py`, `v14_trend.py`, `v14_pooled.py`, `v14_robust.py`, `v16_strength.py`, `v16_fig1.py`, `v17_persistence.py 500`, `v17_residual.py` and `v17_fig_design.py`. Then `v18_adolescent.py 1000`, `v18_split_vs_survey.py`, `v18_correction.py 500`, `v18_upgrade2021.py`, `v19_scores.py 500`, `v19_combined.py 500`, `v19_robust.py 500`, `v19_ag_series.py` and `v20_fig3.py`.
Scripts write to `out/`; the tables reported in the paper are copied to `results/`.
The v13 scripts need only pandas, numpy and scipy and, in `data/`, the 2017–March 2020 and 2021–2023 files that `dl.py` does not fetch: `P_DEMO`, `P_BIOPRO`, `P_CBC`, `P_BMX`, `P_SMQ`, `P_HSCRP` (https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/) and `DEMO_L`, `BIOPRO_L`, `CBC_L`, `BMX_L`, `SMQ_L`, `HSCRP_L` (https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/), all as `.xpt`.
Python 3.13 (pandas, numpy, scipy, scikit-survival, xgboost, lifelines, statsmodels, numba, pyreadstat) and R 4.3 (survey, mice, survival).
