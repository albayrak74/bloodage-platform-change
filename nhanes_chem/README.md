# NHANES chemistry correction for results from 2017 onward

In 2017 the NHANES standard biochemistry profile moved from a Beckman DxC 660i to a Roche cobas 6000 analyser in another laboratory; in 2021 to a cobas 8000.
This tool refers results from 2017 onward to the level of 2015–2016. Python and R versions give the same result.

## Use
Python: `from nhanes_chem import correct; new = correct(df, cycle="2017-2018")`
Shell: `python nhanes_chem.py BIOPRO_J.xpt out.csv --cycle 2017-2018`
R: `source("nhanes_chem.R"); new <- correct_nhanes(df, cycle = "2017-2018")` (keep `coefficients.csv` in the working directory or give `coef_file`)
Cycles: `2017-2018`, `2017-2020` (pre-pandemic file), `2021-2023`. Input: variables in conventional units (LBXSAL, LBXSNASI, ...). Columns in SI units (LBDS...SI) are not changed.

## Methods
| method | 12 analytes with an NCHS equation | nine analytes without one |
|---|---|---|
| `recommended` | 2017 equation; for 2021–2023 first the inverse 2021 equation, where there is one | adolescent step; for 2021–2023 first the inverse 2021 equation of glucose and bilirubin, not of the four electrolytes |
| `published` | 2017 equation | published mean difference |
| `equations` | 2017 equation | unchanged |
| `adolescent` | adolescent step | adolescent step |

## Limits
- The adolescent steps come from the change in weighted, standardized means of participants aged 12–19 years between 2015–2016 and 2017–2018. They are for group means and shares, not for the results of single persons.
- `recommended` for 2021–2023 was chosen after the results of that cycle were known.
- After `recommended` the mean anion gap is about 0.4 mmol/L lower than in 2015–2016; after `published` about 0.4 mmol/L higher. Report both.
- The share of people beyond a cut-off is less reliable than the mean, above all for the anion gap, whose components are reported in whole numbers.
- The uncertainty of the steps (`adolescent_lo`, `adolescent_hi`) is not carried into the corrected values.

## Files
`coefficients.csv` (slopes, intercepts, differences and steps), `nhanes_chem.py`, `nhanes_chem.R`, `example.py` (anion gap before and after), `test_nhanes_chem.py`.
Sources of the equations: NCHS documentation of BIOPRO_J and BIOPRO_L.
