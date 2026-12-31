"""Correct NHANES standard biochemistry results from 2017 onward to the level of 2015-2016 (Beckman DxC 660i).

Variables are those of the BIOPRO files in conventional units (LBXSAL, LBXSNASI, ...). Methods:
  equations     NCHS 2017 equations (12 analytes); the other nine analytes unchanged
  published     equations + published mean differences for the other nine analytes
  adolescent    adolescent steps for all 21 analytes
  recommended   equations for 12 analytes + adolescent steps for the other nine;
                for 2021-2023 preceded by the inverse NCHS 2021 equations, except those for sodium, potassium, chloride and bicarbonate
The adolescent steps are estimates for group means and shares. They are not meant for the results of single persons.

Python:  from nhanes_chem import correct;  new = correct(df, cycle='2017-2018')
Shell:   python nhanes_chem.py BIOPRO_J.xpt out.csv --cycle 2017-2018 [--method recommended]
"""
import argparse, os, warnings
import numpy as np, pandas as pd

COEF = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'coefficients.csv')).set_index('variable')
CYCLES = {'2017-2018': 'cobas6000', '2017-2020': 'cobas6000', '2021-2023': 'cobas8000'}
METHODS = ('equations', 'published', 'adolescent', 'recommended')
ELECTROLYTES = ('LBXSNASI', 'LBXSKSI', 'LBXSCLSI', 'LBXSC3SI')

def correct(df, cycle, method='recommended'):
    """Return a copy of df in which the chemistry variables that are present are corrected; all other columns are unchanged."""
    if cycle not in CYCLES: raise ValueError(f'cycle must be one of {list(CYCLES)}; earlier cycles need no correction for the 2017 change')
    if method not in METHODS: raise ValueError(f'method must be one of {METHODS}')
    out = df.copy(); present = [v for v in COEF.index if v in out]
    if not present: raise ValueError('no chemistry variable found (expected names such as LBXSAL)')
    si = [c for c in out if c.startswith('LBDS') and c.endswith('SI')]
    if si: warnings.warn('columns in SI units (LBDS...SI) are not corrected; recalculate them from the corrected columns')
    for v in present:
        c = COEF.loc[v]; x = out[v].astype(float)
        if method == 'recommended' and CYCLES[cycle] == 'cobas8000' and v not in ELECTROLYTES and pd.notna(c.eq2021_slope):
            x = (x - c.eq2021_intercept) / c.eq2021_slope
        if method != 'adolescent' and pd.notna(c.eq2017_slope):
            x = 10 ** (c.eq2017_slope * np.log10(x.clip(lower=0.1)) + c.eq2017_intercept) if c.eq2017_scale == 'log10' else c.eq2017_slope * x + c.eq2017_intercept
        elif method == 'published': x = x / (1 + c.published_diff_pct / 100)
        elif method in ('adolescent', 'recommended'): x = x / c.adolescent_step if c.adolescent_form == 'divide' else x - c.adolescent_step
        out[v] = x
    return out

if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Correct NHANES chemistry results from 2017 onward to the level of 2015-2016')
    p.add_argument('infile'); p.add_argument('outfile'); p.add_argument('--cycle', required=True, choices=list(CYCLES)); p.add_argument('--method', default='recommended', choices=METHODS)
    a = p.parse_args(); d = pd.read_sas(a.infile, format='xport') if a.infile.lower().endswith('.xpt') else pd.read_csv(a.infile)
    n = d.select_dtypes('number').columns; d[n] = d[n].mask(d[n].abs() < 1e-70, 0)  # pandas reads a zero in XPT files as 5.4e-79
    correct(d, a.cycle, a.method).to_csv(a.outfile, index=False)
