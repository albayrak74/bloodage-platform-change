# G5 v5 analysis 2: analytical bias that shifts BloodAge-EN by 1 year, per analyte, compared with
# (a) a desirable-bias specification from biological variation (0.25 x total biological CV; Fraser), approximated from the
#     between-person CV in the healthy derivation reference group, and (b) the platform differences documented by NCHS.
import pandas as pd, numpy as np, json, warnings
from v5_core import *
warnings.filterwarnings('ignore')
A = build_all(); DER = A[A.cycle.isin(['D', 'E', 'F'])]; H = DER[DER.healthy]
bs = {s: bref[s] for s in (0, 1)}
# NCHS bridging 2015-16 -> 2017-18 (J): y_new = b*x_old + a (log10 for ALP) -> % difference at the derivation median
BRIDGE_J = {'LBXSAL': ('lin', 1.044, 0.01128), 'LBXSAPSI': ('log10', 1.001, -0.04294), 'LBXSASSI': ('lin', 1.018, 3.762), 'LBXSATSI': ('lin', 1.013, 2.688),
            'LBXSBU': ('lin', 1.001, 0.4488), 'LBXSCH': ('lin', 1.046, -2.203), 'LBXSCR': ('lin', 1.051, -0.06945), 'LBXSGTSI': ('lin', 0.8042, 2.363),
            'LBXSIR': ('lin', 0.9776, -4.494), 'LBXSLDSI': ('lin', 0.8568, 2.062), 'LBXSTR': ('lin', 0.9655, -7.020), 'LBXSUA': ('lin', 0.9323, 0.2326)}
PCT_L = {'LBXSAL': 1.48, 'LBXSAPSI': 9.68, 'LBXSASSI': 0.59, 'LBXSATSI': 6.96, 'LBXSBU': -2.72, 'LBXSC3SI': -7.65, 'LBXSCA': 0.84, 'LBXSCH': 0.61, 'LBXSCLSI': -0.80,
         'LBXSCR': 1.25, 'LBXSGL': 4.31, 'LBXSGTSI': 0.74, 'LBXSIR': 3.57, 'LBXSKSI': 2.69, 'LBXSLDSI': 0.50, 'LBXSNASI': 0.60, 'LBXSPH': -2.23, 'LBXSTB': -6.60,
         'LBXSTP': 3.13, 'LBXSTR': 2.22, 'LBXSUA': -0.04}
rows = []
for c in MARK:
    b = beta[c]; med = DER[c].median(); logt = c in SKEW
    r = dict(marker=c, name=NAMES[c], panel='CBC' if c in CBC else 'Biochemistry', beta_per_SD=b, median=med)
    if b == 0: r.update(allow_pct=np.inf); rows.append(r); continue
    for s, lab in ((1, 'women'), (0, 'men')):
        q = sd[c] * bs[s] / abs(b)       # change on the model scale (units or log units) that moves BA by 1 year
        r['allow_pct_' + lab] = (np.exp(q) - 1) * 100 if logt else q / med * 100
        r['allow_units_' + lab] = med * (np.exp(q) - 1) if logt else q
    r['allow_pct'] = (r['allow_pct_women'] + r['allow_pct_men']) / 2
    x = H[c].dropna(); cv = (np.log(x.clip(lower=0.1)).std() * 100) if logt else (x.std() / x.mean() * 100)
    r['pop_CV_healthy'] = cv; r['desirable_bias_proxy'] = 0.25 * cv; r['ratio_allow_to_desirable'] = r['allow_pct'] / r['desirable_bias_proxy']
    if c in BRIDGE_J:
        ty, bb, a = BRIDGE_J[c]
        old = 10 ** (bb * np.log10(med) + a) if ty == 'log10' else (bb * med + a)   # published conversion of 2017-18 (new) values to the old scale
        r['nchs_diff_2017_pct'] = (med / old - 1) * 100
    r['nchs_diff_2021_pct'] = PCT_L.get(c, np.nan)
    r['direction'] = 'older if higher' if b > 0 else 'older if lower'
    rows.append(r)
R = pd.DataFrame(rows); R = R[R.allow_pct != np.inf].sort_values('allow_pct'); R.to_csv('out/v5_t_allowable_bias.csv', index=False)
pd.set_option('display.width', 250); print(R[['name', 'direction', 'median', 'allow_pct_women', 'allow_pct_men', 'allow_units_women', 'pop_CV_healthy', 'desirable_bias_proxy', 'ratio_allow_to_desirable', 'nchs_diff_2017_pct', 'nchs_diff_2021_pct']].round(2).to_string())
print('b ref', bs)
# Desirable bias from the Ricos et al. biological variation database (2014 edition, westgard.com listing)
RICOS_B = {'LBXSAL': 1.43, 'LBXSCLSI': 0.5, 'LBXSNASI': 0.23, 'LBXSKSI': 1.81, 'LBXSC3SI': 1.7, 'LBXSATSI': 11.48, 'LBXSASSI': 6.54, 'LBXSLDSI': 4.3,
           'LBXSAPSI': 6.72, 'LBXSTP': 1.36, 'LBXSGL': 2.34, 'LBXSCA': 0.82, 'LBXRDW': 1.7, 'LBXMCVSI': 1.26, 'LBXMC': 0.4, 'LBXRBCSI': 1.7, 'LBXPLTSI': 5.9,
           'LBXSGTSI': 11.06, 'LBXSUA': 4.87, 'LBXSBU': 5.57, 'LBXSCR': 3.96, 'LBXSCH': 4.1, 'LBXSIR': 8.8, 'LBXSPH': 3.38, 'LBXSTB': 8.95, 'LBXSTR': 9.57, 'LBXWBCSI': 6.05}
def years_at(c, pct):
    med = DER[c].median(); out = []
    for s in (0, 1):
        q = sd[c] * bs[s] / abs(beta[c]); out.append((np.log(1 + pct / 100) / q) if c in SKEW else (pct / 100 * med / q))
    return float(np.mean(out))
R['ricos_desirable_bias'] = R.marker.map(RICOS_B)
R['years_at_desirable_bias'] = [years_at(c, p) if pd.notna(p) else np.nan for c, p in zip(R.marker, R.ricos_desirable_bias)]
R['years_at_nchs_2017'] = [years_at(c, abs(p)) if pd.notna(p) else np.nan for c, p in zip(R.marker, R.get('nchs_diff_2017_pct', pd.Series(np.nan, index=R.index)))]
R.to_csv('out/v5_t_allowable_bias.csv', index=False)
print(R[['name', 'allow_pct', 'ricos_desirable_bias', 'years_at_desirable_bias', 'nchs_diff_2017_pct', 'years_at_nchs_2017']].round(2).to_string())
print('worst-case sum of years at desirable bias (all analytes adverse):', round(R.years_at_desirable_bias.sum(), 2), 'n analytes', R.ricos_desirable_bias.notna().sum())
