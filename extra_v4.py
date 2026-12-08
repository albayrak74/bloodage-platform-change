import pandas as pd, numpy as np, json, warnings
from sksurv.metrics import concordance_index_ipcw
from sksurv.util import Surv
from fastc import cidx
from common import *
import statsmodels.api as sm
from lifelines import CoxPHFitter
warnings.filterwarnings('ignore'); rng = np.random.default_rng(5)
S = pd.read_pickle('out/scores.pkl')
def uno(d, s, tau): y = Surv.from_arrays(d.dead.astype(bool).values, d.fu_y.values); return concordance_index_ipcw(y, y, np.asarray(s), tau=tau)[0]
out = []
# 1. PhenoAge (needs CRP) vs BloodAge-EN on participants with CRP
for name, tau, pre in [('DER', 10.0, 'oof_'), ('V2', 3.0, '')]:
    d = S[(S.set == name) & S.PhenoAge.notna()].reset_index(drop=True)
    f = (lambda dd, s: cidx(dd.fu_y.values, dd.dead.values, s)) if name == 'DER' else (lambda dd, s: uno(dd, s, tau))
    e, p = d[pre + 'en'].values, d.PhenoAge.values; bt = []
    for _ in range(300):
        i = rng.integers(0, len(d), len(d)); bt.append((f(d.iloc[i], e[i]), f(d.iloc[i], p[i])))
    bt = np.array(bt)
    out.append(dict(set=name, n=len(d), deaths=int(d.dead.sum()), metric='Harrell' if name == 'DER' else f'Uno tau={tau}', EN=f(d, e), PhenoAge=f(d, p),
                    diff=float(np.mean(bt[:, 0] - bt[:, 1])), lo=float(np.percentile(bt[:, 0] - bt[:, 1], 2.5)), hi=float(np.percentile(bt[:, 0] - bt[:, 1], 97.5)),
                    PA_lo=np.percentile(bt[:, 1], 2.5), PA_hi=np.percentile(bt[:, 1], 97.5)))
pd.DataFrame(out).to_csv('out/t_phenoage.csv', index=False); print(pd.DataFrame(out).round(3))
# 2. calibration slopes (lifelines, robust) for all models
sl = []
for name, tau, pre in [('DER', 10.0, 'oof_'), ('V1', 5.0, ''), ('V2', 2.0, '')]:
    d = S[S.set == name]
    for mk in ['agesex', 'p8lin', 'en', 'gb']:
        r = d[f'{pre}r{int(tau)}_{mk}'].values; x = np.log(-np.log1p(-np.clip(r, 1e-12, 1 - 1e-12))); print(name, mk, 'nonfinite', int((~np.isfinite(x)).sum())); x = np.where(np.isfinite(x), x, np.nan)
        dd = pd.DataFrame({'t': np.minimum(d.fu_y, tau), 'e': ((d.dead == 1) & (d.fu_y <= tau)).astype(int), 'x': x}).dropna()
        c = CoxPHFitter().fit(dd, 't', 'e'); sl.append(dict(set=name, model=mk, slope=c.params_['x'], lo=c.confidence_intervals_.iloc[0, 0], hi=c.confidence_intervals_.iloc[0, 1]))
pd.DataFrame(sl).to_csv('out/t_slopes.csv', index=False); print(pd.DataFrame(sl).round(3))
# 3. Table 1 (unweighted n; survey-weighted means/percentages)
rows = []
def wmean(x, w): m = x.notna(); return np.average(x[m], weights=w[m])
for name in ['DER', 'V1', 'V2']:
    d = S[S.set == name]; w = svyw(d)
    r = {'set': name, 'n': len(d), 'deaths': int(d.dead.sum()), 'heart deaths': int(d.death_heart.sum()), 'cancer deaths': int(d.death_cancer.sum()),
         'median follow-up, y': d.fu_y.median(), 'follow-up IQR': f'{d.fu_y.quantile(.25):.1f}-{d.fu_y.quantile(.75):.1f}', 'age mean (unw)': d.RIDAGEYR.mean(), 'age sd': d.RIDAGEYR.std(),
         'age mean (w)': wmean(d.RIDAGEYR, w), 'aged>=65 % (unw)': 100 * (d.RIDAGEYR >= 65).mean(), 'aged>=80 % (unw)': 100 * (d.RIDAGEYR >= 80).mean(), 'women % (w)': 100 * wmean(d.female, w),
         'NH white % (w)': 100 * wmean((d.RIDRETH1 == 3).astype(float), w), 'NH black % (w)': 100 * wmean((d.RIDRETH1 == 4).astype(float), w), 'Mexican American % (w)': 100 * wmean((d.RIDRETH1 == 1).astype(float), w),
         'current smoker % (w)': 100 * wmean((d.smoke == 2).astype(float).where(d.smoke.notna()), w), 'BMI (w)': wmean(d.BMXBMI, w),
         'CVD % (w)': 100 * wmean(d.cvd, w), 'cancer % (w)': 100 * wmean(d.cancer, w), 'diabetes % (w)': 100 * wmean(d.diabetes, w), 'CKD % (w)': 100 * wmean(d.ckd, w),
         'statin % (w)': 100 * wmean(d.statin, w), 'diuretic % (w)': 100 * wmean(d.diuretic, w), 'FI-Lab mean (w)': wmean(d.FI_lab, w)}
    for c in ['LBXSAL', 'LBXSLDSI', 'LBXSATSI', 'LBXRDW', 'LBXMCVSI', 'LBXSGTSI']: r[NAMES[c] + ' median'] = d[c].median()
    rows.append(r)
T1 = pd.DataFrame(rows).T; T1.to_csv('out/t_table1.csv'); print(T1.to_string())
# 4. sex-specific decomposition of the 2015-2016 -> 2017-2018 change in BloodAge-EN (years), by marker
T = pd.read_pickle('out/T_shift.pkl'); dec = []
for s in (0, 1):
    a, b = T[(T.cycle == 'I') & (T.female == s)], T[(T.cycle == 'J') & (T.female == s)]
    for c in MARK: dec.append(dict(sex='women' if s else 'men', marker=NAMES[c], years=b['y_' + c].mean() - a['y_' + c].mean()))
dec = pd.DataFrame(dec).pivot(index='marker', columns='sex', values='years'); dec['abs'] = dec.abs().max(1); dec = dec.sort_values('abs', ascending=False)
dec.to_csv('out/t_decomp_IJ_bysex.csv'); print(dec.head(12).round(2))
dec2 = []
for s in (0, 1):
    a, b = T[(T.cycle == 'G') & (T.female == s)], T[(T.cycle == 'H') & (T.female == s)]
    for c in MARK: dec2.append(dict(sex='women' if s else 'men', marker=NAMES[c], years=b['y_' + c].mean() - a['y_' + c].mean()))
dec2 = pd.DataFrame(dec2).pivot(index='marker', columns='sex', values='years'); dec2['abs'] = dec2.abs().max(1); dec2 = dec2.sort_values('abs', ascending=False)
dec2.to_csv('out/t_decomp_GH_bysex.csv'); print(dec2.head(8).round(2))
