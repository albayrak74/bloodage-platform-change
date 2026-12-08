# G5 v11: Python re-computation of the proportional-hazards checks of assoc_v4.R (Schoenfeld test, period-specific hazard ratios)
import pandas as pd, numpy as np, warnings
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
D = pd.read_csv('out/forR.csv'); D['BAuse'] = np.where(D.set == 'DER', D.BA_en_oof, D.BA_en)
C2 = ['RIDAGEYR', 'female', 'C(RIDRETH1)', 'C(smoke)', 'BMXBMI', 'INDFMPIR', 'cvd', 'cancer', 'diabetes', 'ckd', 'liver', 'copd', 'htn_sr', 'n_rx', 'diuretic', 'statin']
RAW2 = ['smoke', 'BMXBMI', 'INDFMPIR', 'cvd', 'cancer', 'diabetes', 'ckd', 'liver', 'copd', 'htn_sr', 'n_rx', 'diuretic', 'statin']
CUTS = {'DER': [0, 5, 10, 25], 'V1': [0, 2, 4, 10], 'V2': [0, 1, 2, 10]}
rows = []
for s in ['DER', 'V1', 'V2']:
    d = D[(D.set == s) & (D.RIDAGEYR < 80)].copy(); x = d.BAuse; b = np.polyfit(d.RIDAGEYR, x, 1); r = x - (b[0] * d.RIDAGEYR + b[1]); d['g_en'] = r / r.std(ddof=1)
    dc = d.dropna(subset=RAW2).reset_index(drop=True)
    mm = smf.ols('fu_y ~ ' + ' + '.join(C2), dc).fit().model; X = pd.DataFrame(mm.exog[:, 1:], columns=[f'x{i}' for i in range(mm.exog.shape[1] - 1)])
    X = X.loc[:, X.std() > 0]; X = (X - X.mean()) / X.std(); X['x0'] = dc.g_en.values; X['T'] = dc.fu_y.clip(lower=1 / 24).values; X['E'] = dc.dead.values
    cph = CoxPHFitter().fit(X, 'T', 'E', fit_options=dict(step_size=0.5))
    t = proportional_hazard_test(cph, X, time_transform='km'); chi = float(t.summary.loc['x0', 'test_statistic']); p = float(t.summary.loc['x0', 'p'])
    rows.append(dict(set=s, analysis='Schoenfeld (km)', est=chi, lo=p, hi=np.nan))
    c = CUTS[s]
    for k in range(len(c) - 1):
        Xk = X.copy(); start = c[k]; stop = c[k + 1]
        Xk = Xk[Xk['T'] > start].copy(); Xk['E'] = np.where(Xk['T'] <= stop, Xk['E'], 0); Xk['T'] = np.minimum(Xk['T'], stop)
        Xk['entry'] = start
        ev = Xk.E == 1; keep = [c for c in Xk.columns if c in ('T', 'E', 'entry', 'x0') or (Xk[c].std() > 0 and Xk.loc[ev, c].std() > 0)]; Xk = Xk[keep]
        try: m = CoxPHFitter().fit(Xk, 'T', 'E', entry_col='entry', fit_options=dict(step_size=0.5))
        except Exception: m = CoxPHFitter(penalizer=1e-4).fit(Xk, 'T', 'E', entry_col='entry', fit_options=dict(step_size=0.5))
        sm = m.summary.loc['x0']
        rows.append(dict(set=s, analysis=f'period {k + 1} ({start}-{stop})', est=np.exp(sm['coef']), lo=np.exp(sm['coef lower 95%']), hi=np.exp(sm['coef upper 95%'])))
P = pd.DataFrame(rows)
R = pd.concat([pd.read_csv(f'results/t_assoc_{s}.csv') for s in ['DER', 'V1', 'V2']])
R = R[R.analysis.str.startswith(('Schoenfeld', 'period-specific'))][['set', 'analysis', 'exposure', 'HR', 'lo', 'hi']]
P.to_csv('out/v11_t_ph_check.csv', index=False); pd.set_option('display.width', 220); print(P.round(3).to_string()); print(R.round(3).to_string())
