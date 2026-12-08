# G5 v9: independent re-computation in Python of the association analyses done in R (assoc_v4.R).
# Survey-weighted Cox / logistic / linear models are refitted with lifelines and statsmodels; point estimates should agree with
# svycoxph / svyglm, intervals use a cluster-robust (primary sampling unit) sandwich and can differ slightly from the Taylor-linearised ones.
# Multiple imputation (mice) is not repeated: the complete-case estimate is compared with the reported multiply imputed one.
import pandas as pd, numpy as np, warnings
from lifelines import CoxPHFitter
import statsmodels.api as sm, statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
D = pd.read_csv('out/forR.csv'); D['BAuse'] = np.where(D.set == 'DER', D.BA_en_oof, D.BA_en); D['psu'] = D.SDMVSTRA.astype(int).astype(str) + '_' + D.SDMVPSU.astype(int).astype(str)
C1 = ['RIDAGEYR', 'female', 'C(RIDRETH1)', 'C(smoke)', 'BMXBMI', 'INDFMPIR']; C2 = C1 + ['cvd', 'cancer', 'diabetes', 'ckd', 'liver', 'copd', 'htn_sr', 'n_rx', 'diuretic', 'statin']
RAW2 = ['smoke', 'BMXBMI', 'INDFMPIR', 'cvd', 'cancer', 'diabetes', 'ckd', 'liver', 'copd', 'htn_sr', 'n_rx', 'diuretic', 'statin']
def gapz(x, age):
    ok = x.notna(); b = np.polyfit(age[ok], x[ok], 1); r = x - (b[0] * age + b[1]); return r / r[ok].std(ddof=1), r[ok].std(ddof=1)
def cox(d, ex, cov, event='dead', time='fu_y', w='w'):
    X = smf.ols('fu_y ~ ' + ' + '.join([ex] + cov), d).fit().model.exog; names = smf.ols('fu_y ~ ' + ' + '.join([ex] + cov), d).fit().model.exog_names
    df = pd.DataFrame(X[:, 1:], columns=[f'x{i}' for i in range(X.shape[1] - 1)]); df['T'] = d[time].values; df['E'] = d[event].values; df['w'] = d[w].values / d[w].mean(); df['psu'] = d.psu.values
    k = names.index(ex) - 1
    df = df.loc[:, (df.std() > 0) | df.columns.isin(['T', 'E', 'w', 'psu'])] if False else df
    keep = [c for c in df.columns if c in ('T', 'E', 'w', 'psu') or df[c].std() > 0]; df = df[keep]
    try: m = CoxPHFitter().fit(df, 'T', 'E', weights_col='w', cluster_col='psu', robust=True)
    except Exception: m = CoxPHFitter(penalizer=1e-5).fit(df, 'T', 'E', weights_col='w', cluster_col='psu', robust=True)
    s = m.summary.loc[f'x{k}']
    return np.exp(s['coef']), np.exp(s['coef lower 95%']), np.exp(s['coef upper 95%'])
rows = []
def add(s, analysis, exposure, est, n): rows.append(dict(set=s, analysis=analysis, exposure=exposure, py=est[0], py_lo=est[1], py_hi=est[2], n=n))
for s in ['DER', 'V1', 'V2']:
    d = D[(D.set == s) & (D.RIDAGEYR < 80)].copy().reset_index(drop=True)
    d['g_en'], sd_en = gapz(d.BAuse, d.RIDAGEYR); rows.append(dict(set=s, analysis='SD of age gap (years)', exposure='BloodAge-EN', py=sd_en, n=len(d)))
    fi = d.FI_lab; ok = fi.notna(); b = np.polyfit(d.RIDAGEYR[ok], fi[ok], 1); r = fi - (b[0] * d.RIDAGEYR + b[1]); d['g_fi'] = (r - r[ok].mean()) / r[ok].std(ddof=1)
    dc = d.dropna(subset=RAW2).copy()
    for cv, lab in [(C1, 'COV1'), (C2, 'COV2')]:
        add(s, f'all-cause, {lab}, complete case, weighted', 'g_en', cox(dc, 'g_en', cv), len(dc))
        dd = dc[dc.g_fi.notna()]; add(s, f'all-cause, {lab}, complete case, weighted', 'g_fi', cox(dd, 'g_fi', cv), len(dd))
    for cause in ['death_heart', 'death_cancer']: add(s, f'{cause} cause-specific, COV2, weighted', 'g_en', cox(dc, 'g_en', C2, event=cause), len(dc))
    dh = dc[(dc.cvd == 0) & (dc.cancer == 0) & (dc.diabetes == 0) & (dc.ckd == 0) & (dc.liver == 0) & (dc.copd == 0)]
    add(s, 'all-cause, free of CVD/cancer/diabetes/CKD/liver disease/COPD, COV1', 'g_en', cox(dh, 'g_en', C1), len(dh))
    if s != 'V2':
        dl = dc[dc.fu_y > 2].copy(); dl['fu2'] = dl.fu_y - 2; add(s, 'all-cause, COV2, 2-year landmark', 'g_en', cox(dl, 'g_en', C2, time='fu2'), len(dl))
    dc['wi'] = dc.w / dc.p_incl; add(s, 'all-cause, COV2, survey x inverse-probability-of-inclusion weights', 'g_en', cox(dc, 'g_en', C2, w='wi'), len(dc))
    d6 = dc[dc.RIDAGEYR >= 60]
    for y in ['adl_diff', 'mob_diff', 'srh_poor']:
        for cv, lab in [(C1, 'COV1'), (C2, 'COV2')]:
            dd = d6[d6[y].notna()]; m = smf.glm(f'{y} ~ ' + ' + '.join(['g_en'] + cv), dd, family=sm.families.Binomial(), freq_weights=dd.w / dd.w.mean()).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(dd.psu)[0]})
            ci_ = m.conf_int().loc['g_en']; add(s, f'{y}, age 60-79, OR per SD, {lab}', 'g_en', (np.exp(m.params['g_en']), np.exp(ci_[0]), np.exp(ci_[1])), len(dd))
    if d6.DSST.notna().sum() > 500:
        dd = d6[d6.DSST.notna()]
        for cv, lab in [(C1, 'COV1'), (C2, 'COV2')]:
            m = smf.wls('DSST ~ ' + ' + '.join(['g_en'] + cv), dd, weights=dd.w).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(dd.psu)[0]}); ci_ = m.conf_int().loc['g_en']
            add(s, f'DSST score, age 60-79, beta per SD, {lab}', 'g_en', (m.params['g_en'], ci_[0], ci_[1]), len(dd))
    d5 = dc[(dc.RIDAGEYR >= 65) & dc.g_fi.notna()]
    add(s, 'age 65-79, all-cause, COV2, model: g_en', 'g_en', cox(d5, 'g_en', C2), len(d5)); add(s, 'age 65-79, all-cause, COV2, model: g_en + g_fi', 'g_en', cox(d5, 'g_en', C2 + ['g_fi']), len(d5))
    if s == 'V2':
        dc['cycJ'] = (dc.cycle == 'J').astype(int); add(s, 'all-cause, COV2 + survey cycle, complete case, weighted', 'g_en', cox(dc, 'g_en', C2 + ['cycJ']), len(dc))
        g2 = dc.groupby('cycle').g_en.transform(lambda x: (x - x.mean())); dc['g_en_c'] = g2 / g2.std(ddof=1); add(s, 'all-cause, COV2, age gap centred within cycle, weighted', 'g_en_c', cox(dc, 'g_en_c', C2), len(dc))
        rows.append(dict(set=s, analysis='SD of age gap centred within cycle (years)', exposure='BloodAge-EN', py=float(g2.std(ddof=1) * sd_en), n=len(dc)))
    rows.append(dict(set=s, analysis='correlation, age 65-79', exposure='g_en vs g_fi', py=np.corrcoef(d5.g_en, d5.g_fi)[0, 1], n=len(d5)))
P = pd.DataFrame(rows)
R = pd.concat([pd.read_csv(f'results/t_assoc_{s}.csv') for s in ['DER', 'V1', 'V2']]).rename(columns={'HR': 'R', 'lo': 'R_lo', 'hi': 'R_hi', 'n': 'R_n'})
R['exposure'] = R.exposure.replace({'BloodAge-EN': 'BloodAge-EN'})
M = P.merge(R[['set', 'analysis', 'exposure', 'R', 'R_lo', 'R_hi', 'R_n']], on=['set', 'analysis', 'exposure'], how='left')
M['diff'] = M.py - M.R; M['n_same'] = M.n == M.R_n; M.to_csv('out/v9_t_assoc_check.csv', index=False)
pd.set_option('display.width', 260); pd.set_option('display.max_rows', 200)
print(M[['set', 'analysis', 'exposure', 'py', 'R', 'diff', 'py_lo', 'R_lo', 'py_hi', 'R_hi', 'n', 'R_n']].round(3).to_string())
print('unmatched', M.R.isna().sum(), 'max |diff| point estimates', M['diff'].abs().max())
# complete-case vs reported multiple-imputation primary estimate
for s in ['DER', 'V1', 'V2']:
    r = R[(R.set == s) & R.analysis.str.contains('PRIMARY')].iloc[0]; c = M[(M.set == s) & (M.analysis == 'all-cause, COV2, complete case, weighted') & (M.exposure == 'g_en')].iloc[0]
    print(s, 'MI (R, reported) %.3f (%.3f-%.3f) | complete case (Python) %.3f (%.3f-%.3f)' % (r.R, r.R_lo, r.R_hi, c.py, c.py_lo, c.py_hi))
