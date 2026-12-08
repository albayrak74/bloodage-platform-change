# G5 v4 step 3: marker trajectories over 10 cycles, natural experiments at documented boundaries, decomposition, harmonisation scenarios
import pandas as pd, numpy as np, json, warnings
from sksurv.metrics import concordance_index_ipcw
from sksurv.util import Surv
from common import *
warnings.filterwarnings('ignore'); rng = np.random.default_rng(7)
S = pd.read_pickle('out/scores.pkl'); MJ = json.load(open('out/bloodage_en_model.json'))
CYC = list('ABCDEFGHIJ'); YEAR = dict(zip(CYC, ['1999-00', '2001-02', '2003-04', '2005-06', '2007-08', '2009-10', '2011-12', '2013-14', '2015-16', '2017-18']))
def tr(d):
    d = d.copy()
    for c in SKEW: d[c] = np.log(d[c].clip(lower=0.1))
    return d
T = tr(S); T['agegrp'] = pd.cut(T.RIDAGEYR, [19, 39, 59, 79, 81], labels=['20-39', '40-59', '60-79', '80+'])
REF = T[T.cycle.isin(['D', 'E', 'F'])]; SDREF = REF[MARK].std()
STRW = T.groupby(['female', 'agegrp'], observed=True).size() / len(T)
def std_stat(d, col, fun='median'):
    g = d.groupby(['female', 'agegrp'], observed=True)[col].agg(fun); w = STRW.reindex(g.index).fillna(0); return float((g * w).sum() / w.sum())
healthy = (T.RIDAGEYR < 40) & (T.smoke == 0) & T.BMXBMI.between(18.5, 24.9)
# ---------- 1. trajectories ----------
rows = []
for c in MARK:
    ref = std_stat(REF, c)
    for k in CYC:
        d = T[T.cycle == k]; rows.append(dict(marker=c, name=NAMES[c], cycle=k, years=YEAR[k], panel='CBC' if c in CBC else 'Biochemistry',
                                              z_all=(std_stat(d, c) - ref) / SDREF[c], z_healthy=(d[healthy[d.index]][c].median() - REF[healthy[REF.index]][c].median()) / SDREF[c]))
traj = pd.DataFrame(rows); traj.to_csv('out/t_trajectories.csv', index=False)
# ---------- 2. boundary steps (age-sex standardised mean difference, SD units, bootstrap CI) ----------
def step(d0, d1, c):
    return (std_stat(d1, c, 'mean') - std_stat(d0, c, 'mean')) / SDREF[c]
steps = []
for a, b in zip(CYC[:-1], CYC[1:]):
    d0, d1 = T[T.cycle == a], T[T.cycle == b]
    for c in MARK:
        est = step(d0, d1, c); bb = []
        for _ in range(100):
            bb.append(step(d0.sample(len(d0), replace=True, random_state=rng.integers(1e9)), d1.sample(len(d1), replace=True, random_state=rng.integers(1e9)), c))
        steps.append(dict(boundary=f'{YEAR[a]} to {YEAR[b]}', b=a + b, marker=c, name=NAMES[c], panel='CBC' if c in CBC else 'Biochemistry', step=est, lo=np.percentile(bb, 2.5), hi=np.percentile(bb, 97.5)))
steps = pd.DataFrame(steps); steps.to_csv('out/t_steps.csv', index=False)
summ = steps.assign(abs=steps.step.abs()).groupby(['b', 'panel'])['abs'].agg(['mean', 'median', 'max']).unstack(); summ.to_csv('out/t_steps_summary.csv')
print(summ.round(3))
# ---------- 3. EN linear predictor decomposition and biological-age shift by cycle ----------
beta = pd.Series(MJ['beta']); mu = pd.Series(MJ['mean']); sd = pd.Series(MJ['sd'])
def en_lp(d):  # d on transformed scale
    z = (d[ALL] - mu[ALL]) / sd[ALL]; return z @ beta[ALL], z * beta[ALL]
bref = {0: MJ['ref_models']['0']['b'], 1: MJ['ref_models']['1']['b']}; H0ref = {0: MJ['ref_models']['0']['H0_10y_at_age50'], 1: MJ['ref_models']['1']['H0_10y_at_age50']}
H0 = {float(k): v for k, v in MJ['H0'].items()}
def ba(lp, female):
    b = np.where(female == 1, bref[1], bref[0]); h = np.where(female == 1, H0ref[1], H0ref[0]); return 50 + (np.log(H0[10.0]) + lp - np.log(h)) / b
lp, contrib = en_lp(T); T['lp_en'] = lp; T['BA_chk'] = ba(lp.values, T.female.values)
print('BA check max abs diff', float(np.nanmax(np.abs(T.BA_chk - S.BA_en))))
bavg = np.where(T.female == 1, bref[1], bref[0])
yrs = contrib[MARK].div(bavg, axis=0)  # contribution in years
T['yrs_CBC'] = yrs[CBC].sum(1); T['yrs_BIO'] = yrs[BIO].sum(1)
for c in MARK: T['y_' + c] = yrs[c]
W = svyw  # weights recomputed within cycle groups
byc = []
for k in CYC:
    d = T[(T.cycle == k)]; d79 = d[d.RIDAGEYR < 80]; w = d79.WTMEC2YR if k not in 'AB' else d79.WTMEC4YR
    row = dict(cycle=k, years=YEAR[k], n=len(d), BAgap_w=np.average(d79.BA_en - d79.RIDAGEYR, weights=w), BAgap_u=(d79.BA_en - d79.RIDAGEYR).mean(),
               CBC_yrs=std_stat(d, 'yrs_CBC', 'mean'), BIO_yrs=std_stat(d, 'yrs_BIO', 'mean'), FI_lab=std_stat(d.dropna(subset=['FI_lab']), 'FI_lab', 'mean'))
    if d.PhenoAge.notna().mean() > 0.9: row['PAgap_w'] = np.average((d79.PhenoAge - d79.RIDAGEYR).fillna(0), weights=w * d79.PhenoAge.notna())
    for s in (0, 1):
        ds = d79[d79.female == s]; ws = ds.WTMEC2YR if k not in 'AB' else ds.WTMEC4YR; row[f'BAgap_w_{"women" if s else "men"}'] = np.average(ds.BA_en - ds.RIDAGEYR, weights=ws)
    byc.append(row)
byc = pd.DataFrame(byc); byc.to_csv('out/t_bycycle.csv', index=False); print(byc.round(2).to_string())
# decomposition of the change in biological age at each boundary into CBC and biochemistry marker contributions (age-sex standardised)
dec = []
for a, b in zip(CYC[:-1], CYC[1:]):
    d0, d1 = T[T.cycle == a], T[T.cycle == b]
    r = dict(b=a + b, boundary=f'{YEAR[a]} to {YEAR[b]}', CBC=std_stat(d1, 'yrs_CBC', 'mean') - std_stat(d0, 'yrs_CBC', 'mean'), BIO=std_stat(d1, 'yrs_BIO', 'mean') - std_stat(d0, 'yrs_BIO', 'mean'))
    for c in MARK: r[c] = std_stat(d1, 'y_' + c, 'mean') - std_stat(d0, 'y_' + c, 'mean')
    dec.append(r)
dec = pd.DataFrame(dec); dec.to_csv('out/t_decomposition.csv', index=False); print(dec[['boundary', 'CBC', 'BIO']].round(2).to_string())
T.to_pickle('out/T_shift.pkl')
