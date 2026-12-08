# G5 v5: shared cohort builder. Reproduces the v4 analysis cohort (cycles A-J) from out/p7.pkl and adds the
# 2017-March 2020 pre-pandemic (P, Roche cobas 6000) and August 2021-August 2023 (L, Roche cobas 8000) cycles.
# BloodAge-EN is computed from the frozen v4 model file (bloodage_en_model.json); no refitting.
import pandas as pd, numpy as np, json, os
from common import *
MJ = json.load(open('bloodage_en_model.json'))
beta = pd.Series(MJ['beta']); mu = pd.Series(MJ['mean']); sd = pd.Series(MJ['sd']); H0 = {float(k): v for k, v in MJ['H0'].items()}
bref = {s: MJ['ref_models'][str(s)]['b'] for s in (0, 1)}; H0ref = {s: MJ['ref_models'][str(s)]['H0_10y_at_age50'] for s in (0, 1)}
CYC = list('ABCDEFGHIJ'); YEAR = dict(zip(CYC, ['1999-00', '2001-02', '2003-04', '2005-06', '2007-08', '2009-10', '2011-12', '2013-14', '2015-16', '2017-18']))
YEAR.update({'P': '2017-Mar 2020', 'L': '2021-23'})
MID = dict(zip(CYC, [2000 + 2 * i for i in range(10)])); MID.update({'P': 2018.6, 'L': 2022.5})
def tr(d):
    d = d.copy()
    for c in SKEW: d[c] = np.log(d[c].clip(lower=0.1))
    return d
def untr(d):
    d = d.copy()
    for c in SKEW: d[c] = np.exp(d[c])
    return d
def lp_en(d_raw): return ((tr(d_raw)[ALL] - mu[ALL]) / sd[ALL]) @ beta[ALL]
def ba(lp, f):
    f = np.asarray(f); b = np.where(f == 1, bref[1], bref[0]); h = np.where(f == 1, H0ref[1], H0ref[0])
    return 50 + (np.log(H0[10.0]) + np.asarray(lp) - np.log(h)) / b
def contrib_years(d_raw):
    """per-analyte contribution to BloodAge-EN in years (linear model: beta_j * z_j / b_sex)"""
    z = (tr(d_raw)[ALL] - mu[ALL]) / sd[ALL]; bs = np.where(d_raw.female.values == 1, bref[1], bref[0])
    return (z * beta[ALL]).div(bs, axis=0)
def base_cohort():
    """cycles A-J as in v4: >=30 of 36 analytes, missing analytes filled with derivation sex-specific medians"""
    D = pd.read_pickle('out/p7.pkl'); D['n_mark_raw'] = D[MARK].notna().sum(1); D = D[D.n_mark_raw >= 30].copy()
    MED = D[D.cycle.isin(list('ABCDEF'))].groupby('female')[MARK].median()
    return D, MED
def read(f): return pd.read_sas(f'data/{f}.xpt', format='xport')
def new_cycle(k, MED):
    if k == 'P': dm, bio, cbc, bmx, smq, wcol = read('P_DEMO'), read('P_BIOPRO'), read('P_CBC'), read('P_BMX'), read('P_SMQ'), 'WTMECPRP'
    else: dm, bio, cbc, bmx, smq, wcol = read('DEMO_L'), read('BIOPRO_L'), read('CBC_L'), read('BMX_L'), read('SMQ_L'), 'WTMEC2YR'
    d = dm[['SEQN', 'RIDAGEYR', 'RIAGENDR', 'RIDRETH1', 'RIDEXPRG', 'SDMVPSU', 'SDMVSTRA', wcol]].rename(columns={wcol: 'W'})
    d = d.merge(bio[['SEQN'] + [c for c in BIO if c in bio]], on='SEQN', how='left').merge(cbc[['SEQN'] + CBC], on='SEQN', how='left')
    d = d.merge(bmx[['SEQN', 'BMXBMI']], on='SEQN', how='left').merge(smq[['SEQN', 'SMQ020', 'SMQ040']], on='SEQN', how='left')
    d = d[(d.RIDAGEYR >= 20) & (d.RIDEXPRG != 1)].copy(); d['cycle'] = k; d['female'] = (d.RIAGENDR == 2).astype(int)
    d['RIDAGEYR'] = d.RIDAGEYR.clip(upper=80)
    d['smoke'] = np.where(d.SMQ020 == 2, 0, np.where(d.SMQ040.isin([1, 2]), 2, np.where(d.SMQ020 == 1, 1, np.nan)))
    d['n_mark_raw'] = d[MARK].notna().sum(1); d = d[d.n_mark_raw >= 30].copy()
    return d
def fill(D, MED):
    D = D.copy()
    for s in (0, 1):
        m = D.female == s; D.loc[m, MARK] = D.loc[m, MARK].fillna(MED.loc[s])
    return D
def score(D):
    D = D.copy(); D['lp_en'] = lp_en(D).values; D['BA_en'] = ba(D.lp_en.values, D.female.values)
    Y = contrib_years(D); D['yrs_CBC'] = Y[CBC].sum(1).values; D['yrs_BIO'] = Y[BIO].sum(1).values
    for c in MARK: D['y_' + c] = Y[c].values
    D['agegrp'] = pd.cut(D.RIDAGEYR, [19, 39, 59, 79, 81], labels=['20-39', '40-59', '60-79', '80+'])
    D['healthy'] = (D.RIDAGEYR < 40) & (D.smoke == 0) & D.BMXBMI.between(18.5, 24.9)
    return D
def weights(D):
    """2-year MEC weight for single cycles (4-year for 1999-2002 per NCHS); pre-pandemic file weight for P"""
    w = D.WTMEC2YR.copy() if 'WTMEC2YR' in D else pd.Series(np.nan, index=D.index)
    if 'W' in D: w = w.fillna(D.W)
    ab = D.cycle.isin(['A', 'B']) & D.WTMEC4YR.notna() if 'WTMEC4YR' in D else False
    if 'WTMEC4YR' in D: w = np.where(D.cycle.isin(['A', 'B']), D.WTMEC4YR, w)
    return np.asarray(w, float)
def build_all():
    if os.path.exists('out/v5_all.pkl'): return pd.read_pickle('out/v5_all.pkl')
    D, MED = base_cohort(); D = fill(D, MED)
    P, L = new_cycle('P', MED), new_cycle('L', MED)
    raw_missing = {k: float(1 - d[MARK].notna().values.mean()) for k, d in [('P', P), ('L', L)]}
    P, L = fill(P, MED), fill(L, MED)
    A = pd.concat([D, P, L], ignore_index=True); A = score(A); A['w'] = weights(A)
    A.to_pickle('out/v5_all.pkl'); json.dump({'missing_fraction_PL': raw_missing, 'n': A.cycle.value_counts().to_dict()}, open('out/v5_cohort_info.json', 'w'), indent=1)
    MED.to_csv('out/v5_der_medians.csv'); return A
STRW = None
def strw(A):
    T = A[A.cycle.isin(CYC)]; return T.groupby(['female', 'agegrp'], observed=True).size() / len(T)
def std_mean(d, col, W):
    g = d.groupby(['female', 'agegrp'], observed=True)[col].mean(); w = W.reindex(g.index).fillna(0); return float((g * w).sum() / w.sum())
if __name__ == '__main__':
    A = build_all(); print(A.cycle.value_counts().sort_index())
    old = pd.read_csv('results/t_bycycle.csv')
    for k in CYC + ['P', 'L']:
        d = A[(A.cycle == k) & (A.RIDAGEYR < 80)]; g = np.average(d.BA_en - d.RIDAGEYR, weights=d.w)
        o = old[old.cycle == k].BAgap_w.values; print(k, YEAR[k], len(A[A.cycle == k]), round(g, 3), 'v4:', o.round(3) if len(o) else '-')
    print(json.load(open('out/v5_cohort_info.json')))
