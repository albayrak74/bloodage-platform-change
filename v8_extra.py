# G5 v8: additional analyses requested at final review.
#  (1) analytical bias that shifts PhenoAge (published coefficients; exactly linear in its inputs) by one year, next to BloodAge-EN
#  (2) sensitivity of the main results to the derivation period: BloodAge-EN refitted in 2003-2010 only
#      (one laboratory, Beckman Synchron LX20 / UniCel DxC 800), same procedure
#  (3) joint segmented model with a design-based bootstrap (primary sampling units resampled within strata and cycle)
import pandas as pd, numpy as np, json, warnings
from scipy import stats, optimize
from sklearn.model_selection import KFold
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.util import Surv
warnings.filterwarnings('ignore')
from common import *
import v5_core as C
rng = np.random.default_rng(88)
A = C.build_all(); A10 = A[A.cycle.isin(C.CYC)].copy(); W = C.strw(A10)
DER = A10[A10.cycle.isin(list('DEF'))]; MEDD = DER[MARK].median()   # 2005-2010 median, as in v5_allowable.py and Table 4
BRIDGE_J = {'LBXSAL': (1.044, 0.01128), 'LBXSCR': (1.051, -0.06945)}   # old = b*new + a (linear equations among PhenoAge inputs); ALP is log10
# ---------- (1) PhenoAge ----------
PA = {'LBXSAL': (-0.0336, 10.0, 'g/L'), 'LBXSCR': (0.0095, 88.4, 'µmol/L'), 'LBXSGL': (0.1953, 0.0555, 'mmol/L'), 'LBXLYPCT': (-0.0120, 1, 'percentage points'),
      'LBXMCVSI': (0.0268, 1, 'fL'), 'LBXRDW': (0.3306, 1, 'percentage points'), 'LBXSAPSI': (0.00188, 1, 'U/L'), 'LBXWBCSI': (0.0554, 1, '10^9/L')}
SC = 0.090165; rows = []
for c, (b, f, u) in PA.items():
    med = MEDD[c] * f; one = SC / abs(b)                         # units of the PhenoAge input that shift PhenoAge by one year
    r = dict(marker=c, name=NAMES[c], unit=u, direction='older if higher' if b > 0 else 'older if lower', median=med, pheno_units=one, pheno_pct=one / med * 100)
    be = C.beta[c]
    if be != 0:
        q = np.mean([C.sd[c] * C.bref[s] / abs(be) for s in (0, 1)])
        r['en_pct'] = ((np.exp(q) - 1) if be > 0 else (1 - np.exp(-q))) * 100 if c in SKEW else q / MEDD[c] * 100
    if c in BRIDGE_J:
        bb, a = BRIDGE_J[c]; m0 = MEDD[c]; diff = m0 - (bb * m0 + a); r['diff2017_pct'] = (m0 / (bb * m0 + a) - 1) * 100; r['pheno_years_2017'] = b * diff * f / SC
    if c == 'LBXSAPSI':
        m0 = MEDD[c]; old = 10 ** (1.001 * np.log10(m0) - 0.04294); r['diff2017_pct'] = (m0 / old - 1) * 100; r['pheno_years_2017'] = b * (m0 - old) / SC
    rows.append(r)
P = pd.DataFrame(rows); P.to_csv('out/v8_t_phenoage_bias.csv', index=False); pd.set_option('display.width', 250); print(P.round(2).to_string()); print('sum pheno years 2017', P.pheno_years_2017.sum())
# ---------- (2) derivation restricted to 2003-2010 ----------
S = pd.read_pickle('out/scores.pkl')
def logt(d):
    d = d.copy()
    for c in SKEW: d[c] = np.log(d[c].clip(lower=0.1))
    return d
def fit_en(tr, cols, seed=1):
    trl = logt(tr); mu = trl[cols].mean(); sdv = trl[cols].std().replace(0, 1); X = ((trl[cols] - mu) / sdv).values; y = Surv.from_arrays(tr.dead.astype(bool), tr.fu_y)
    m = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=1e-4, n_alphas=60, fit_baseline_model=False).fit(X, y); al = m.alphas_; dev = np.zeros(len(al))
    for a, b in KFold(5, shuffle=True, random_state=seed).split(X):
        mm = CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=al, fit_baseline_model=False).fit(X[a], y[a])
        for j, x in enumerate(al): dev[j] -= cox_pl(mm.predict(X[b], alpha=x), tr.fu_y.values[b], tr.dead.values[b])
    j = int(np.argmin(dev)); return pd.Series(m.coef_[:, j], index=cols), mu, sdv, float(al[j])
def ref_slopes(tr):
    out = {}
    for s in (0, 1):
        t = tr[(tr.female == s) & (tr.RIDAGEYR < 80)]
        out[s] = optimize.minimize(lambda bb: -cox_pl(bb[0] * (t.RIDAGEYR.values - 50) / 10, t.fu_y.values, t.dead.values), [1.0]).x[0] / 10
    return out
def contributions(d, beta, mu, sdv, bs):
    z = (logt(d)[ALL] - mu[ALL]) / sdv[ALL]; b = np.where(d.female.values == 1, bs[1], bs[0]); return (z * beta[ALL]).div(b, axis=0)
WIN = list('DEFGHIJ')
def joint(y):
    x = np.array([C.MID[k] for k in WIN], float); X = np.column_stack([np.ones(7), x - x.mean(), [k in 'HIJ' for k in WIN], [k == 'J' for k in WIN]]).astype(float)
    yy = np.array([y[k] for k in WIN]); b, *_ = np.linalg.lstsq(X, yy, rcond=None); s2 = float(np.sum((yy - X @ b) ** 2) / 3); se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X))); q = stats.t.ppf(0.975, 3)
    return b[2], b[2] - q * se[2], b[2] + q * se[2], b[3], b[3] - q * se[3], b[3] + q * se[3]
def cyc_means(d, cols): return pd.DataFrame({k: {c: C.std_mean(g, c, W) for c in cols} for k, g in d.groupby('cycle')}).T
res = []
for lab, cyc in [('1999-2010 (primary)', list('ABCDEF')), ('2003-2010 (one laboratory, Beckman Synchron)', list('CDEF'))]:
    tr = S[S.cycle.isin(cyc)].reset_index(drop=True); beta, mu, sdv, al = fit_en(tr, ALL); bs = ref_slopes(tr)
    Y = contributions(A10, beta, mu, sdv, bs); T = A10[['cycle', 'female', 'agegrp']].copy(); T['BIO'] = Y[BIO].sum(1).values; T['CBC'] = Y[CBC].sum(1).values
    for c in ['LBXSAL', 'LBXSCLSI', 'LBXRDW']: T[c] = Y[c].values
    M = cyc_means(T, ['BIO', 'CBC', 'LBXSAL', 'LBXSCLSI', 'LBXRDW']); r = dict(derivation=lab, n=len(tr), deaths=int(tr.dead.sum()), alpha=al, nonzero=int((beta != 0).sum()), b_men=bs[0], b_women=bs[1])
    r['adjacent_chem_2017'] = M.loc['J', 'BIO'] - M.loc['I', 'BIO']
    j = joint(M['BIO']); r.update(chem2017=j[3], chem2017_lo=j[4], chem2017_hi=j[5]); j = joint(M['CBC']); r.update(cbc2013=j[0], cbc2013_lo=j[1], cbc2013_hi=j[2])
    j = joint(M['LBXRDW']); r.update(rdw2013=j[0], rdw2013_lo=j[1], rdw2013_hi=j[2]); r['alb2017'] = joint(M['LBXSAL'])[3]; r['cl2017'] = joint(M['LBXSCLSI'])[3]
    for c, nm in [('LBXSCLSI', 'chloride'), ('LBXSNASI', 'sodium'), ('LBXSAL', 'albumin'), ('LBXRDW', 'RDW')]:
        r['oneyr_pct_' + nm] = np.mean([sdv[c] * bs[s] / abs(beta[c]) for s in (0, 1)]) / MEDD[c] * 100 if beta[c] != 0 else np.nan
    for nm, d in [('V1', S[S.set == 'V1']), ('V2', S[S.set == 'V2'])]:
        lp = ((logt(d)[ALL] - mu[ALL]) / sdv[ALL]) @ beta[ALL]; r['harrell_' + nm] = __import__('fastc').cidx(d.fu_y.values, d.dead.values, lp.values) if hasattr(__import__('fastc'), 'cidx') else np.nan
    res.append(r)
R = pd.DataFrame(res); R.to_csv('out/v8_t_derivation_sensitivity.csv', index=False); print(R.T.round(3).to_string())
# ---------- (3) design-based bootstrap of the joint model ----------
TA = A10[['cycle', 'female', 'agegrp', 'SDMVSTRA', 'SDMVPSU', 'yrs_BIO', 'yrs_CBC', 'y_LBXRDW']].copy(); TA['gap'] = A10.BA_en - A10.RIDAGEYR
cols = ['gap', 'yrs_BIO', 'yrs_CBC', 'y_LBXRDW']; TA = TA[TA.cycle.isin(WIN)]
groups = {k: {st: [g2 for _, g2 in g.groupby('SDMVPSU')] for st, g in d.groupby('SDMVSTRA')} for k, d in TA.groupby('cycle')}
print('PSUs per cycle', {k: sum(len(v) for v in g.values()) for k, g in groups.items()})
BS = {c: [] for c in cols}
for it in range(500):
    parts = []
    for k, strata in groups.items():
        for st, psus in strata.items():
            for i in rng.integers(0, len(psus), len(psus)): parts.append(psus[i])
    Mb = cyc_means(pd.concat(parts, ignore_index=True), cols)
    for c in cols: j = joint(Mb[c]); BS[c].append((j[0], j[3]))
M0 = cyc_means(TA, cols); out = []
for c in cols:
    j = joint(M0[c]); b = np.array(BS[c]); out.append(dict(var=c, step2013=j[0], d13_lo=np.percentile(b[:, 0], 2.5), d13_hi=np.percentile(b[:, 0], 97.5), step2017=j[3], d17_lo=np.percentile(b[:, 1], 2.5), d17_hi=np.percentile(b[:, 1], 97.5)))
pd.DataFrame(out).to_csv('out/v8_t_joint_psu_bootstrap.csv', index=False); print(pd.DataFrame(out).round(2).to_string())
