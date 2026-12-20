# G5 v13 (Clinica Chimica Acta version): does the platform effect generalise beyond BloodAge-EN?
# The same natural-experiment estimators are applied to three established blood-based ageing measures:
#   PhenoAge (published coefficients; C-reactive protein held at the sex-specific 1999-2010 median, because CRP was not
#            measured in 2011-2014 and its assay changed independently of the chemistry panel; the full PhenoAge with
#            measured CRP is reported where CRP exists on both sides of a boundary),
#   KDM biological age (Klemera-Doubal method, eight PhenoAge analytes other than CRP, fitted in 1999-2010; as in v4),
#   homeostatic dysregulation (HD; Mahalanobis distance of the 36 analytes from a healthy young reference, log scale).
# For each measure: cycle-level age-sex-standardised means; segmented (trend-adjusted) step at the documented chemistry
# boundary (2015-16 -> 2017-18) and CBC boundary (2011-12 -> 2013-14); comparison boundaries; correction of 2017-18 with
# the NCHS bridging equations (and published mean differences); predicted vs observed change at the 2021 cobas upgrade;
# design-based intervals (primary sampling units resampled within strata and cycle, 500 resamples).
# Gaps are computed at 20-79 years (participants coded 80 have no exact age); all-age results are given as sensitivity.
import pandas as pd, numpy as np, json, warnings, sys
from scipy import stats
from v5_core import *
from rw import rw_pick
warnings.filterwarnings('ignore'); rng = np.random.default_rng(1313)
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 500
A = build_all().copy()
# ---- CRP for the two later files ----
for k, f in [('P', 'P_HSCRP'), ('L', 'HSCRP_L')]:
    c = read(f)[['SEQN', 'LBXHSCRP']]; m = A.cycle == k
    A.loc[m, 'CRP'] = A.loc[m, ['SEQN']].merge(c, on='SEQN', how='left').LBXHSCRP.values / 10
A['logCRP'] = np.log(A.CRP.clip(lower=0.01))
DER = A[A.cycle.isin(list('ABCDEF'))]
CRPMED = DER.groupby('female').logCRP.median()
# ---- PhenoAge ----
PAB = {'LBXSAL': -0.0336 * 10, 'LBXSCR': 0.0095 * 88.4, 'LBXSGL': 0.1953 * 0.0555, 'LBXLYPCT': -0.0120, 'LBXMCVSI': 0.0268, 'LBXRDW': 0.3306,
       'LBXSAPSI': 0.00188, 'LBXWBCSI': 0.0554}   # per conventional NHANES unit
def pheno(d, crp=None):
    lc = d.female.map(CRPMED).values if crp is None else crp
    xb = -19.907 + sum(b * d[c].values for c, b in PAB.items()) + 0.0954 * lc + 0.0804 * d.RIDAGEYR.values
    g_ = 0.0076927; return 141.50225 + (np.log(0.00553 * (np.exp(120 * g_) - 1) / g_) + xb) / 0.090165
def pheno_contrib(d):  # years contributed by each analyte relative to the derivation mean (linear in inputs)
    return pd.DataFrame({c: b * (d[c].values - DER[c].mean()) / 0.090165 for c, b in PAB.items()}, index=d.index)
# ---- KDM (fitted on the log-transformed 1999-2010 data, eight analytes) ----
TD = tr(DER); KPAR = {}; rs = []
for c in P8:
    k, q = np.polyfit(TD.RIDAGEYR, TD[c], 1); s = np.std(TD[c] - (k * TD.RIDAGEYR + q)); KPAR[c] = (k, q, s); rs.append(abs(np.corrcoef(TD.RIDAGEYR, TD[c])[0, 1]))
rs = np.array(rs); rchar = np.sum(rs ** 2 / np.sqrt(1 - rs ** 2)) / np.sum(rs / np.sqrt(1 - rs ** 2))
KDEN = sum((k / s) ** 2 for k, q, s in KPAR.values())
_num = sum(((TD[c] - q) * k / s ** 2) for c, (k, q, s) in KPAR.items()); _dl = _num / KDEN - TD.RIDAGEYR
SBA2 = float(max(np.mean((_dl - _dl.mean()) ** 2) - ((1 - rchar ** 2) / rchar ** 2) * ((TD.RIDAGEYR.max() - TD.RIDAGEYR.min()) ** 2 / (12 * len(P8))), 1.0))
def kdm_terms(d):
    t = tr(d); return pd.DataFrame({c: (t[c].values - q) * k / s ** 2 / (KDEN + 1 / SBA2) for c, (k, q, s) in KPAR.items()}, index=d.index)
def kdm(d): return kdm_terms(d).sum(1).values + d.RIDAGEYR.values / SBA2 / (KDEN + 1 / SBA2)
# ---- homeostatic dysregulation ----
REF = tr(DER[(DER.RIDAGEYR < 40) & (DER.smoke == 0) & DER.BMXBMI.between(18.5, 24.9)])
HDP = {s: (REF[REF.female == s][MARK].mean().values, np.linalg.inv(np.cov(REF[REF.female == s][MARK].values.T))) for s in (0, 1)}
def hd(d):
    t = tr(d)[MARK].values; out = np.empty(len(d)); f = d.female.values
    for s in (0, 1):
        m = f == s; z = t[m] - HDP[s][0]; out[m] = np.log(np.sqrt(np.einsum('ij,jk,ik->i', z, HDP[s][1], z)))
    return out
def measures(d):
    o = pd.DataFrame(index=d.index); age = d.RIDAGEYR.values
    o['EN'] = ba(lp_en(d).values, d.female.values) - age
    o['PA'] = pheno(d) - age
    o['KDM'] = kdm(d) - age
    o['HD'] = hd(d)
    ec = contrib_years(d); o['EN_BIO'] = ec[BIO].sum(1).values; o['EN_CBC'] = ec[CBC].sum(1).values
    pc = pheno_contrib(d); pb = [c for c in PAB if c in BIO]; o['PA_BIO'] = pc[pb].sum(1).values; o['PA_CBC'] = pc[[c for c in PAB if c in CBC]].sum(1).values
    kc = kdm_terms(d); o['KDM_BIO'] = kc[[c for c in P8 if c in BIO]].sum(1).values; o['KDM_CBC'] = kc[[c for c in P8 if c in CBC]].sum(1).values
    o['PAfull'] = np.where(d.CRP.notna(), pheno(d, d.logCRP.values) - age, np.nan)
    return o
VARS = ['EN', 'PA', 'KDM', 'HD', 'EN_BIO', 'EN_CBC', 'PA_BIO', 'PA_CBC', 'KDM_BIO', 'KDM_CBC', 'PAfull']
M0 = measures(A)
for c in VARS: A['m_' + c] = M0[c].values
HDSD = A.loc[A.cycle.isin(list('ABCDEF')), 'm_HD'].std()
SCALE = {c: (HDSD if c == 'HD' else 1.0) for c in VARS}
# ---- bridging (2017-18) and NCHS forward equations (2021) ----
BRIDGE_J = {'LBXSAL': ('lin', 1.044, 0.01128), 'LBXSAPSI': ('log10', 1.001, -0.04294), 'LBXSASSI': ('lin', 1.018, 3.762), 'LBXSATSI': ('lin', 1.013, 2.688),
            'LBXSBU': ('lin', 1.001, 0.4488), 'LBXSCH': ('lin', 1.046, -2.203), 'LBXSCR': ('lin', 1.051, -0.06945), 'LBXSGTSI': ('lin', 0.8042, 2.363),
            'LBXSIR': ('lin', 0.9776, -4.494), 'LBXSLDSI': ('lin', 0.8568, 2.062), 'LBXSTR': ('lin', 0.9655, -7.020), 'LBXSUA': ('lin', 0.9323, 0.2326)}
NCHS_PCT = {'LBXSGL': 2.4, 'LBXSTP': 0.4, 'LBXSTB': -3.2, 'LBXSCA': -2.1, 'LBXSPH': -1.8, 'LBXSNASI': 0.8, 'LBXSKSI': -1.4, 'LBXSCLSI': -1.4, 'LBXSC3SI': 1.7}
FWD = {'LBXSAPSI': (-0.6745, 1.106), 'LBXSATSI': (1.477, 0.9663), 'LBXSBU': (-0.09197, 0.9798), 'LBXSC3SI': (-1.341, 0.9788), 'LBXSCLSI': (-9.942, 1.088),
       'LBXSGL': (0.8089, 1.034), 'LBXSGTSI': (-1.031, 1.059), 'LBXSIR': (1.693, 1.008), 'LBXSKSI': (-0.2283, 1.083), 'LBXSLDSI': (-2.513, 1.021),
       'LBXSNASI': (-60.07, 1.432), 'LBXSTB': (-0.01772, 0.9881), 'LBXSTR': (0.8567, 1.012)}
def bridge(d):
    d = d.copy()
    for c, (ty, b, a) in BRIDGE_J.items():
        x = d[c]; d[c] = 10 ** (b * np.log10(x.clip(lower=0.1)) + a) if ty == 'log10' else (b * x + a)
    return d
def pct(d):
    d = d.copy()
    for c, p in NCHS_PCT.items(): d[c] = d[c] / (1 + p / 100)
    return d
def fwd(d):
    d = d.copy()
    for c, (a, b) in FWD.items(): d[c] = a + b * d[c]
    return d
# ---- standardised cycle means and segmented step ----
CY = CYC + ['P', 'L']
def prep(D, age79):
    D = D[D.RIDAGEYR < 80] if age79 else D
    T = D[D.cycle.isin(CYC)]; W = T.groupby(['female', 'agegrp'], observed=True).size() / len(T)
    return D, W
def cmeans(D, W, cols, wcol=None):
    out = {}
    for k, g in D.groupby('cycle'):
        if wcol is None: m = g.groupby(['female', 'agegrp'], observed=True)[cols].mean()
        else: m = g[cols].mul(g[wcol], axis=0).groupby([g.female, g.agegrp], observed=True).sum().div(g.groupby(['female', 'agegrp'], observed=True)[wcol].sum(), axis=0)
        w = W.reindex(m.index).fillna(0); out[k] = (m.mul(w, axis=0).sum() / w.sum())
    return pd.DataFrame(out).T
def seg(y, cycles, post):
    x = np.array([MID[k] for k in cycles], float); p = np.array([k in post for k in cycles], float); X = np.column_stack([np.ones_like(x), x - x.mean(), p])
    yy = np.array([y[k] for k in cycles]); b, *_ = np.linalg.lstsq(X, yy, rcond=None); dfree = len(yy) - 3
    s2 = float(np.sum((yy - X @ b) ** 2) / dfree); se = np.sqrt((s2 * np.linalg.inv(X.T @ X))[2, 2]); q = stats.t.ppf(0.975, dfree)
    return b[2], b[2] - q * se, b[2] + q * se
DOC = {'chemistry 2017': (list('EFGHIJ'), ['J']), 'CBC 2012': (list('DEFGHIJ'), list('HIJ'))}
PLAC = {}
for cut in 'FGHI': w = list('EFGHI'); PLAC[f'chem {cut}'] = (w, w[w.index(cut):])
for cut in 'EFG': w = list('DEFG'); PLAC[f'CBC {cut}'] = (w, w[w.index(cut):])
JW = list('DEFGHIJ')
SV = ['EN', 'PA', 'KDM', 'HD', 'EN_BIO', 'EN_CBC', 'PA_BIO', 'PA_CBC', 'KDM_BIO', 'KDM_CBC']
def corrected_J(D):
    """2017-18 measures after bridging and after bridging + published mean differences"""
    J = D[D.cycle == 'J']; o = {}
    for lab, f in [('bridged', bridge), ('bridged+pct', lambda x: pct(bridge(x)))]:
        m = measures(f(J)); o[lab] = J.assign(**{'m_' + c: m[c].values for c in SV})
    return o
def stats_for(D, W, wcol=None):
    cols = ['m_' + c for c in SV]; M = cmeans(D, W, cols, wcol); M.columns = SV
    r = {}
    for bn, (cy, post) in {**DOC, **PLAC}.items():
        for c in SV: r[(bn, c)] = seg(M[c], cy, post)[0] / SCALE[c]
    for c in SV:
        x = np.array([MID[k] for k in JW], float); X = np.column_stack([np.ones_like(x), x - x.mean(), [k in 'HIJ' for k in JW], [k == 'J' for k in JW]]).astype(float)
        b = np.linalg.lstsq(X, np.array([M.loc[k, c] for k in JW]), rcond=None)[0]
        r[('joint CBC 2012', c)] = b[2] / SCALE[c]; r[('joint chemistry 2017', c)] = b[3] / SCALE[c]
    if 'm_PAfull' in D:
        pf_ = cmeans(D[D.m_PAfull.notna()], W, ['m_PAfull'], wcol)['m_PAfull']
        r[('adjacent I-J', 'PAfull')] = pf_['J'] - pf_['I']; r[('adjacent P-L', 'PAfull')] = pf_['L'] - pf_['P']
    for c in SV: r[('adjacent I-J', c)] = (M.loc['J', c] - M.loc['I', c]) / SCALE[c]; r[('adjacent P-L', c)] = (M.loc['L', c] - M.loc['P', c]) / SCALE[c]
    CJ = corrected_J(D)
    for lab, J in CJ.items():
        Mc = M.copy(); mj = cmeans(J, W, cols, wcol); mj.columns = SV; Mc.loc['J'] = mj.loc['J']
        for c in SV:
            r[('chemistry 2017 ' + lab, c)] = seg(Mc[c], *DOC['chemistry 2017'])[0] / SCALE[c]
            r[('J minus I ' + lab, c)] = (Mc.loc['J', c] - Mc.loc['I', c]) / SCALE[c]
    P = D[D.cycle == 'P']; pf = measures(fwd(P)); Pf = P.assign(**{'m_' + c: pf[c].values for c in SV}); mp = cmeans(Pf, W, cols, wcol); mp.columns = SV
    for c in SV: r[('2021 predicted', c)] = (mp.loc['P', c] - M.loc['P', c]) / SCALE[c]
    return r, M
def psu_boot(D):
    idx = []
    for (k, s), g in D.groupby(['cycle', 'SDMVSTRA']):
        psus = g.SDMVPSU.unique(); pick = rw_pick(rng, list(psus))
        for p in pick: idx.append(g.index[g.SDMVPSU.values == p])
    return D.loc[np.concatenate(idx)]
out = {}
for lab, age79, wcol in [('main_20-79', True, None), ('all_ages', False, None), ('weighted_20-79', True, 'w')]:
    D, W = prep(A, age79); r, M = stats_for(D, W, wcol); out[lab] = (r, M)
    M.to_csv(f'out/v13_cycle_means_{lab}.csv')
D, W = prep(A, True); BS = []
for i in range(NB):
    rb, _ = stats_for(psu_boot(D), W); BS.append(rb)
    if i % 50 == 0: print('boot', i, flush=True)
r0 = out['main_20-79'][0]; rows = []
for key in r0:
    b = np.array([x[key] for x in BS]); rows.append(dict(estimate=key[0], measure=key[1], value=r0[key], lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5),
                                                       all_ages=out['all_ages'][0][key], weighted=out['weighted_20-79'][0][key]))
R = pd.DataFrame(rows)
if NB > 1: R.to_csv('out/v13_t_measures.csv', index=False)
# ---- one-year bias for KDM (per analyte, % of the 2005-2010 median, adverse direction) ----
MEDD = A[A.cycle.isin(list('DEF'))][MARK].median(); kb = []
for c, (k, q, s) in KPAR.items():
    slope = k / s ** 2 / (KDEN + 1 / SBA2)          # years per unit of the (log-)transformed analyte
    u = 1 / abs(slope)
    pc = ((np.exp(u) - 1) * 100 if c in SKEW else u / MEDD[c] * 100)
    kb.append(dict(marker=c, name=NAMES[c], kdm_pct=pc, direction='older if higher' if slope > 0 else 'older if lower'))
pd.DataFrame(kb).to_csv('out/v13_t_kdm_bias.csv', index=False)
json.dump({'SBA2': SBA2, 'rchar': float(rchar), 'HDSD': float(HDSD), 'n_ref_HD': {int(s): int((REF.female == s).sum()) for s in (0, 1)}, 'NB': NB,
           'crp_median_log': CRPMED.to_dict(), 'PAfull_IJ_adjacent': None}, open('out/v13_info.json', 'w'), indent=1)
pd.set_option('display.width', 250)
print(R[R.estimate.isin(['chemistry 2017', 'CBC 2012', 'adjacent I-J', 'adjacent P-L', '2021 predicted', 'chemistry 2017 bridged', 'chemistry 2017 bridged+pct'])].round(2).to_string())
print(R[R.estimate.str.startswith(('chem ', 'CBC '))].groupby(['measure']).value.agg(['min', 'max']).round(2))
print(pd.DataFrame(kb).round(1))
