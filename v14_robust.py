# G5 v14, part B: can a machine-learned biological age be made less sensitive to laboratory changes before they happen?
# Analyte tolerance T_j = CLIA proficiency-testing limit (42 CFR 493.931/.941, 2013 edition, i.e. the limits in force before the 2017 change;
# bicarbonate, phosphorus and GGT had no limit then and take the limit of the current regulation). a_j = T_j in SD units on the model scale.
#  PSI (platform sensitivity index, years) = sqrt(sum_j (beta_j a_j)^2) / b : spread of biological age if every analyte is biased independently at its limit.
#  Designs: full; tolerance-weighted elastic net (penalty factor proportional to a_j^k, k = 1, 2); no electrolytes; only analytes bridged in 2017 (post hoc).
# All fitting and the choice of k use 1999-2010 only. No platform data enter any model except the post hoc design.
import sys, io, contextlib, warnings; warnings.filterwarnings('ignore')
sys.argv = ['v13_measures.py', '1']
with contextlib.redirect_stdout(io.StringIO()): exec(open('v13_measures.py').read())
from sklearn.model_selection import KFold
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.util import Surv
from sksurv.metrics import concordance_index_ipcw
rng = np.random.default_rng(14)
DERr = DER.reset_index(drop=True); MEDI = A[A.cycle.isin(list('DEF'))][MARK].median()
PCT = dict(LBXSAL=10, LBXSATSI=20, LBXSAPSI=30, LBXSASSI=20, LBXSCLSI=5, LBXSCH=10, LBXSIR=20, LBXSLDSI=20, LBXSTP=10, LBXSTR=25, LBXSUA=17, LBXSC3SI=20,
           LBXRBCSI=6, LBXHCT=6, LBXHGB=7, LBXWBCSI=15, LBXPLTSI=25, LBXMCVSI=np.hypot(6, 6), LBXMCHSI=np.hypot(7, 6), LBXMC=np.hypot(7, 6))
ABS = dict(LBXSTB=(.4, 20), LBXSCA=(1.0, 0), LBXSCR=(.3, 15), LBXSGL=(6, 10), LBXSKSI=(.5, 0), LBXSNASI=(4, 0), LBXSBU=(2, 9), LBXSPH=(.3, 10), LBXSGTSI=(5, 15))
TOL = {}
for c in MARK:
    m = MEDI[c]
    if c in PCT: p = PCT[c] / 100
    elif c in ABS: p = max(ABS[c][0], ABS[c][1] / 100 * m) / m
    else: continue
    TOL[c] = p
def a_units(st_sd):
    a = pd.Series({c: (np.log(1 + TOL[c]) if c in SKEW else TOL[c] * MEDI[c]) / st_sd[c] for c in TOL}); return a
def fit(tr_raw, cols, k=0.0, seed=1, cv=True, alpha=None):
    X0 = tr(tr_raw)[cols]; mu_, sd_ = X0.mean(), X0.std(); X = ((X0 - mu_) / sd_).values; y = Surv.from_arrays(tr_raw.dead.astype(bool), tr_raw.fu_y)
    a = a_units(sd_.reindex(MARK)).reindex(cols); am = a.dropna().mean(); pf = ((a / am) ** k).fillna(1.0).values     # age, sex, RDW, differential, MPV: 1
    kw = dict(l1_ratio=0.5, fit_baseline_model=False, penalty_factor=pf)
    m = CoxnetSurvivalAnalysis(alpha_min_ratio=1e-4, n_alphas=60, **kw).fit(X, y); al = m.alphas_; dev = np.zeros(len(al))
    for p, q in KFold(5, shuffle=True, random_state=seed).split(X):
        mm = CoxnetSurvivalAnalysis(alphas=al, **kw).fit(X[p], y[p])
        for j, x in enumerate(al): dev[j] -= cox_pl(mm.predict(X[q], alpha=x), tr_raw.fu_y.values[q], tr_raw.dead.values[q])
    j = int(np.argmin(dev)); b = pd.Series(m.coef_[:, j], index=cols)
    f = dict(cols=cols, mu=mu_, sd=sd_, beta=b); lp = LP(f, tr_raw); f['bh'] = breslow(lp, tr_raw.fu_y.values, tr_raw.dead.values); return f
def LP(f, d): return (((tr(d)[f['cols']] - f['mu']) / f['sd']) @ f['beta']).values
def uno(tr_, te, lp, tau):
    return concordance_index_ipcw(Surv.from_arrays(te.dead.astype(bool), te.fu_y), Surv.from_arrays(te.dead.astype(bool), te.fu_y), lp, tau=tau)[0]
ELEC = ['LBXSNASI', 'LBXSKSI', 'LBXSCLSI', 'LBXSC3SI']; NONB = list(NCHS_PCT)
DES = {'full (primary)': (ALL, 0.0), 'tolerance-weighted, k=1': (ALL, 1.0), 'tolerance-weighted, k=2': (ALL, 2.0), 'no electrolytes': ([c for c in ALL if c not in ELEC], 0.0),
       'bridged analytes only (post hoc)': ([c for c in ALL if c not in NONB], 0.0)}
D79, W79 = prep(A, True); Jc = D79[D79.cycle == 'J']; VV = A[A.cycle.isin(list('GHIJ'))]; V1 = VV[VV.cycle.isin(['G', 'H'])]; V2 = VV[VV.cycle.isin(['I', 'J'])]
def yrs(f, d, sub):
    cols = [c for c in f['cols'] if c in sub]; z = (tr(d)[cols] - f['mu'][cols]) / f['sd'][cols]; return (z @ f['beta'][cols]).values / np.where(d.female.values == 1, bref[1], bref[0])
def steps(f, D, W):
    o = {}; E = D[['cycle', 'female', 'agegrp']].copy(); E['B'] = yrs(f, D, BIO); E['C'] = yrs(f, D, CBC); M = cmeans(E, W, ['B', 'C'])
    o['chem 2017'] = seg(M['B'], *DOC['chemistry 2017'])[0]; o['CBC 2012'] = seg(M['C'], *DOC['CBC 2012'])[0]
    J = D[D.cycle == 'J']
    for lab, g in [('bridged', bridge), ('bridged+diff', lambda x: pct(bridge(x)))]:
        EJ = J[['cycle', 'female', 'agegrp']].copy(); EJ['B'] = yrs(f, g(J), BIO); mj = cmeans(EJ, W, ['B']).loc['J', 'B']; y = M['B'].copy(); y['J'] = mj; o['chem 2017 ' + lab] = seg(y, *DOC['chemistry 2017'])[0]
    P = D[D.cycle == 'P']; E1 = P[['cycle', 'female', 'agegrp']].copy(); E1['B'] = yrs(f, fwd(P), BIO); o['2021 predicted'] = cmeans(E1, W, ['B']).loc['P', 'B'] - M.loc['P', 'B']; o['2021 observed'] = M.loc['L', 'B'] - M.loc['P', 'B']
    return o
def oe2(f, d): r = 1 - np.exp(-H_at(f['bh'], 2.0) * np.exp(LP(f, d))); return km(d.fu_y.values, d.dead.values, 2.0, d.w.values) / np.average(r, weights=d.w.values)
def psi(f, sub):
    a = a_units(f['sd'].reindex(MARK)); cols = [c for c in f['cols'] if c in sub and c in a.index]; b = np.mean([bref[0], bref[1]]); return float(np.sqrt(((f['beta'][cols] * a[cols]) ** 2).sum()) / b)
F = {}; rows = []
for name, (cols, k) in DES.items():
    f = fit(DERr, cols, k); F[name] = f
    oof = np.empty(len(DERr))
    for p, q in KFold(5, shuffle=True, random_state=0).split(DERr): ff = fit(DERr.iloc[p].reset_index(drop=True), cols, k); oof[q] = LP(ff, DERr.iloc[q])
    r = dict(design=name, n_nonzero=int((f['beta'] != 0).sum()), C10_derivation_oof=uno(DERr, DERr, oof, 10.0), C5_2011_14=uno(DERr, V1, LP(f, V1), 5.0), C3_2015_18=uno(DERr, V2, LP(f, V2), 3.0),
             PSI_chem=psi(f, BIO), PSI_cbc=psi(f, CBC), OE2_2015=oe2(f, A[A.cycle == 'I']), OE2_2017=oe2(f, A[A.cycle == 'J']), OE2_2017_bridged=oe2(f, bridge(A[A.cycle == 'J'])))
    r.update(steps(f, D79, W79)); rows.append(r); print(name, {k_: (round(v, 3) if not isinstance(v, str) else v) for k_, v in r.items()}, flush=True)
R = pd.DataFrame(rows)
assert np.allclose(F['full (primary)']['beta'].reindex(ALL).values, beta[ALL].values, atol=1e-4), 'primary model not reproduced'
# bootstrap: steps (PSU) and paired differences in C (participants)
NB = 500; BS = {n: [] for n in F}
for i in range(NB):
    Db = psu_boot(D79)
    for n, f in F.items(): BS[n].append(steps(f, Db, W79))
CB = {n: [] for n in F}
LPV = {n: (LP(f, V1), LP(f, V2)) for n, f in F.items()}
for i in range(300):
    i1, i2 = rng.integers(0, len(V1), len(V1)), rng.integers(0, len(V2), len(V2))
    for n in F: CB[n].append((uno(None, V1.iloc[i1], LPV[n][0][i1], 5.0), uno(None, V2.iloc[i2], LPV[n][1][i2], 3.0)))
ci = []
for n in F:
    B = pd.DataFrame(BS[n])
    for c in B: ci.append(dict(design=n, quantity=c, value=R.set_index('design').loc[n, c], lo=B[c].quantile(.025), hi=B[c].quantile(.975)))
    z = np.array(CB[n]); z0 = np.array(CB['full (primary)'])
    for j, (q, col) in enumerate([('C5_2011_14', 'C5_2011_14'), ('C3_2015_18', 'C3_2015_18')]):
        ci.append(dict(design=n, quantity=q, value=R.set_index('design').loc[n, col], lo=np.percentile(z[:, j], 2.5), hi=np.percentile(z[:, j], 97.5)))
        d = z[:, j] - z0[:, j]; ci.append(dict(design=n, quantity=q + ' minus full', value=R.set_index('design').loc[n, col] - R.set_index('design').loc['full (primary)', col], lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
pd.DataFrame(ci).to_csv('out/v14_t_robust_ci.csv', index=False); R.to_csv('out/v14_t_robust.csv', index=False)
# PSI of the established measures (chemistry part), same tolerances
def psi_est(slope):   # years per unit on the measure's input scale
    return float(np.sqrt(sum((s * t) ** 2 for s, t in slope)))
PA_s = [(PAB[c] / 0.090165, TOL[c] * MEDI[c]) for c in PAB if c in BIO]; K_s = [(KPAR[c][0] / KPAR[c][2] ** 2 / (KDEN + 1 / SBA2), np.log(1 + TOL[c]) if c in SKEW else TOL[c] * MEDI[c]) for c in P8 if c in BIO]
json.dump({'PSI_chem': {'PhenoAge': psi_est(PA_s), 'KDM': psi_est(K_s)}, 'tolerance_pct': {NAMES[c]: 100 * v for c, v in TOL.items()}, 'a_SD': {NAMES[c]: v for c, v in a_units(F['full (primary)']['sd'].reindex(MARK)).items()}, 'NB': NB}, open('out/v14_robust_info.json', 'w'), indent=1, default=float)
pd.DataFrame({n: f['beta'].reindex(ALL) for n, f in F.items()}).rename(index=NAMES).to_csv('out/v14_coefficients.csv')
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300); print(pd.DataFrame(ci).round(3).to_string()); print(open('out/v14_robust_info.json').read()[:1500])
