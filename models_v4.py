# G5 v4 step 1: cohorts, FI-Lab, models (cross-validated in 1999-2010; final models applied to 2011-2014 and 2015-2018), per-person scores
import pandas as pd, numpy as np, json, warnings, time, xgboost as xgb
from sklearn.model_selection import KFold
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.util import Surv
from common import *
warnings.filterwarnings('ignore'); T0 = time.time(); log = lambda *a: print(f'[{time.time()-T0:6.0f}s]', *a, flush=True)
D = pd.read_pickle('out/p7.pkl')
D['n_mark'] = D[MARK].notna().sum(1)
flow = {}
for k, g in D.groupby('cycle'): flow[k] = {'eligible': len(g), 'blood_ge30': int((g.n_mark >= 30).sum())}
D['included'] = (D.n_mark >= 30).astype(int)
D.to_pickle('out/p7_all.pkl')   # for inclusion-probability weights
D = D[D.included == 1].copy()
# PhenoAge (published coefficients) where CRP measured
alb = D.LBXSAL * 10; cr = D.LBXSCR * 88.4; glu = D.LBXSGL * 0.0555
xb = (-19.907 - 0.0336 * alb + 0.0095 * cr + 0.1953 * glu + 0.0954 * D.logCRP - 0.0120 * D.LBXLYPCT + 0.0268 * D.LBXMCVSI
      + 0.3306 * D.LBXRDW + 0.00188 * D.LBXSAPSI + 0.0554 * D.LBXWBCSI + 0.0804 * D.RIDAGEYR)
g_ = 0.0076927; D['PhenoAge'] = 141.50225 + (np.log(0.00553 * (np.exp(120 * g_) - 1) / g_) + xb) / 0.090165
# FI-Lab (adapted from Howlett 2014 / Blodgett 2017): deficit = value outside a common adult reference interval
F = D.female == 1
RI = {'LBXSAL': (3.5, 5.0), 'LBXSAPSI': (40, 129), 'LBXSATSI': (7, 55), 'LBXSASSI': (10, 40), 'LBXSBU': (7, 25), 'LBXSCA': (8.5, 10.5),
      'LBXSCLSI': (96, 106), 'LBXSCH': (None, 240), 'LBXSGL': (70, 140), 'LBXSLDSI': (100, 250), 'LBXSPH': (2.5, 4.5), 'LBXSKSI': (3.5, 5.1),
      'LBXSNASI': (135, 145), 'LBXSTP': (6.0, 8.3), 'LBXSTB': (None, 1.2), 'LBXSC3SI': (22, 29), 'LBXSTR': (None, 200), 'LBXWBCSI': (4.0, 11.0),
      'LBXPLTSI': (150, 450), 'LBXMCVSI': (80, 100), 'LBXLYPCT': (20, 40), 'LBXRDW': (None, 14.5), 'SBP': (90, 140), 'DBP': (60, 90), 'pulse': (60, 100)}
RIsex = {'LBXSCR': ((0.74, 1.35), (0.59, 1.04)), 'LBXSUA': ((3.4, 7.0), (2.4, 6.0)), 'LBXSGTSI': ((8, 61), (5, 36)), 'LBXHGB': ((13.5, 17.5), (12.0, 15.5))}
defs = {}
for c, (lo, hi) in RI.items():
    x = D[c]; dd = ((x < lo) if lo is not None else False) | ((x >= hi) if c in ('LBXSCH', 'LBXSTR', 'SBP', 'DBP') else (x > hi))
    defs[c] = np.where(x.isna(), np.nan, dd.astype(float))
for c, ((lm, hm), (lf, hf)) in RIsex.items():
    x = D[c]; lo = np.where(F, lf, lm); hi = np.where(F, hf, hm); defs[c] = np.where(x.isna(), np.nan, ((x < lo) | (x > hi)).astype(float))
DF = pd.DataFrame(defs, index=D.index); D['FI_lab'] = np.where(DF.notna().sum(1) >= 24, DF.mean(1, skipna=True), np.nan); D['FI_items'] = DF.notna().sum(1)
json.dump({'items': list(DF.columns), 'n_items': DF.shape[1], 'RI': {k: v for k, v in RI.items()}, 'RIsex': RIsex}, open('out/filab_def.json', 'w'), indent=1)
# single imputation of the few missing markers with derivation sex-specific medians (missing <1% after inclusion rule)
DER0 = D[D.cycle.isin(list('ABCDEF'))]
med = DER0.groupby('female')[MARK].median()
for s in (0, 1):
    m = D.female == s; D.loc[m, MARK] = D.loc[m, MARK].fillna(med.loc[s])
D['dead'] = D.dead.astype(int)
DER = D[D.cycle.isin(list('ABCDEF'))].reset_index(drop=True); V1 = D[D.cycle.isin(['G', 'H'])].reset_index(drop=True); V2 = D[D.cycle.isin(['I', 'J'])].reset_index(drop=True)
for k in flow: flow[k]['analysed'] = int((D.cycle == k).sum()); flow[k]['deaths'] = int(D[D.cycle == k].dead.sum())
log('DER', len(DER), DER.dead.sum(), 'V1', len(V1), V1.dead.sum(), 'V2', len(V2), V2.dead.sum())
# ---------- model helpers ----------
def logt(d):
    d = d.copy()
    for c in SKEW: d[c] = np.log(d[c].clip(lower=0.1))
    return d
class Std:
    def __init__(s, tr, cols): s.cols = cols; s.mu = tr[cols].mean(); s.sd = tr[cols].std().replace(0, 1)
    def __call__(s, d): return ((d[s.cols] - s.mu) / s.sd).values
def fit_en(tr, cols, seed=1):
    trl = logt(tr); st = Std(trl, cols); X = st(trl); y = Surv.from_arrays(tr.dead.astype(bool), tr.fu_y)
    m = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=1e-4, n_alphas=60, fit_baseline_model=False).fit(X, y)
    al = m.alphas_; dev = np.zeros(len(al))
    for a, b in KFold(5, shuffle=True, random_state=seed).split(X):
        mm = CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=al, fit_baseline_model=False).fit(X[a], y[a])
        for j, x in enumerate(al): dev[j] -= cox_pl(mm.predict(X[b], alpha=x), tr.fu_y.values[b], tr.dead.values[b])
    j = int(np.argmin(dev)); beta = m.coef_[:, j]
    pred = lambda d: st(logt(d)) @ beta
    return dict(pred=pred, beta=pd.Series(beta, index=cols), sd=st.sd, mu=st.mu, alpha=float(al[j]))
def fit_lin(tr, cols):
    st = Std(tr, cols); b = cox(tr.fu_y.values, tr.dead.values.astype(float), st(tr)); return dict(pred=lambda d: st(d) @ b, beta=pd.Series(b, index=cols))
XGBP = dict(objective='survival:cox', eval_metric='cox-nloglik', eta=0.03, max_depth=3, min_child_weight=20, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=1.0, tree_method='hist', nthread=2, seed=0)
def dmat(df, cols): return xgb.DMatrix(df[cols], label=np.where(df.dead == 1, df.fu_y, -df.fu_y))
def fit_gb(tr, cols):
    cv = xgb.cv(XGBP, dmat(tr, cols), num_boost_round=3000, nfold=5, early_stopping_rounds=100, seed=0, verbose_eval=False); nr = int(cv.shape[0])
    m = xgb.train(XGBP, dmat(tr, cols), num_boost_round=nr); return dict(pred=lambda d: m.predict(xgb.DMatrix(d[cols]), output_margin=True), nr=nr, model=m)
def kdm_fit(df, cols):
    X = df[cols]; a = df.RIDAGEYR; par = {}; rs = []
    for c in cols:
        k, q = np.polyfit(a, X[c], 1); s = np.std(X[c] - (k * a + q)); par[c] = (k, q, s); rs.append(np.corrcoef(a, X[c])[0, 1])
    rs = np.abs(np.array(rs)); rchar = np.sum(rs ** 2 / np.sqrt(1 - rs ** 2)) / np.sum(rs / np.sqrt(1 - rs ** 2))
    num = sum(((X[c] - q) * k / s ** 2) for c, (k, q, s) in par.items()); den = sum((k / s) ** 2 for c, (k, q, s) in par.items())
    dlt = num / den - a; m = len(cols)
    sBA2 = np.mean((dlt - dlt.mean()) ** 2) - ((1 - rchar ** 2) / rchar ** 2) * ((a.max() - a.min()) ** 2 / (12 * m))
    f = dict(par=par, den=den, sBA2=float(max(sBA2, 1.0)))
    def pred(d):
        num = sum(((d[c] - q) * k / s ** 2) for c, (k, q, s) in f['par'].items()); return ((num + d.RIDAGEYR / f['sBA2']) / (f['den'] + 1 / f['sBA2'])).values
    return dict(pred=pred)
def ref_model(tr):
    """Sex-specific age-only Cox reference models fitted to participants with exact age (20-79); returns function risk10 -> age."""
    out = {}
    for s in (0, 1):
        t = tr[(tr.female == s) & (tr.RIDAGEYR < 80)]
        res = optimize.minimize(lambda bb: -cox_pl(bb[0] * (t.RIDAGEYR.values - 50) / 10, t.fu_y.values, t.dead.values), [1.0]); b = res.x[0] / 10
        out[s] = (b, breslow(b * (t.RIDAGEYR.values - 50), t.fu_y.values, t.dead.values))
    t = tr[tr.RIDAGEYR < 80]; res = optimize.minimize(lambda bb: -cox_pl(bb[0] * (t.RIDAGEYR.values - 50) / 10, t.fu_y.values, t.dead.values), [1.0]); b = res.x[0] / 10
    out['pooled'] = (b, breslow(b * (t.RIDAGEYR.values - 50), t.fu_y.values, t.dead.values))
    return out
def to_age(r10, female, ref, pooled=False):
    r10 = np.clip(r10, 1e-6, 1 - 1e-6); out = np.empty(len(r10))
    for s in (0, 1):
        b, bh = ref['pooled'] if pooled else ref[s]; m = np.asarray(female) == s
        out[m] = 50 + (np.log(-np.log(1 - r10[m])) - np.log(H_at(bh, 10.0))) / b
    return out
SPEC = {'agesex': ('lin', ['RIDAGEYR', 'female']), 'p8lin': ('lin', ['RIDAGEYR', 'female'] + P8), 'en': ('en', ALL), 'gb': ('gb', ALL),
        'en_nosex': ('en', [c for c in ALL if c != 'female'])}
def fit_all(tr):
    M = {}
    for k, (ty, cols) in SPEC.items():
        M[k] = fit_lin(tr, cols) if ty == 'lin' else fit_en(tr, cols) if ty == 'en' else fit_gb(tr, cols)
    M['kdm'] = kdm_fit(tr, P8)
    for k in ['agesex', 'p8lin', 'en', 'gb']:
        lp = M[k]['pred'](tr); M[k]['bh'] = breslow(lp, tr.fu_y.values, tr.dead.values)
    M['ref'] = ref_model(tr); return M
def score(M, d, prefix=''):
    o = {}
    for k in ['agesex', 'p8lin', 'en', 'gb', 'en_nosex', 'kdm']: o[prefix + k] = M[k]['pred'](d)
    for k in ['agesex', 'p8lin', 'en', 'gb']:
        for tau in (2.0, 3.0, 5.0, 10.0): o[f'{prefix}r{int(tau)}_{k}'] = risk_at(o[prefix + k], M[k]['bh'], tau)
    for k in ['en', 'gb']:
        o[f'{prefix}BA_{k}'] = to_age(o[f'{prefix}r10_{k}'], d.female.values, M['ref'])
        o[f'{prefix}BApool_{k}'] = to_age(o[f'{prefix}r10_{k}'], d.female.values, M['ref'], pooled=True)
    return pd.DataFrame(o, index=d.index)
# ---------- cross-validation in derivation ----------
OOF = []
for f, (a, b) in enumerate(KFold(5, shuffle=True, random_state=0).split(DER)):
    M = fit_all(DER.iloc[a]); OOF.append(score(M, DER.iloc[b])); log('fold', f, M['gb']['nr'])
OOF = pd.concat(OOF).sort_index(); DERs = pd.concat([DER, OOF.add_prefix('oof_')], axis=1)
# ---------- final models ----------
MF = fit_all(DER); log('final', MF['gb']['nr'], 'alpha', MF['en']['alpha'])
MF['gb']['model'].save_model('out/gb_final.json')
DERs = pd.concat([DERs, score(MF, DER)], axis=1); V1s = pd.concat([V1, score(MF, V1)], axis=1); V2s = pd.concat([V2, score(MF, V2)], axis=1)
# ---------- models for adults aged >=60 ----------
D60 = DER[DER.RIDAGEYR >= 60].reset_index(drop=True)
OOF60 = []
for f, (a, b) in enumerate(KFold(5, shuffle=True, random_state=0).split(D60)):
    m = fit_en(D60.iloc[a], ALL); OOF60.append(pd.Series(m['pred'](D60.iloc[b]), index=D60.index[b]))
M60 = fit_en(D60, ALL); M60['bh'] = breslow(M60['pred'](D60), D60.fu_y.values, D60.dead.values)
DERs['en60'] = np.nan; DERs.loc[DERs.RIDAGEYR >= 60, 'oof_en60'] = pd.concat(OOF60).sort_index().values
for d in (V1s, V2s, DERs): d['en60'] = np.where(d.RIDAGEYR >= 60, M60['pred'](d), np.nan)
for d in (V1s, V2s): 
    for tau in (2.0, 3.0, 5.0): d[f'r{int(tau)}_en60'] = np.where(d.RIDAGEYR >= 60, risk_at(d.en60.fillna(0).values, M60['bh'], tau), np.nan)
coef = pd.DataFrame({'beta_per_SD': MF['en']['beta'], 'SD_logscale': MF['en']['sd']}); coef['name'] = [NAMES.get(c, c) for c in coef.index]
coef['HR_per_SD'] = np.exp(coef.beta_per_SD); coef.to_csv('out/en_coefficients.csv')
pd.DataFrame({'beta_per_SD': M60['beta'], 'name': [NAMES.get(c, c) for c in M60['beta'].index]}).to_csv('out/en60_coefficients.csv')
# EN final model export (for reuse): means, SDs (after log transform), coefficients, baseline hazards
json.dump({'cols': ALL, 'log_transformed': SKEW, 'mean': MF['en']['mu'].to_dict(), 'sd': MF['en']['sd'].to_dict(), 'beta': MF['en']['beta'].to_dict(),
           'alpha': MF['en']['alpha'], 'H0': {str(t): float(H_at(MF['en']['bh'], t)) for t in (1, 2, 3, 5, 10)},
           'ref_models': {str(s): {'b': float(MF['ref'][s][0]), 'H0_10y_at_age50': float(H_at(MF['ref'][s][1], 10.0))} for s in (0, 1, 'pooled')}},
          open('out/bloodage_en_model.json', 'w'), indent=1)
json.dump({'flow': flow, 'gb_rounds_final': MF['gb']['nr'], 'en_alpha': MF['en']['alpha'], 'n_nonzero_en': int((MF['en']['beta'] != 0).sum())}, open('out/models_info.json', 'w'), indent=1)
pd.concat([DERs.assign(set='DER'), V1s.assign(set='V1'), V2s.assign(set='V2')], ignore_index=True).to_pickle('out/scores.pkl')
log('done')
