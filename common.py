import pandas as pd, numpy as np
from scipy import optimize
BIO = ['LBXSAL','LBXSCR','LBXSGL','LBXSAPSI','LBXSUA','LBXSBU','LBXSTP','LBXSCH','LBXSTR','LBXSGTSI','LBXSATSI','LBXSASSI','LBXSLDSI','LBXSTB','LBXSCA','LBXSPH','LBXSNASI','LBXSKSI','LBXSCLSI','LBXSC3SI','LBXSIR']
CBC = ['LBXWBCSI','LBXLYPCT','LBXMOPCT','LBXNEPCT','LBXEOPCT','LBXBAPCT','LBXRBCSI','LBXHGB','LBXHCT','LBXMCVSI','LBXMCHSI','LBXMC','LBXRDW','LBXPLTSI','LBXMPSI']
MARK = BIO + CBC; ALL = ['RIDAGEYR','female'] + MARK
P8 = ['LBXSAL','LBXSCR','LBXSGL','LBXLYPCT','LBXMCVSI','LBXRDW','LBXSAPSI','LBXWBCSI']
SKEW = ['LBXSGTSI','LBXSATSI','LBXSASSI','LBXSTR','LBXSCR','LBXSGL','LBXSAPSI','LBXSLDSI','LBXSTB']
NAMES = {'LBXSAL':'Albumin','LBXSCR':'Creatinine','LBXSGL':'Glucose','LBXSAPSI':'Alkaline phosphatase','LBXSUA':'Uric acid','LBXSBU':'Urea nitrogen','LBXSTP':'Total protein',
 'LBXSCH':'Cholesterol','LBXSTR':'Triglycerides','LBXSGTSI':'GGT','LBXSATSI':'ALT','LBXSASSI':'AST','LBXSLDSI':'LDH','LBXSTB':'Total bilirubin','LBXSCA':'Calcium',
 'LBXSPH':'Phosphorus','LBXSNASI':'Sodium','LBXSKSI':'Potassium','LBXSCLSI':'Chloride','LBXSC3SI':'Bicarbonate','LBXSIR':'Iron','LBXWBCSI':'White cell count',
 'LBXLYPCT':'Lymphocytes %','LBXMOPCT':'Monocytes %','LBXNEPCT':'Neutrophils %','LBXEOPCT':'Eosinophils %','LBXBAPCT':'Basophils %','LBXRBCSI':'Red cell count',
 'LBXHGB':'Haemoglobin','LBXHCT':'Haematocrit','LBXMCVSI':'MCV','LBXMCHSI':'MCH','LBXMC':'MCHC','LBXRDW':'RDW','LBXPLTSI':'Platelets','LBXMPSI':'Mean platelet volume','logCRP':'CRP (log)'}
def breslow(lp, t, e):
    o = np.argsort(t); t, e, lp = t[o], e[o], lp[o]; ut = np.unique(t[e == 1]); cs = np.cumsum(np.exp(lp)[::-1])[::-1]
    idx = np.searchsorted(t, ut, side='left'); d = np.bincount(np.searchsorted(ut, t[e == 1]), minlength=len(ut))
    return ut, np.cumsum(d / cs[idx])
def H_at(bh, tau):
    ut, H = bh; i = np.searchsorted(ut, np.atleast_1d(tau), side='right') - 1; out = np.where(i < 0, 0.0, H[np.clip(i, 0, None)])
    return out if np.ndim(tau) else float(out[0])
def risk_at(lp, bh, tau): return 1 - np.exp(-H_at(bh, tau) * np.exp(lp))
def cox_pl(lp, t, e):
    o = np.argsort(-t); lp, t, e = lp[o], t[o], e[o]; lse = np.logaddexp.accumulate(lp); return np.sum(e * (lp - lse))
def cox(T, E, X, w=None):
    n, p = X.shape; w = np.ones(n) if w is None else w / np.mean(w)
    o = np.argsort(-T); T, E, X, w = T[o], E[o], X[o], w[o]
    _, inv = np.unique(-T, return_inverse=True); last = pd.Series(np.arange(n)).groupby(inv).transform('max').values
    def f(b):
        eta = X @ b; ew = w * np.exp(eta); cs = np.cumsum(ew)[last]; cx = np.cumsum(ew[:, None] * X, 0)[last]
        return -np.sum(w * E * (eta - np.log(cs))), -np.sum((w * E)[:, None] * (X - cx / cs[:, None]), 0)
    r = optimize.minimize(lambda b: f(b)[0], np.zeros(p), jac=lambda b: f(b)[1], method='BFGS', options={'gtol': 1e-7})
    return r.x
def km(t, e, tau, w=None):
    w = np.ones(len(t)) if w is None else np.asarray(w, float); o = np.argsort(t); t, e, w = t[o], e[o], w[o]
    ut, inv = np.unique(t, return_inverse=True); dw = np.bincount(inv, w * e); nw = np.bincount(inv, w)
    atr = np.cumsum(nw[::-1])[::-1]; m = (ut <= tau) & (dw > 0)
    return 1 - np.prod(1 - dw[m] / atr[m])
def svyw(df):
    """Combined-cycle MEC weights (NCHS rule: 4-year weight for 1999-2002 when combined with other cycles)."""
    cyc = sorted(df.cycle.unique()); n2 = len(cyc)
    w = df.WTMEC2YR / n2
    ab = df.cycle.isin(['A', 'B'])
    if ab.any() and set(['A', 'B']).issubset(cyc): w = np.where(ab, df.WTMEC4YR * 2 / n2, w)
    return pd.Series(np.asarray(w, float), index=df.index)
