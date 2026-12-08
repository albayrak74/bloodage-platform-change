# G5 v5 analysis 4: multiple imputation of missing analytes (instead of derivation medians); BloodAge-EN refitted in each imputed
# derivation set (same elastic-net procedure as v4) and evaluated unchanged in the validation sets. Results pooled over m=5 imputations.
import pandas as pd, numpy as np, json, warnings, time
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import KFold
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_ipcw
from sksurv.util import Surv
from common import *
warnings.filterwarnings('ignore'); T0 = time.time()
D = pd.read_pickle('out/p7.pkl'); D['n_mark_raw'] = D[MARK].notna().sum(1); D = D[D.n_mark_raw >= 30].reset_index(drop=True); D['dead'] = D.dead.astype(int)
miss = D[MARK].isna(); info = {'n_with_any_missing': int(miss.any(axis=1).sum()), 'cells_missing_pct': float(miss.values.mean() * 100)}
def logt(d):
    d = d.copy()
    for c in SKEW: d[c] = np.log(d[c].clip(lower=0.1))
    return d
X0 = logt(D)[MARK]
aux = pd.get_dummies(D.cycle, prefix='cyc', dtype=float).assign(age=D.RIDAGEYR, female=D.female, dead=D.dead, lfu=np.log(D.fu_y.clip(lower=0.05)))
def fit_en(tr, seed=1):
    mu_, sd_ = tr[ALL].mean(), tr[ALL].std().replace(0, 1); X = ((tr[ALL] - mu_) / sd_).values; y = Surv.from_arrays(tr.dead.astype(bool), tr.fu_y)
    m = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=1e-4, n_alphas=60, fit_baseline_model=False).fit(X, y); al = m.alphas_; dev = np.zeros(len(al))
    for a, b in KFold(5, shuffle=True, random_state=seed).split(X):
        mm = CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=al, fit_baseline_model=False).fit(X[a], y[a])
        for j, x in enumerate(al): dev[j] -= cox_pl(mm.predict(X[b], alpha=x), tr.fu_y.values[b], tr.dead.values[b])
    j = int(np.argmin(dev)); beta = m.coef_[:, j]
    pred = lambda d: ((d[ALL] - mu_) / sd_).values @ beta
    bh = breslow(pred(tr), tr.fu_y.values, tr.dead.values); return pred, bh, pd.Series(beta, index=ALL)
def uno(d, s, tau): y = Surv.from_arrays(d.dead.astype(bool).values, d.fu_y.values); return concordance_index_ipcw(y, y, np.asarray(s), tau=tau)[0]
MJ = json.load(open('bloodage_en_model.json')); bref = {s: MJ['ref_models'][str(s)]['b'] for s in (0, 1)}; H0ref = {s: MJ['ref_models'][str(s)]['H0_10y_at_age50'] for s in (0, 1)}
def evaluate(Dm, pred, bh):
    out = {}; lp = pred(Dm); H10 = H_at(bh, 10.0)
    b = np.where(Dm.female == 1, bref[1], bref[0]); h = np.where(Dm.female == 1, H0ref[1], H0ref[0]); BA = 50 + (np.log(H10) + lp - np.log(h)) / b
    for lab, m, tau, ctau in [('V1', Dm.cycle.isin(['G', 'H']), 5.0, 5.0), ('V2', Dm.cycle.isin(['I', 'J']), 2.0, 3.0), ('J', Dm.cycle == 'J', 2.0, 3.0)]:
        d = Dm[m]; l = lp[m.values]; w = svyw(d).values; r = 1 - np.exp(-H_at(bh, tau) * np.exp(l))
        out[f'{lab}_uno'] = uno(d, l, ctau); out[f'{lab}_OE'] = km(d.fu_y.values, d.dead.values, tau, w) / np.average(r, weights=w)
        u = d.RIDAGEYR.values < 80; out[f'{lab}_gap'] = np.average((BA[m.values] - d.RIDAGEYR.values)[u], weights=w[u])
    return out
res = []
# reference: v4 approach (sex-specific derivation medians), refitted here with the same code for a like-for-like comparison
Dmed = D.copy(); MED = D[D.cycle.isin(list('ABCDEF'))].groupby('female')[MARK].median()
for s in (0, 1): m = Dmed.female == s; Dmed.loc[m, MARK] = Dmed.loc[m, MARK].fillna(MED.loc[s])
Dl = logt(Dmed); der = Dl[Dl.cycle.isin(list('ABCDEF'))]; pred, bh, b0 = fit_en(der); r = evaluate(Dl, pred, bh); r['method'] = 'median'; res.append(r); print(r, f'{time.time()-T0:.0f}s', flush=True)
betas = [b0.rename('median')]
for i in range(5):
    imp = IterativeImputer(estimator=BayesianRidge(), sample_posterior=True, max_iter=10, random_state=100 + i)
    Z = imp.fit_transform(pd.concat([X0, aux], axis=1).values)[:, :len(MARK)]
    Dm = D.copy(); Dm[MARK] = Z; Dm = Dm  # already on the transformed scale for SKEW analytes
    der = Dm[Dm.cycle.isin(list('ABCDEF'))]; pred, bh, bi = fit_en(der); r = evaluate(Dm, pred, bh); r['method'] = f'MI{i+1}'; res.append(r); betas.append(bi.rename(f'MI{i+1}'))
    print(r, f'{time.time()-T0:.0f}s', flush=True)
R = pd.DataFrame(res); R.to_csv('out/v5_t_mi.csv', index=False)
pooled = R[R.method.str.startswith('MI')].drop(columns='method').agg(['mean', 'min', 'max']).T; pooled['median_imputation'] = R[R.method == 'median'].drop(columns='method').iloc[0]
pooled.to_csv('out/v5_t_mi_pooled.csv'); print(pooled.round(3).to_string())
pd.concat(betas, axis=1).to_csv('out/v5_mi_betas.csv'); json.dump(info, open('out/v5_mi_info.json', 'w'), indent=1); print(info)
