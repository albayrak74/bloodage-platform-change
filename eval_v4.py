# G5 v4 step 2: discrimination, calibration, age bands, laboratory shifts, natural experiments, harmonisation
import pandas as pd, numpy as np, json, warnings, time
from sksurv.metrics import concordance_index_ipcw, cumulative_dynamic_auc
from sksurv.util import Surv
from fastc import cidx
from common import *
warnings.filterwarnings('ignore'); T0 = time.time(); log = lambda *a: print(f'[{time.time()-T0:6.0f}s]', *a, flush=True)
S = pd.read_pickle('out/scores.pkl'); MODEL = json.load(open('out/bloodage_en_model.json'))
DER, V1, V2 = [S[S.set == k].reset_index(drop=True) for k in ('DER', 'V1', 'V2')]
TAU = {'DER': 10.0, 'V1': 5.0, 'V2': 3.0}; TCAL = {'DER': 10.0, 'V1': 5.0, 'V2': 2.0}
R = {}
rng = np.random.default_rng(2026)
def uno(d, s, tau):
    y = Surv.from_arrays(d.dead.astype(bool).values, d.fu_y.values)
    return concordance_index_ipcw(y, y, np.asarray(s, float), tau=tau)[0]
def tdauc(d, s, tau):
    y = Surv.from_arrays(d.dead.astype(bool).values, d.fu_y.values)
    return float(cumulative_dynamic_auc(y, y, np.asarray(s, float), [tau])[0][0])
def scores(d, setname):
    p = 'oof_' if setname == 'DER' else ''
    o = {'Chronological age': d.RIDAGEYR.values, 'Age and sex (Cox)': d[p + 'agesex'].values, 'KDM, 8 markers': d[p + 'kdm'].values,
         'Linear Cox, 8 PhenoAge markers': d[p + 'p8lin'].values, 'Elastic-net Cox, 36 markers (BloodAge-EN)': d[p + 'en'].values,
         'Gradient-boosted Cox, 36 markers': d[p + 'gb'].values}
    if d.PhenoAge.notna().all(): o['PhenoAge (published)'] = d.PhenoAge.values
    return o
# ---------- 1. discrimination ----------
disc = []; diffs = []
for name, d in [('DER', DER), ('V1', V1), ('V2', V2)]:
    sc = scores(d, name); tau = TAU[name]
    for k, s in sc.items():
        disc.append(dict(set=name, measure=k, uno=uno(d, s, tau), harrell=cidx(d.fu_y.values, d.dead.values, s), auc=tdauc(d, s, min(tau, d.fu_y[d.dead == 1].max() - 0.01)), tau=tau))
    # bootstrap CIs for Uno C and differences from BloodAge-EN (V1, V2: 300 resamples; DER: Harrell, 300)
    B = 300; keys = list(sc); n = len(d); bt = {k: [] for k in keys}
    for b in range(B):
        i = rng.integers(0, n, n); db = d.iloc[i]
        for k in keys: bt[k].append(uno(db, sc[k][i], tau) if name != 'DER' else cidx(db.fu_y.values, db.dead.values, sc[k][i]))
    for k in keys:
        a = np.array(bt[k]); disc_row = [r for r in disc if r['set'] == name and r['measure'] == k][0]
        disc_row['lo'], disc_row['hi'] = np.percentile(a, [2.5, 97.5])
        dd = np.array(bt['Elastic-net Cox, 36 markers (BloodAge-EN)']) - a
        diffs.append(dict(set=name, vs=k, diff=float(np.mean(dd)), lo=float(np.percentile(dd, 2.5)), hi=float(np.percentile(dd, 97.5)), metric='Uno' if name != 'DER' else 'Harrell'))
    log('disc', name)
pd.DataFrame(disc).to_csv('out/t_discrimination.csv', index=False); pd.DataFrame(diffs).to_csv('out/t_disc_diffs.csv', index=False)
# ---------- 2. age bands (validation), with and without the >=80 band ----------
bands = []
for name, d in [('V1', V1), ('V2', V2)]:
    sc = scores(d, name); tau = TAU[name]
    for lab, m in [('20-64', d.RIDAGEYR < 65), ('65-79', (d.RIDAGEYR >= 65) & (d.RIDAGEYR < 80)), ('>=80 (top-coded)', d.RIDAGEYR >= 80), ('>=65 incl. 80+', d.RIDAGEYR >= 65)]:
        dm = d[m]; idx = np.where(m)[0]
        for k, s in sc.items():
            est = uno(dm, s[idx], tau); bb = []
            for b in range(200):
                j = rng.integers(0, len(dm), len(dm)); bb.append(uno(dm.iloc[j], s[idx][j], tau))
            bands.append(dict(set=name, band=lab, n=len(dm), deaths=int(dm.dead.sum()), measure=k, uno=est, lo=np.percentile(bb, 2.5), hi=np.percentile(bb, 97.5)))
        if lab in ('65-79', '>=65 incl. 80+'):
            dm60 = dm.copy(); s60 = dm60.en60.values
            if np.isfinite(s60).all():
                bands.append(dict(set=name, band=lab, n=len(dm), deaths=int(dm.dead.sum()), measure='Elastic-net Cox fitted in adults >=60', uno=uno(dm60, s60, tau)))
            fi = dm.FI_lab.values; ok = np.isfinite(fi)
            bands.append(dict(set=name, band=lab, n=int(ok.sum()), deaths=int(dm.dead[ok].sum()), measure='FI-Lab', uno=uno(dm[ok], fi[ok], tau)))
    log('bands', name)
pd.DataFrame(bands).to_csv('out/t_agebands.csv', index=False)
# ---------- 3. calibration ----------
def oe(d, risk, tau, w=None):
    obs = km(d.fu_y.values, d.dead.values, tau, w); exp_ = np.average(risk, weights=w); return obs / exp_, obs, exp_
def slope(d, risk, tau):
    t = np.minimum(d.fu_y.values, tau); e = ((d.dead.values == 1) & (d.fu_y.values <= tau)).astype(float)
    lp = np.log(-np.log(1 - np.clip(risk, 1e-8, 1 - 1e-8))); return float(cox(t, e, lp[:, None])[0])
cal = []
for name, d in [('DER', DER), ('V1', V1), ('V2', V2)]:
    tau = TCAL[name]; p = 'oof_' if name == 'DER' else ''; w = svyw(d).values
    for mk, lab in [('agesex', 'Age and sex'), ('p8lin', 'Linear Cox, 8 PhenoAge markers'), ('en', 'BloodAge-EN'), ('gb', 'Gradient-boosted Cox')]:
        r = d[f'{p}r{int(tau)}_{mk}'].values
        for sub, m in [('all', np.ones(len(d), bool)), ('women', d.female.values == 1), ('men', d.female.values == 0)] + \
                      ([(f'cycle {c}', d.cycle.values == c) for c in sorted(d.cycle.unique())] if name != 'DER' else []):
            dm = d[m]; rr = r[m]; ww = w[m]
            o_u, ob, ex = oe(dm, rr, tau); o_w, obw, exw = oe(dm, rr, tau, ww)
            bb = []
            for b in range(200):
                j = rng.integers(0, len(dm), len(dm)); bb.append(oe(dm.iloc[j], rr[j], tau, ww[j])[0])
            cal.append(dict(set=name, model=lab, group=sub, tau=tau, OE_unweighted=o_u, OE_weighted=o_w, OE_w_lo=np.percentile(bb, 2.5), OE_w_hi=np.percentile(bb, 97.5),
                            observed_w=obw, expected_w=exw, slope=slope(dm, rr, tau) if sub == 'all' else np.nan))
    log('cal', name)
pd.DataFrame(cal).to_csv('out/t_calibration.csv', index=False)
# deciles for calibration plot
dec = []
for name, d in [('DER', DER), ('V1', V1), ('V2', V2)]:
    tau = TCAL[name]; p = 'oof_' if name == 'DER' else ''; r = d[f'{p}r{int(tau)}_en'].values
    q = pd.qcut(r, 10, labels=False, duplicates='drop')
    for g in range(q.max() + 1):
        m = q == g; dec.append(dict(set=name, decile=g + 1, predicted=r[m].mean(), observed=km(d.fu_y.values[m], d.dead.values[m], tau)))
pd.DataFrame(dec).to_csv('out/t_cal_deciles.csv', index=False)
S.to_pickle('out/scores_eval.pkl'); log('done')
