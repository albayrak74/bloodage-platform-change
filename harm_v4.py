# G5 v4 step 4: outcome-free harmonisation scenarios in 2011-2018; validation of the boundary-step method against the NCHS bridging equations
import pandas as pd, numpy as np, json, warnings
from sksurv.metrics import concordance_index_ipcw
from sksurv.util import Surv
from common import *
warnings.filterwarnings('ignore'); rng = np.random.default_rng(11)
S = pd.read_pickle('out/scores.pkl'); MJ = json.load(open('out/bloodage_en_model.json'))
beta = pd.Series(MJ['beta']); mu = pd.Series(MJ['mean']); sd = pd.Series(MJ['sd']); H0 = {float(k): v for k, v in MJ['H0'].items()}
bref = {s: MJ['ref_models'][str(s)]['b'] for s in (0, 1)}; H0ref = {s: MJ['ref_models'][str(s)]['H0_10y_at_age50'] for s in (0, 1)}
BRIDGE_J = {'LBXSAL': ('lin', 1.044, 0.01128), 'LBXSAPSI': ('log10', 1.001, -0.04294), 'LBXSASSI': ('lin', 1.018, 3.762), 'LBXSATSI': ('lin', 1.013, 2.688),
            'LBXSBU': ('lin', 1.001, 0.4488), 'LBXSCH': ('lin', 1.046, -2.203), 'LBXSCR': ('lin', 1.051, -0.06945), 'LBXSGTSI': ('lin', 0.8042, 2.363),
            'LBXSIR': ('lin', 0.9776, -4.494), 'LBXSLDSI': ('lin', 0.8568, 2.062), 'LBXSTR': ('lin', 0.9655, -7.020), 'LBXSUA': ('lin', 0.9323, 0.2326)}
NOBRIDGE = [c for c in BIO if c not in BRIDGE_J]
CBC_DOC_H = ['LBXRDW', 'LBXWBCSI', 'LBXHCT', 'LBXMCHSI', 'LBXMC']          # NCHS CBC_H analytic note
def tr(d):
    d = d.copy()
    for c in SKEW: d[c] = np.log(d[c].clip(lower=0.1))
    return d
def untr(d):
    d = d.copy()
    for c in SKEW: d[c] = np.exp(d[c])
    return d
def lp_en(d): return ((tr(d)[ALL] - mu[ALL]) / sd[ALL]) @ beta[ALL]
def ba(lp, f): b = np.where(f == 1, bref[1], bref[0]); h = np.where(f == 1, H0ref[1], H0ref[0]); return 50 + (np.log(H0[10.0]) + lp - np.log(h)) / b
def bridge(d):
    d = d.copy(); m = d.cycle == 'J'
    for c, (ty, b, a) in BRIDGE_J.items():
        x = d.loc[m, c]; d.loc[m, c] = 10 ** (b * np.log10(x.clip(lower=0.1)) + a) if ty == 'log10' else (b * x + a)
    return d
T = tr(S); T['agegrp'] = pd.cut(T.RIDAGEYR, [19, 39, 59, 79, 81], labels=['a', 'b', 'c', 'd'])
def stepdiff(d0, d1, c, s):
    """sex-specific, age-group-standardised mean difference d1-d0 on the transformed scale"""
    a = d0[d0.female == s].groupby('agegrp', observed=True)[c].mean(); b = d1[d1.female == s].groupby('agegrp', observed=True)[c].mean()
    w = T[T.female == s].agegrp.value_counts(normalize=True); return float(((b - a) * w.reindex(a.index)).sum() / w.reindex(a.index).sum())
STEP_GH = {(c, s): stepdiff(T[T.cycle == 'G'], T[T.cycle == 'H'], c, s) for c in CBC for s in (0, 1)}
STEP_IJ = {(c, s): stepdiff(T[T.cycle == 'I'], T[T.cycle == 'J'], c, s) for c in BIO for s in (0, 1)}
# validation of the step method: for the 12 bridged analytes, compare the empirical I->J step with the step implied by the bridging equations
TJb = tr(bridge(S)); val = []
for c in BRIDGE_J:
    for s in (0, 1):
        emp = STEP_IJ[(c, s)]; implied = float((T[(T.cycle == 'J') & (T.female == s)][c] - TJb[(TJb.cycle == 'J') & (TJb.female == s)][c]).mean())
        val.append(dict(marker=c, name=NAMES[c], sex='women' if s else 'men', empirical_step_SD=emp / T[c].std(), bridging_implied_SD=implied / T[c].std()))
val = pd.DataFrame(val); val.to_csv('out/t_step_validation.csv', index=False)
print(val.round(3).to_string()); print('corr', np.corrcoef(val.empirical_step_SD, val.bridging_implied_SD)[0, 1])
def apply_steps(d, which):
    d = tr(d)
    for s in (0, 1):
        f = d.female == s
        if 'cbc' in which:
            cols = CBC_DOC_H if 'cbcdoc' in which else CBC
            for c in cols: d.loc[f & d.cycle.isin(['H', 'I', 'J']), c] -= STEP_GH[(c, s)]
        if 'bio' in which:
            for c in (NOBRIDGE if 'bridge' in which else BIO): d.loc[f & (d.cycle == 'J'), c] -= STEP_IJ[(c, s)]
    return untr(d)
def qmap(d, ref, cols):
    d = d.copy(); AG = [(20, 40), (40, 60), (60, 80), (80, 200)]
    for c in cols:
        for (cy, s), g in d.groupby(['cycle', 'female']):
            for lo, hi in AG:
                idx = g.index[(g.RIDAGEYR >= lo) & (g.RIDAGEYR < hi)]; rv = ref[(ref.female == s) & (ref.RIDAGEYR >= lo) & (ref.RIDAGEYR < hi)][c].dropna().values
                if len(idx) < 20 or len(rv) < 20: continue
                pr = d.loc[idx, c].rank(pct=True).values; d.loc[idx, c] = np.quantile(rv, np.clip(pr - 0.5 / len(idx), 0, 1))
    return d
V = S[S.set.isin(['V1', 'V2'])].copy(); REFD = S[S.cycle.isin(['D', 'E', 'F'])]
SC = {'Measured': V, 'NCHS bridging equations (2017-2018 chemistry)': bridge(V)}
SC['Bridging + boundary-step correction (documented CBC indices, 2013-2018; non-bridged chemistry, 2017-2018)'] = apply_steps(bridge(V), 'cbcdoc+bio+bridge')
SC['Bridging + boundary-step correction (all CBC indices; non-bridged chemistry)'] = apply_steps(bridge(V), 'cbc+bio+bridge')
SC['Boundary-step correction only (no bridging equations)'] = apply_steps(V, 'cbc+bio')
SC['Quantile mapping of all markers to 2005-2010 (upper bound)'] = qmap(V, REFD, MARK)
def uno(d, s, tau): y = Surv.from_arrays(d.dead.astype(bool).values, d.fu_y.values); return concordance_index_ipcw(y, y, np.asarray(s), tau=tau)[0]
rows = []
for name, d in SC.items():
    lp = lp_en(d).values; d = d.assign(lp=lp, BA=ba(lp, d.female.values))
    for grp, m in [('2011-2014', d.cycle.isin(['G', 'H'])), ('2011-2012', d.cycle == 'G'), ('2013-2014', d.cycle == 'H'),
                   ('2015-2018', d.cycle.isin(['I', 'J'])), ('2015-2016', d.cycle == 'I'), ('2017-2018', d.cycle == 'J')]:
        dm = d[m]; w = svyw(dm).values; tau = 5.0 if grp.startswith('2011') or grp.startswith('2013') else 2.0
        r = 1 - np.exp(-H0[tau] * np.exp(dm.lp.values)); obs = km(dm.fu_y.values, dm.dead.values, tau, w); u79 = dm.RIDAGEYR.values < 80
        row = dict(scenario=name, group=grp, tau=tau, BAgap_w=np.average((dm.BA - dm.RIDAGEYR)[u79], weights=w[u79]), OE_w=obs / np.average(r, weights=w),
                   uno=uno(dm, dm.lp.values, 5.0 if tau == 5.0 else 3.0))
        for s in (0, 1):
            ms = dm.female.values == s; row['OE_w_' + ('women' if s else 'men')] = km(dm.fu_y.values[ms], dm.dead.values[ms], tau, w[ms]) / np.average(r[ms], weights=w[ms])
        bb = []
        for _ in range(200):
            j = rng.integers(0, len(dm), len(dm)); bb.append(km(dm.fu_y.values[j], dm.dead.values[j], tau, w[j]) / np.average(r[j], weights=w[j]))
        row['OE_lo'], row['OE_hi'] = np.percentile(bb, [2.5, 97.5]); rows.append(row)
H = pd.DataFrame(rows); H.to_csv('out/t_harmonisation.csv', index=False); pd.set_option('display.width', 250); print(H.round(3).to_string())
# age-only reference O/E for the same groups (denominator of the blood-attributable miscalibration)
LPS = pd.DataFrame({'SEQN': V.SEQN.values, 'cycle': V.cycle.values, 'female': V.female.values, 'RIDAGEYR': V.RIDAGEYR.values, 'fu_y': V.fu_y.values, 'dead': V.dead.values})
for i, (name, d) in enumerate(SC.items()): LPS[f'lp{i}'] = lp_en(d).values
LPS.to_pickle('out/harm_lps.pkl'); json.dump(list(SC), open('out/harm_names.json', 'w'))
STEPS = pd.DataFrame([dict(marker=c, sex=s, boundary='GH', step=v) for (c, s), v in STEP_GH.items()] + [dict(marker=c, sex=s, boundary='IJ', step=v) for (c, s), v in STEP_IJ.items()])
STEPS.to_csv('out/t_step_values.csv', index=False)
