# G5 v7: corrections after the final statistical review.
#  (1) joint segmented model with both documented level shifts (cycles 2005-06..2017-18): net = chemistry + CBC by construction
#  (2) 2021 upgrade: change in BloodAge-EN minus age (20-79 years) and its components incl. the age/sex term
#  (3) 2-year O/E in derivation (out-of-fold) and 2011-2014, so that calibration is compared at one horizon
#  (4) chemistry-only correction (bridging + step for non-bridged chemistry, CBC untouched); Uno's C at 2 years in single cycles
#  (5) calibration by sex incl. participants coded 80+, with one set of resamples per sex x period
#  (6) one-year bias in the adverse direction for log-transformed analytes; signed shift at the 2017 platform difference
import pandas as pd, numpy as np, json, warnings
from scipy import stats
warnings.filterwarnings('ignore')
from harm_v4 import *          # S, V, H0, bridge, apply_steps, lp_en, ba, km, svyw, uno, BRIDGE_J, NOBRIDGE ... (re-runs the harmonisation table)
import v5_core as C
rng = np.random.default_rng(77)
# ---------- (1) joint model ----------
A = C.build_all(); A10 = A[A.cycle.isin(C.CYC)].copy(); W = C.strw(A10)
TA = C.tr(A10)
for c in ['yrs_BIO', 'yrs_CBC'] + ['y_' + m for m in MARK]: TA[c] = A10[c]
TA['gap'] = A10.BA_en - A10.RIDAGEYR
def cyc_means(d, cols): return pd.DataFrame({k: {c: C.std_mean(g, c, W) for c in cols} for k, g in d.groupby('cycle')}).T
WIN = list('DEFGHIJ')
def joint(y):
    x = np.array([C.MID[k] for k in WIN], float); X = np.column_stack([np.ones(7), x - x.mean(), [k in 'HIJ' for k in WIN], [k == 'J' for k in WIN]]).astype(float)
    yy = np.array([y[k] for k in WIN]); b, *_ = np.linalg.lstsq(X, yy, rcond=None); df = 3; s2 = float(np.sum((yy - X @ b) ** 2) / df)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X))); q = stats.t.ppf(0.975, df)
    return dict(step2013=b[2], s13_lo=b[2] - q * se[2], s13_hi=b[2] + q * se[2], step2017=b[3], s17_lo=b[3] - q * se[3], s17_hi=b[3] + q * se[3], trend_per_decade=b[1] * 10, resid_sd=np.sqrt(s2))
cols = ['gap', 'yrs_BIO', 'yrs_CBC', 'y_LBXRDW', 'y_LBXSAL', 'y_LBXSCLSI']
M = cyc_means(TA, cols); J1 = pd.DataFrame({c: joint(M[c]) for c in cols}).T
BS = {c: [] for c in cols}
for it in range(300):
    d = TA.groupby('cycle', group_keys=False).apply(lambda g: g.sample(len(g), replace=True, random_state=int(rng.integers(1e9)))); Mb = cyc_means(d, cols)
    for c in cols: r = joint(Mb[c]); BS[c].append((r['step2013'], r['step2017']))
for c in cols:
    b = np.array(BS[c]); J1.loc[c, ['b13_lo', 'b13_hi']] = np.percentile(b[:, 0], [2.5, 97.5]); J1.loc[c, ['b17_lo', 'b17_hi']] = np.percentile(b[:, 1], [2.5, 97.5])
J1.to_csv('out/v7_t_joint_model.csv'); print(J1.round(2).to_string())
# ---------- (2) 2021 upgrade ----------
A['gap'] = A.BA_en - A.RIDAGEYR; A['rest'] = A.gap - A.yrs_BIO - A.yrs_CBC
P79, L79 = A[(A.cycle == 'P') & (A.RIDAGEYR < 80)], A[(A.cycle == 'L') & (A.RIDAGEYR < 80)]
W79 = W[[i for i in W.index if i[1] != '80+']]
def d3(p, l): return {k: C.std_mean(l, k, W79) - C.std_mean(p, k, W79) for k in ['gap', 'yrs_BIO', 'yrs_CBC', 'rest', 'RIDAGEYR']}
obs = d3(P79, L79); bb = []
for i in range(500):
    bb.append(d3(P79.sample(len(P79), replace=True, random_state=int(rng.integers(1e9))), L79.sample(len(L79), replace=True, random_state=int(rng.integers(1e9)))))
bb = pd.DataFrame(bb); T3 = pd.DataFrame({'est': obs, 'lo': bb.quantile(0.025), 'hi': bb.quantile(0.975)}); T3.to_csv('out/v7_t_third_gap.csv'); print(T3.round(3).to_string())
# ---------- (3)+(4) calibration at 2 years; chemistry-only correction ----------
def oe_ci(d, r, tau, B=1000, seed=1):
    g = np.random.default_rng(seed); w = svyw(d).values; t, e = d.fu_y.values, d.dead.values
    est = km(t, e, tau, w) / np.average(r, weights=w); bs = []
    for _ in range(B):
        j = g.integers(0, len(d), len(d)); bs.append(km(t[j], e[j], tau, w[j]) / np.average(r[j], weights=w[j]))
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5), int(((e == 1) & (t <= tau)).sum())
rows = []
D = S[S.set == 'DER']
for lab, d, col in [('1999-2010 (out-of-fold)', D, 'oof_r2_en'), ('2011-2014', V[V.cycle.isin(['G', 'H'])], 'r2_en'), ('2011-2012', V[V.cycle == 'G'], 'r2_en'), ('2013-2014', V[V.cycle == 'H'], 'r2_en'),
                    ('2015-2016', V[V.cycle == 'I'], 'r2_en'), ('2017-2018', V[V.cycle == 'J'], 'r2_en')]:
    for mk, mlab in [(col, 'BloodAge-EN'), (col.replace('_en', '_agesex'), 'Age and sex')]:
        e, lo, hi, nd = oe_ci(d, d[mk].values, 2.0); rows.append(dict(period=lab, model=mlab, scenario='as measured', n=len(d), deaths_2y=nd, OE=e, lo=lo, hi=hi))
SC2 = {'bridging equations only': bridge(V), 'bridging + step correction of non-bridged chemistry (CBC as measured)': apply_steps(bridge(V), 'bio+bridge'),
       'bridging + step correction (chemistry and documented CBC indices)': apply_steps(bridge(V), 'cbcdoc+bio+bridge')}
unos = []
for name, d in [('as measured', V)] + list(SC2.items()):
    lp = lp_en(d).values; d = d.assign(lp=lp, BA=ba(lp, d.female.values), r2=1 - np.exp(-H0[2.0] * np.exp(lp)))
    for per, m in [('2015-2016', d.cycle == 'I'), ('2017-2018', d.cycle == 'J'), ('2015-2018', d.cycle.isin(['I', 'J']))]:
        dm = d[m]; w = svyw(dm).values; u79 = dm.RIDAGEYR.values < 80
        if name != 'as measured':
            e, lo, hi, nd = oe_ci(dm, dm.r2.values, 2.0); rows.append(dict(period=per, model='BloodAge-EN', scenario=name, n=len(dm), deaths_2y=nd, OE=e, lo=lo, hi=hi))
        unos.append(dict(period=per, scenario=name, gap_w=np.average((dm.BA - dm.RIDAGEYR)[u79], weights=w[u79]), uno_2y=uno(dm, dm.lp.values, 2.0) if per != '2015-2018' else np.nan,
                         gap_sd=float(np.sqrt(np.cov((dm.BA - dm.RIDAGEYR)[u79], aweights=w[u79])))))
pd.DataFrame(rows).to_csv('out/v7_t_oe_2y.csv', index=False); pd.DataFrame(unos).to_csv('out/v7_t_uno2y_gap.csv', index=False)
pd.set_option('display.width', 250); print(pd.DataFrame(rows).round(3).to_string()); print(pd.DataFrame(unos).round(3).to_string())
# ---------- (6) one-year bias, adverse direction ----------
DER3 = A[A.cycle.isin(['D', 'E', 'F'])]; R = pd.read_csv('out/v5_t_allowable_bias.csv'); out = []
for _, r in R.iterrows():
    c = r.marker; b = C.beta[c]; logt = c in SKEW; med = DER3[c].median(); o = dict(marker=c, name=r['name'], direction=r.direction, log=logt)
    yrs_des, yrs_17 = [], []
    for s, lab in ((1, 'women'), (0, 'men')):
        q = C.sd[c] * C.bref[s] / abs(b)
        if logt: o['adverse_pct_' + lab] = (np.exp(q) - 1) * 100 if b > 0 else (1 - np.exp(-q)) * 100
        else: o['adverse_pct_' + lab] = q / med * 100
        p = r.ricos_desirable_bias
        if pd.notna(p): yrs_des.append((np.log(1 + p / 100) if b > 0 else -np.log(1 - p / 100)) / q if logt else p / 100 * med / q)
        p = r.nchs_diff_2017_pct
        if pd.notna(p): yrs_17.append(np.sign(b) * (np.log(1 + p / 100) if logt else p / 100 * med) / q)
    o['years_at_desirable'] = np.mean(yrs_des) if yrs_des else np.nan; o['signed_years_at_2017_diff'] = np.mean(yrs_17) if yrs_17 else np.nan
    o['old'] = (r.allow_pct_women, r.allow_pct_men, r.years_at_desirable_bias, r.years_at_nchs_2017, r.nchs_diff_2017_pct); out.append(o)
O = pd.DataFrame(out); O.to_csv('out/v7_t_allowable_fixed.csv', index=False)
print(O[O.log | O.signed_years_at_2017_diff.notna()].round(2).to_string()); print('sum years at desirable', O.years_at_desirable.sum().round(2), O.years_at_desirable.notna().sum())
