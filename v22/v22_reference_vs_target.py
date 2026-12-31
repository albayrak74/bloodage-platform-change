# G5 v22: is it the algorithm or the group on which it is fitted? Chemistry change of 2017 (and CBC change of 2012), NHANES.
# Design written before any result of this script was seen; added after all v4-v21 results were known, so exploratory.
#  (A) Factorial: five alignment algorithms (mean shift, mean and SD, quantile mapping, CORAL, empirical-Bayes location/scale as in ComBat),
#      each fitted once on the target group (adults 20-79 y, the people to be scored) and once on the reference group (adolescents 12-19 y),
#      always applied to the adults. Plus the hybrid of v21 (NCHS 2017 equations for 12 analytes, adolescent shift for nine).
#  (B) Known changes added to the later cycle: albumin (raises BloodAge-EN by 1 y) in adults only / both groups / adolescents only;
#      and a change in all 21 analytes equal to their mean difference per 5 years of age in 2015-16 adults, in adults only.
#      Kept change = output with minus without the added change; benchmark = same change in 2015-16 adults (reference scale).
#  (C) No-change control: the shift correction at adjacent cycle boundaries without a documented platform change (from 2005-06 on).
#  (D) Size of the reference group: simple random subsamples of n adolescents per cycle, shift correction.
#  (E) Second change: CBC analyser 2012 (2011-12 to 2013-14), 15 CBC indices, same factorial without the hybrid.
#  (F) Added after (A)-(E) had been seen in a trial run without intervals, to explain why the tree model keeps less than its benchmark: albumin change of
#      0.5, 1, 2 and 3 BloodAge-EN years in adults only, (i) as released and (ii) with albumin spread uniformly within its reporting unit (0.1 g/dL) in every cycle.
# Outcome models are frozen: BloodAge-EN (elastic-net Cox) and the gradient-boosted Cox model. Outcome: age- and sex-standardised weighted mean of
# biological minus chronological age, difference from the cycle before the change. Intervals: rescaled bootstrap of PSUs (adults and adolescents of a PSU together).
#  python3 v22_reference_vs_target.py <data.csv.gz> <folder with models> <output folder> <resamples> <processes>
import sys, json, numpy as np, pandas as pd, xgboost as xgb
from multiprocessing import get_context
np.seterr(over='ignore')  # exp() is also evaluated for columns that are not log-scaled and then discarded
DATA, MOD, OUT, NB, NP = sys.argv[1], sys.argv[2] + '/', sys.argv[3] + '/', int(sys.argv[4]), int(sys.argv[5])
CHEM = 'LBXSAL LBXSCR LBXSGL LBXSAPSI LBXSUA LBXSBU LBXSTP LBXSCH LBXSTR LBXSGTSI LBXSATSI LBXSASSI LBXSLDSI LBXSTB LBXSCA LBXSPH LBXSNASI LBXSKSI LBXSCLSI LBXSC3SI LBXSIR'.split()
CBC = 'LBXWBCSI LBXLYPCT LBXMOPCT LBXNEPCT LBXEOPCT LBXBAPCT LBXRBCSI LBXHGB LBXHCT LBXMCVSI LBXMCHSI LBXMC LBXRDW LBXPLTSI LBXMPSI'.split(); AN = CHEM + CBC
M = json.load(open(MOD + 'bloodage_en_model.json')); LOG = [c for c in AN if c in M['log_transformed']]; IL = np.array([c in LOG for c in AN])
EQ = {'LBXSAL': (0, 1.044, .01128), 'LBXSAPSI': (1, 1.001, -.04294), 'LBXSASSI': (0, 1.018, 3.762), 'LBXSATSI': (0, 1.013, 2.688), 'LBXSBU': (0, 1.001, .4488), 'LBXSCH': (0, 1.046, -2.203), 'LBXSCR': (0, 1.051, -.06945),
      'LBXSGTSI': (0, .8042, 2.363), 'LBXSIR': (0, .9776, -4.494), 'LBXSLDSI': (0, .8568, 2.062), 'LBXSTR': (0, .9655, -7.020), 'LBXSUA': (0, .9323, .2326)}  # old = b*new + a (1: log10 scale)
X = pd.read_csv(DATA); X = X[X.age < 80].reset_index(drop=True); ADU = X.age >= 20
FULL = pd.read_csv(DATA); der = FULL[(FULL.age >= 20) & FULL.cycle.isin(list('ABCDEF'))]
for s in (0, 1):
    m = ADU & (X.female == s); X.loc[m, AN] = X.loc[m, AN].fillna(der[der.female == s][AN].median())
X['g'] = np.where(ADU, 10 * X.female + pd.cut(X.age, [0, 19, 39, 59, 79], labels=False), 10 * X.female + 5 + (X.age >= 16))
SW = {}
for n, m in (('a', ADU), ('y', ~ADU)): SW[n] = X[m & (X.cycle != 'L')].g.value_counts(normalize=True).to_dict()
UNIT = {}
for c in AN: u = np.unique(X[c].dropna().values); UNIT[c] = float(np.min(np.diff(u)[np.diff(u) > 1e-4]))
lg = lambda V: np.where(IL, np.log(np.clip(V, .1, None)), V)
unlg = lambda V: np.where(IL, np.exp(V), V)
class S:  # sample: T analytes on the model scale, w, g, age, female, strata, psu
    def __init__(s, d, n): s.n = n; s.T = lg(d[AN].values.astype(float)); s.R = d[AN].values.astype(float); s.w = d.w.values; s.g = d.g.values; s.age = d.age.values.astype(float); s.f = d.female.values; s.st = d.SDMVSTRA.values; s.p = d.SDMVPSU.values
    def take(s, ix):
        o = object.__new__(S); o.n = s.n
        for k in ('T', 'R', 'w', 'g', 'age', 'f', 'st', 'p'): setattr(o, k, getattr(s, k)[ix])
        return o
    def sw(s):  # weights that give the standard age-sex composition
        t = pd.Series(s.w).groupby(s.g).sum(); q = pd.Series({k: SW[s.n].get(k, 0) for k in t.index}); return s.w * (q / t).reindex(s.g).values / q.sum()
def mu(V, w): k = np.isfinite(V); return (np.where(k, V, 0) * w[:, None]).sum(0) / (k * w[:, None]).sum(0)
cols = M['cols']; B = np.array([M['beta'][c] / M['sd'][c] for c in cols]); MU = np.array([M['mean'][c] for c in cols]); IX = [AN.index(c) if c in AN else c for c in cols]
RB = {k: np.array([M['ref_models'][s][k] for s in ('0', '1')]) for k in ('b', 'H0_10y_at_age50')}
GB = xgb.Booster(); GB.load_model(MOD + 'gb_final.json'); FN = GB.feature_names; GB.set_param({'nthread': 1})
def en(T, a, f):
    Z = np.column_stack([a if c == 'RIDAGEYR' else f if c == 'female' else T[:, c] for c in IX]); return 50 + (np.log(M['H0']['10']) + (Z - MU) @ B - np.log(RB['H0_10y_at_age50'][f])) / RB['b'][f] - a
def gb(T, a, f):
    R = unlg(T); Z = np.column_stack([a if c == 'RIDAGEYR' else f if c == 'female' else R[:, AN.index(c)] for c in FN]); return GB.predict(xgb.DMatrix(Z, feature_names=FN), output_margin=True) / RB['b'][f] - a
def out(T, a, w): return np.array([w @ en(T, a.age, a.f), w @ gb(T, a.age, a.f)])
# ---- algorithms: fit(before, after, columns) on one group -> function applied to the adults of the later cycle
PG = np.r_[.01, np.arange(.025, .98, .025), .99]
JIT = np.random.default_rng(22).random(200000)
def wq(v, w, p): o = np.argsort(v); c = np.cumsum(w[o]); return np.interp(p, (c - .5 * w[o]) / c[-1], v[o])
def psd(C, p): l, U = np.linalg.eigh(C); return (U * np.clip(l, 1e-10, None) ** p) @ U.T
def fit(alg, b, a, C, piv):
    wb, wa = b.sw(), a.sw(); Tb, Ta = b.T[:, C], a.T[:, C]; mb, ma = mu(Tb, wb), mu(Ta, wa)
    if alg == 'shift': return lambda V: V + mb - ma
    if alg == 'quantile':
        F = []
        for j, c in enumerate(C):
            q = []
            for s in (b, a):
                r = s.R[:, c]; k = np.isfinite(r); v = r[k] + (JIT[:k.sum()] - .5) * UNIT[AN[c]]; q.append(wq(np.log(np.clip(v, .1, None)) if IL[c] else v, s.sw()[k], PG))
            F.append(q)
        return lambda V: np.column_stack([V[:, j] + np.interp(V[:, j], np.maximum.accumulate(q[1]) + 1e-9 * np.arange(len(PG)), q[0] - q[1]) for j, q in enumerate(F)])
    k0, k1 = np.isfinite(Tb).all(1), np.isfinite(Ta).all(1); cv = lambda T, w, k: np.cov(T[k].T, aweights=w[k])
    if alg == 'CORAL': A_ = psd(cv(Ta, wa, k1), -.5) @ psd(cv(Tb, wb, k0), .5); return lambda V: (V - ma) @ A_ + mb
    sb, sa = np.sqrt(np.diag(cv(Tb, wb, k0))), np.sqrt(np.diag(cv(Ta, wa, k1)))
    if alg == 'mean+SD': return lambda V: (V - ma) / sa * sb + mb
    # ComBat-type: unweighted, sex and age as covariates, first cycle as reference batch; parametric empirical Bayes
    cov = lambda s, k: np.column_stack([s.f[k], (s.age[k] - s.age[k].mean()) / 10., ((s.age[k] - s.age[k].mean()) / 10.) ** 2]); 
    n0, n1 = k0.sum(), k1.sum(); Y = np.vstack([Tb[k0], Ta[k1]]); c0 = b.age[k0].mean(); cc = lambda s, k: np.column_stack([s.f[k], (s.age[k] - c0) / 10., ((s.age[k] - c0) / 10.) ** 2])
    D = np.column_stack([np.r_[np.ones(n0), np.zeros(n1)], np.r_[np.zeros(n0), np.ones(n1)], np.vstack([cc(b, k0), cc(a, k1)])]); H = np.linalg.lstsq(D, Y, rcond=None)[0]; E = Y - D @ H
    s = np.sqrt((E[:n0] ** 2).mean(0)); g = (H[1] - H[0]) / s; Z = E[n0:] / s + g; dl = Z.var(0, ddof=1); gb_, t2 = g.mean(), g.var(ddof=1); m_, v_ = dl.mean(), dl.var(ddof=1); al, be = (2 * v_ + m_ * m_) / v_, (m_ * v_ + m_ ** 3) / v_; gs, ds = g.copy(), dl.copy()
    for _ in range(200):
        gn = (n1 * t2 * g + ds * gb_) / (n1 * t2 + ds); dn = (be + .5 * ((Z - gn) ** 2).sum(0)) / (n1 / 2 + al - 1); e = max(np.abs(gn - gs).max(), np.abs(dn - ds).max()); gs, ds = gn, dn
        if e < 1e-8: break
    return lambda V: (V - s * gs - mb) / np.sqrt(ds) + mb   # scale factor about the mean of the fitting group before the change
ALG = ['shift', 'mean+SD', 'quantile', 'CORAL', 'ComBat']
CI, CB = [AN.index(c) for c in CHEM], [AN.index(c) for c in CBC]; E12 = [AN.index(c) for c in EQ]; N9 = [c for c in CI if c not in E12]
def eq(T):
    T = T.copy(); R = unlg(T)
    for c, (l, b, a) in EQ.items(): j = AN.index(c); v = 10 ** (b * np.log10(R[:, j]) + a) if l else b * R[:, j] + a; T[:, j] = np.log(np.clip(v, .1, None)) if IL[j] else v
    return T
SM = {(k, n): S(X[(X.cycle == k) & (ADU if n == 'a' else ~ADU)], n) for k in X.cycle.unique() for n in 'ay'}
jA = AN.index('LBXSAL'); iA = cols.index('LBXSAL'); DALB = 1 / (B[iA] / RB['b'].mean())
I0 = SM['I', 'a']; Q = np.column_stack([np.ones(len(I0.w)), I0.f, I0.age]); W_ = np.sqrt(I0.w)[:, None]; SL = np.linalg.lstsq(Q * W_, I0.T[:, CI] * W_, rcond=None)[0][2] * 5
V1 = np.zeros(len(AN)); V1[jA] = DALB; V5 = np.zeros(len(AN)); V5[CI] = SL
def added(s, v): o = s.take(slice(None)); o.T = s.T + v; o.R = np.where(np.isfinite(o.T), unlg(o.T), np.nan); return o
SC = {'none': (0, 0), 'albumin, adults only': (V1, 0), 'albumin, both groups': (V1, V1), 'albumin, adolescents only': (0, V1), '21 analytes, adults only': (V5, 0)}
def study(sb, sa, yb, ya, C, hyb):
    r = {}; b0 = out(sb.T, sb, sb.sw()); wa = sa.sw(); Z = {}
    for sc, (va, vy) in (SC.items() if hyb else [('none', (0, 0))]):
        a_, y_ = added(sa, va) if np.ndim(va) else sa, added(ya, vy) if np.ndim(vy) else ya; o = {('as measured', '-'): a_.T}
        for gr, (p, q) in {'target group (adults)': (sb, a_), 'reference group (adolescents)': (yb, y_)}.items():
            for al in ALG: T = a_.T.copy(); T[:, C] = fit(al, p, q, C, None)(T[:, C]); o[al, gr] = T
        if hyb: T = eq(a_.T); T[:, N9] = fit('shift', yb, y_, N9, None)(T[:, N9]); o['equations + shift', 'reference group (adolescents)'] = T
        for k, T in o.items():
            z = out(T, a_, wa); Z[sc, k] = z
            for m, n in enumerate(('EN', 'GB')):
                r[('difference', sc, *k, n)] = z[m] - b0[m]
                if sc != 'none': r[('kept', sc, *k, n)] = z[m] - Z['none', k][m]
    if hyb:
        for sc, (va, vy) in SC.items():
            if np.ndim(va):
                z = out(sb.T + va, sb, sb.sw())
                for m, n in enumerate(('EN', 'GB')): r['kept', sc, 'benchmark', '-', n] = z[m] - b0[m]
    return r
PL = [('D', 'E'), ('E', 'F'), ('F', 'G'), ('G', 'H'), ('H', 'I'), ('I', 'J')]
def every(G):
    r = {('chemistry 2017', *k): v for k, v in study(G['I', 'a'], G['J', 'a'], G['I', 'y'], G['J', 'y'], CI, True).items()}
    r.update({('CBC 2012', *k): v for k, v in study(G['G', 'a'], G['H', 'a'], G['G', 'y'], G['H', 'y'], CB, False).items()})
    for p, q in PL:
        a, b, wa = G[q, 'a'], G[p, 'a'], G[q, 'a'].sw(); T = a.T.copy(); T[:, CBC_] = T[:, CBC_] + mu(b.T, b.sw())[CBC_] - mu(a.T, wa)[CBC_]   # CBC indices held at the earlier mean: chemistry only
        b0 = out(b.T, b, b.sw()); U = T.copy(); U[:, CI] = fit('shift', G[p, 'y'], G[q, 'y'], CI, None)(U[:, CI]); z, u = out(T, a, wa) - b0, out(U, a, wa) - b0
        for m, n in enumerate(('EN', 'GB')): r['boundary', p + q, 'none', 'chemistry only', 'as measured', n] = z[m]; r['boundary', p + q, 'none', 'chemistry only', 'shift, adolescents', n] = u[m]
    r.update(dose(G)); return r
CBC_ = CB
UA = (np.random.default_rng(23).random(200000) - .5) * UNIT['LBXSAL']
def dose(G):
    r = {}
    for sp in (0, 1):
        f = lambda s: added(s, np.column_stack([np.zeros((len(s.w), jA)), sp * UA[:len(s.w)], np.zeros((len(s.w), len(AN) - jA - 1))]))
        b, a, yb, ya = (f(G[k]) for k in (('I', 'a'), ('J', 'a'), ('I', 'y'), ('J', 'y'))); wa, wb = a.sw(), b.sw(); sh = fit('shift', yb, ya, CI, None)
        def cor(T, k):
            if k == 'shift': T = T.copy(); T[:, CI] = sh(T[:, CI])
            if k == 'equations + shift': T = eq(T); T[:, N9] = sh9(T[:, N9])
            return T
        sh9 = fit('shift', yb, ya, N9, None)
        for k, s, w in (('benchmark', b, wb), ('as measured', a, wa), ('shift', a, wa), ('equations + shift', a, wa)):
            z0 = out(cor(s.T, k), s, w)
            for m_ in (.5, 1, 2, 3):
                z = out(cor(s.T + m_ * V1, k), s, w) - z0
                for m, n in enumerate(('EN', 'GB')): r['dose', 'kept', f'{m_} y' + (', spread' if sp else ''), k, 'reference group (adolescents)' if 'shift' in k else '-', n] = z[m]
    return r
def one(seed):
    rng = np.random.default_rng(seed); G = {}
    for k in sorted({k for k, _ in SM if k != 'L' and k >= 'D'}):
        a, y = SM[k, 'a'], SM[k, 'y']; ia, iy = [], []
        for s in np.unique(a.st):
            ps = np.unique(a.p[a.st == s]); n = len(ps); m = {2: 4, 3: 3}[n]
            for p in rng.choice(ps, n - 1): ia += [np.flatnonzero((a.st == s) & (a.p == p))] * m; iy += [np.flatnonzero((y.st == s) & (y.p == p))] * m
        G[k, 'a'], G[k, 'y'] = a.take(np.concatenate(ia)), y.take(np.concatenate(iy))
    return every(G)
def size(a_):
    n, seed = a_; rng = np.random.default_rng(seed); y = {k: SM[k, 'y'] for k in 'IJ'}; a = SM['J', 'a']; q = {}
    for k in y: q[k] = y[k].take(rng.choice(len(y[k].w), min(n, len(y[k].w)), replace=False))
    if any(len(set(q[k].g)) < 4 for k in q): return n, np.nan, np.nan
    T = a.T.copy(); T[:, CI] = fit('shift', q['I'], q['J'], CI, None)(T[:, CI]); return (n, *(out(T, a, a.sw()) - FULLC))
Tf = SM['J', 'a'].T.copy(); Tf[:, CI] = fit('shift', SM['I', 'y'], SM['J', 'y'], CI, None)(Tf[:, CI]); FULLC = out(Tf, SM['J', 'a'], SM['J', 'a'].sw())
if __name__ == '__main__':
    r0 = every(SM); print(len(r0), {k: len(v.w) for k, v in SM.items() if k[0] in 'GHIJ'}, 'DALB', DALB)
    with get_context('spawn').Pool(NP) as P: BS = P.map(one, range(220000, 220000 + NB), chunksize=2); SZ = P.map(size, [(n, 10000 * n + i) for n in (25, 50, 100, 200, 400, 800) for i in range(max(NB, 4))], chunksize=20)
    rows = [dict(zip(['part', 'stat', 'added', 'algorithm', 'fitted_on', 'model'], k), value=v, **(dict(zip(('lo', 'hi'), np.percentile([b[k] for b in BS], [2.5, 97.5]))) if NB else {})) for k, v in r0.items()]
    pd.DataFrame(rows).to_csv(OUT + 'v22_t_factorial.csv', index=False)
    z = pd.DataFrame(SZ, columns=['n', 'EN', 'GB']).melt('n', var_name='model'); z.groupby(['n', 'model']).value.agg(sd='std', lo=lambda v: np.nanpercentile(v, 2.5), hi=lambda v: np.nanpercentile(v, 97.5), draws='count').reset_index().to_csv(OUT + 'v22_t_size.csv', index=False)
    print('done', NB)
