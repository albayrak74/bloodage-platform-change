# G5 v22, second set of analyses (31 December 2026). Design written after the results of v22_reference_vs_target.py were known; exploratory.
#  (H) Clinical reading, adults of 2017-18: predicted 10-year mortality of BloodAge-EN (share at or above 5, 10 and 20%; ratio to the corrected value in the same
#      person) and observed/expected deaths at 2 years, after every algorithm x fitting group. The gradient-boosted model has no stored baseline, so its
#      baseline is set to O/E = 1 in 2013-14, before the change. O/E uses all adults >=20 y, as in the earlier versions; shares use 20-79 y.
#  (I) Replication in the independent sample of 2021-23: algorithms fitted between 2015-16 and 2021-23, on adults or adolescents.
#  (J) Check of the assumption that adolescents and adults shift alike: residual of the adults after subtraction of the adolescent steps at all eight earlier
#      boundaries, where a correct method leaves zero. Variance beyond sampling error (tau^2 = mean(residual^2 - se^2), not below 0) is added to the interval of 2017-18 and 2021-23.
#  (K) Added known change with ALL 21 analytes spread uniformly within their reporting units, all scenarios (replaces the spread of albumin alone).
#  (L) Size of the reference group with full sampling error: n persons drawn with replacement, (i) independent persons, (ii) with the clusters of the survey.
#  python3 v22_extended.py <data.csv.gz> <model folder with v22_mortality.csv.gz> <output folder> <resamples> <processes>
import sys, time, numpy as np, pandas as pd
from multiprocessing import get_context
import v22_reference_vs_target as V
from v22_reference_vs_target import SM, S, CI, CB, N9, AN, CHEM, ALG, UNIT, IL, M, B, MU, IX, RB, GB, FN, JIT, unlg, lg, fit, eq, out, mu, en, gb, added
import xgboost as xgb
TG, RG = 'target group (adults)', 'reference group (adolescents)'
MO = pd.read_csv(V.MOD + 'v22_mortality.csv.gz').set_index('SEQN')
F_ = V.FULL[(V.FULL.age >= 20) & V.FULL.cycle.isin(['H', 'J'])].copy(); MED = V.der.groupby('female')[AN].median()
for s in (0, 1): F_.loc[F_.female == s, AN] = F_.loc[F_.female == s, AN].fillna(MED.loc[s])
F_['g'] = 0; FS = {}
for k in 'HJ':
    d = F_[F_.cycle == k]; o = S(d, 'a'); o.t = MO.fu_m.reindex(d.SEQN).values / 12; o.e = MO.dead.reindex(d.SEQN).values; FS[k] = o
def lpen(T, a, f): Z = np.column_stack([a if c == 'RIDAGEYR' else f if c == 'female' else T[:, c] for c in IX]); return (Z - MU) @ B
def lpgb(T, a, f): return gb(T, a, f) * RB['b'][f] + a * RB['b'][f]
def km(t, e, w, tau=2.):
    u = np.unique(t[(e == 1) & (t <= tau)]); s = 1.
    for x in u: s *= 1 - w[(t == x) & (e == 1)].sum() / w[t >= x].sum()
    return 1 - s
def base_gb(h, w):  # baseline cumulative hazard at 2 years with O/E = 1 in 2013-14
    x = np.exp(lpgb(h.T, h.age, h.f)); ob = km(h.t, h.e, w); lo, hi = 1e-8, 1.
    for _ in range(80):
        m = (lo * hi) ** .5
        if np.average(1 - np.exp(-m * x), weights=w) < ob: lo = m
        else: hi = m
    return m
def variants(b, a, yb, ya, C, T0):  # corrected versions of the analyte matrix T0
    o = {('as measured', '-'): T0}
    for gr, (p, q) in ((TG, (b, a)), (RG, (yb, ya))):
        for al in ALG: T = T0.copy(); T[:, C] = fit(al, p, q, C, None)(T[:, C]); o[al, gr] = T
    T = eq(T0); T[:, N9] = fit('shift', yb, ya, N9, None)(T[:, N9]); o['equations + shift', RG] = T; return o
def spread(s, seed=0):
    U = np.zeros((len(s.w), len(AN)))
    r = np.random.default_rng(1000 + seed)
    for c in CI: U[:, c] = (r.random(len(s.w)) - .5) * UNIT[AN[c]]
    o = s.take(slice(None)); o.R = s.R + U; o.T = lg(o.R); return o
SPR = {(k, n): spread(SM[k, n], i) for i, (k, n) in enumerate([('I', 'a'), ('J', 'a'), ('I', 'y'), ('J', 'y')])}
PL = ['AB', 'BC', 'CD', 'DE', 'EF', 'FG', 'GH', 'HI', 'IJ', 'IL']; TH = (.05, .10, .20)
def every(G, SP, FH, FJ):
    r = {}; b, a, yb, ya = G['I', 'a'], G['J', 'a'], G['I', 'y'], G['J', 'y']; wa, wb = a.sw(), b.sw(); H10, H2 = M['H0']['10'], M['H0']['2']
    risk = lambda T, s, h=H10: 1 - np.exp(-h * np.exp(lpen(T, s.age, s.f))); vs = variants(b, a, yb, ya, CI, a.T); r0 = risk(b.T, b); ref = risk(vs['equations + shift', RG], a)
    for t in TH: r['clinical', f'share >= {t:.0%}, 2015-16', '-', '-', 'EN'] = 100 * wb @ (r0 >= t)
    for k, T in vs.items():
        x = risk(T, a)
        for t in TH: r[('clinical', f'share >= {t:.0%}, difference', *k, 'EN')] = 100 * (wa @ (x >= t) - wb @ (r0 >= t))
    x = risk(a.T, a); r['clinical', 'risk ratio as measured/corrected, mean of logs', '-', '-', 'EN'] = np.exp(wa @ np.log(x / ref))
    for t in TH: r['clinical', f'moved below {t:.0%} by correction', '-', '-', 'EN'] = 100 * wa @ ((x >= t) & (ref < t)); r['clinical', f'moved above {t:.0%} by correction', '-', '-', 'EN'] = 100 * wa @ ((x < t) & (ref >= t))
    h2 = base_gb(FH, FH.w); ob = km(FJ.t, FJ.e, FJ.w)
    for k, T in variants(b, a, yb, ya, CI, FJ.T).items():
        r[('clinical', 'O/E 2 years', *k, 'EN')] = ob / np.average(risk(T, FJ, H2), weights=FJ.w); r[('clinical', 'O/E 2 years', *k, 'GB')] = ob / np.average(1 - np.exp(-h2 * np.exp(lpgb(T, FJ.age, FJ.f))), weights=FJ.w)
    keep = V.SC; V.SC = {k: keep[k] for k in ('none', 'albumin, adults only')}
    for k, v in V.study(b, G['L', 'a'], yb, G['L', 'y'], CI, True).items():
        if k[0] == 'difference' and k[1] == 'none': r[('2021-23', 'difference', *k[2:])] = v
    V.SC = keep
    for p, q in PL:
        u, z, wz = G[p, 'a'], G[q, 'a'], G[q, 'a'].sw(); T = z.T.copy(); T[:, CB] += mu(u.T, u.sw())[CB] - mu(z.T, wz)[CB]; o0 = out(u.T, u, u.sw()); W = T.copy(); W[:, CI] = fit('shift', G[p, 'y'], G[q, 'y'], CI, None)(W[:, CI])
        for l, X_ in (('as measured', T), ('corrected', W)):
            y = out(X_, z, wz) - o0
            for m, n in enumerate(('EN', 'GB')): r['boundary', p + q, l, '-', n] = y[m]
    for k, v in V.study(SP['I', 'a'], SP['J', 'a'], SP['I', 'y'], SP['J', 'y'], CI, True).items():
        if k[0] == 'kept': r[('kept', *k[1:])] = v
    return r
def psu(s): return {(x, p): np.flatnonzero((s.st == x) & (s.p == p)) for x in np.unique(s.st) for p in np.unique(s.p[s.st == x])}
def tk(s, ix):
    o = s.take(ix)
    for c in ('t', 'e'):
        if hasattr(s, c): setattr(o, c, getattr(s, c)[ix])
    return o
FULLC = V.FULLC
def size(rng, IY):
    o = {}; a = SM['J', 'a']
    for n in (50, 100, 200, 400, 1000):
        for lab in ('independent', 'clustered'):
            q = {}
            for k in 'IJ': y = SM[k, 'y']; pool = IY[k] if lab == 'clustered' else np.arange(len(y.w)); q[k] = y.take(rng.choice(pool, n))
            if any(len(set(q[k].g)) < 4 for k in q): o[n, lab] = (np.nan, np.nan); continue
            T = a.T.copy(); T[:, CI] = fit('shift', q['I'], q['J'], CI, None)(T[:, CI]); o[n, lab] = tuple(out(T, a, a.sw()) - FULLC)
    return o
P_ = {k: psu(v) for k, v in SM.items()}; PF = {k: psu(v) for k, v in FS.items()}
def one(seed):
    rng = np.random.default_rng(seed); G, SP, FF, IY = {}, {}, {}, {}
    for k in 'ABCDEFGHIJL':
        ia, iy, jf = [], [], []; a = SM[k, 'a']; e = np.array([], int)
        for s in np.unique(a.st):
            ps = np.unique(a.p[a.st == s]); m = {2: 4, 3: 3}[len(ps)]
            for p in rng.choice(ps, len(ps) - 1):
                ia += [P_[k, 'a'].get((s, p), e)] * m; iy += [P_[k, 'y'].get((s, p), e)] * m
                if k in FS: jf += [PF[k].get((s, p), e)] * m
        ia, iy = np.concatenate(ia), np.concatenate(iy); IY[k] = iy; G[k, 'a'], G[k, 'y'] = a.take(ia), SM[k, 'y'].take(iy)
        if k in 'IJ': SP[k, 'a'], SP[k, 'y'] = SPR[k, 'a'].take(ia), SPR[k, 'y'].take(iy)
        if k in FS: FF[k] = tk(FS[k], np.concatenate(jf))
    return every(G, SP, FF['H'], FF['J']), size(rng, IY)
def main():
    t0 = time.time(); r0 = every(SM, SPR, FS['H'], FS['J']); print('point', round(time.time() - t0, 1), 's; deaths within 2 years', int(((FS['J'].e == 1) & (FS['J'].t <= 2)).sum()), flush=True); BS = []; SZ = []
    if V.NB:
        with get_context('spawn').Pool(V.NP) as P:
            for i, (b, z) in enumerate(P.imap(one, range(330000, 330000 + V.NB), chunksize=1)):
                BS.append(b); SZ.append(z)
                if i % 50 == 49: print(i + 1, round(time.time() - t0), 's', flush=True)
    D = pd.DataFrame([dict(zip(['part', 'stat', 'algorithm', 'fitted_on', 'model'], k), value=v, **(dict(lo=np.percentile([b[k] for b in BS], 2.5), hi=np.percentile([b[k] for b in BS], 97.5), se=np.std([b[k] for b in BS], ddof=1)) if BS else {})) for k, v in r0.items()]); D.to_csv(V.OUT + 'v22_t_extended.csv', index=False)
    if BS:
        rows = []
        for m in ('EN', 'GB'):
            q = D[(D.part == 'boundary') & (D.algorithm == 'corrected') & (D.model == m)].set_index('stat')
            for lab, use in (('eight earlier boundaries', PL[:8]), ('five boundaries from 2005-06', PL[3:8])):
                e = q.loc[use]; tau2 = max(0., float((e.value ** 2 - e.se ** 2).mean()))
                for k in ('IJ', 'IL'): v, s = q.loc[k, ['value', 'se']]; rows.append(dict(model=m, boundaries=lab, change=k, rms=float((e.value ** 2).mean() ** .5), mean_residual=e.value.mean(), tau=tau2 ** .5, value=v, se=s, lo=v - 1.96 * (s * s + tau2) ** .5, hi=v + 1.96 * (s * s + tau2) ** .5))
        pd.DataFrame(rows).to_csv(V.OUT + 'v22_t_transfer.csv', index=False)
        pd.DataFrame([dict(n=n, sampling=l, model=m, sd=np.nanstd([z[n, l][j] for z in SZ], ddof=1), lo=np.nanpercentile([z[n, l][j] for z in SZ], 2.5), hi=np.nanpercentile([z[n, l][j] for z in SZ], 97.5)) for n, l in SZ[0] for j, m in enumerate(('EN', 'GB'))]).to_csv(V.OUT + 'v22_t_size2.csv', index=False)
    print('done', V.NB, round(time.time() - t0))
if __name__ == '__main__': main()
