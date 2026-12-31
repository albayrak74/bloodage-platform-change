# G5 v22 (G): added-change test of part (B) (albumin, adults only) with albumin spread uniformly within its reporting unit (0.1 g/dL) in all groups and cycles, for all
# algorithms and both fitting groups. Tree models change only when a result crosses a split, so with results rounded to 0.1 g/dL their response to one fixed change depends
# on where the rounded values lie; the spread removes this. Added after parts (A)-(F) were known.   Same arguments as v22_reference_vs_target.py
import sys, numpy as np, pandas as pd
from multiprocessing import get_context
import v22_reference_vs_target as V
def sp(s): return V.added(s, np.column_stack([np.zeros((len(s.w), V.jA)), V.UA[:len(s.w)], np.zeros((len(s.w), len(V.AN) - V.jA - 1))]))
def ev(G):
    b, a, yb, y = (sp(G[k]) for k in (('I', 'a'), ('J', 'a'), ('I', 'y'), ('J', 'y'))); a1 = V.added(a, V.V1); wa, wb = a.sw(), b.sw(); C = V.CI; r = {}
    def put(k, T1, T0, s, w):
        z = V.out(T1, s, w) - V.out(T0, s, w)
        for m, n in enumerate(('EN', 'GB')): r[(*k, n)] = z[m]
    put(('benchmark', '-'), b.T + V.V1, b.T, b, wb); put(('as measured', '-'), a1.T, a.T, a, wa)
    for gr in ('target group (adults)', 'reference group (adolescents)'):
        for al in V.ALG:
            f = (V.fit(al, b, a1, C, None), V.fit(al, b, a, C, None)) if gr[0] == 't' else (V.fit(al, yb, y, C, None),) * 2; T = []
            for h, s in zip(f, (a1, a)): t = s.T.copy(); t[:, C] = h(t[:, C]); T.append(t)
            put((al, gr), *T, a, wa)
    h = V.fit('shift', yb, y, V.N9, None); T = []
    for s in (a1, a): t = V.eq(s.T); t[:, V.N9] = h(t[:, V.N9]); T.append(t)
    put(('equations + shift', 'reference group (adolescents)'), *T, a, wa); return r
def one(seed):  # same resampling scheme and seeds as part (A)
    rng = np.random.default_rng(seed); G = {}
    for k in sorted({k for k, _ in V.SM if k != 'L' and k >= 'D'}):
        a, y = V.SM[k, 'a'], V.SM[k, 'y']; ia, iy = [], []
        for s in np.unique(a.st):
            ps = np.unique(a.p[a.st == s]); n = len(ps); m = {2: 4, 3: 3}[n]
            for p in rng.choice(ps, n - 1): ia += [np.flatnonzero((a.st == s) & (a.p == p))] * m; iy += [np.flatnonzero((y.st == s) & (y.p == p))] * m
        if k in 'IJ': G[k, 'a'], G[k, 'y'] = a.take(np.concatenate(ia)), y.take(np.concatenate(iy))
    return ev(G)
if __name__ == '__main__':
    r0 = ev(V.SM)
    with get_context('spawn').Pool(V.NP) as P: B = P.map(one, range(220000, 220000 + V.NB), chunksize=2)
    D = pd.DataFrame([dict(zip(['algorithm', 'fitted_on', 'model'], k), value=v, **(dict(zip(('lo', 'hi'), np.percentile([b[k] for b in B], [2.5, 97.5]))) if B else {})) for k, v in r0.items()]); D.to_csv(V.OUT + 'v22_t_spread.csv', index=False); print(D.round(2).to_string())
