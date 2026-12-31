# G5 v23: change of all 21 analytes in the adults (part (B), last scenario) with EVERY chemistry analyte spread uniformly within its reporting unit in all groups and both cycles.
# Added after an internal review of the draft; answers whether the small change kept by the tree model in that scenario comes from rounding.  Same arguments as v22_reference_vs_target.py
import sys, numpy as np, pandas as pd
from multiprocessing import get_context
import v22_reference_vs_target as V, v22_spread as W
RN = np.random.default_rng(24).random((60000, 21)) - .5
UN = np.array([V.UNIT[c] for c in V.CHEM])
def sp(s):
    o = s.take(slice(None)); R = s.R.copy(); R[:, V.CI] = R[:, V.CI] + RN[:len(s.w)] * UN; o.R = R; o.T = V.lg(R); return o
W.sp = sp; V0 = V.V1.copy()
def ev(G):
    r = {}
    for n, v in (('albumin', V0), ('21 analytes', V.V5)): V.V1 = v; r.update({(n, *k): x for k, x in W.ev(G).items()})
    return r
def one(seed):
    E = W.ev; hold = {}
    def cap(G): hold['r'] = G; return None
    W.ev = cap; W.one(seed); W.ev = E; return ev(hold['r'])
if __name__ == '__main__':
    r0 = ev(V.SM)
    with get_context('spawn').Pool(V.NP) as P: B = P.map(one, range(220000, 220000 + V.NB), chunksize=2)
    D = pd.DataFrame([dict(zip(['added', 'algorithm', 'fitted_on', 'model'], k), value=v, **(dict(zip(('lo', 'hi'), np.percentile([b[k] for b in B], [2.5, 97.5]))) if B else {})) for k, v in r0.items()]); D.to_csv(V.OUT + 'v23_t_spread21.csv', index=False); print(D.round(3).to_string())
