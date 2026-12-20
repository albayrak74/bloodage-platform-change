# G5 v13: design-based (PSU-within-stratum) bootstrap intervals for the BloodAge-EN observed/expected ratios at 2 years
# in 2015-16 and 2017-18, without and with the outcome-free corrections (bridging; bridging + NCHS mean differences).
import pandas as pd, numpy as np, json, warnings, sys
from v5_core import *
from rw import rw_pick
warnings.filterwarnings('ignore'); rng = np.random.default_rng(2017)
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
import importlib.util
A = build_all(); V = A[A.cycle.isin(['H', 'I', 'J'])].copy()
from v13_helpers import bridge, pct
def r2(d): return 1 - np.exp(-H0[2.0] * np.exp(lp_en(d).values))
SC = {'none': V, 'bridged': pd.concat([V[V.cycle != 'J'], bridge(V[V.cycle == 'J'])]), 'bridged+pct': pd.concat([V[V.cycle != 'J'], pct(bridge(V[V.cycle == 'J']))])}
def oe(d, r): w = d.w.values; return km(d.fu_y.values, d.dead.values, 2.0, w) / np.average(r, weights=w)
rows = []
for name, d in SC.items():
    for k in ('I', 'J'):
        g = d[d.cycle == k].reset_index(drop=True); r = r2(g); est = oe(g, r); bs = []
        grp = {key: idx.values for key, idx in g.groupby(['SDMVSTRA', 'SDMVPSU']).groups.items()}; strata = g.groupby('SDMVSTRA').SDMVPSU.unique()
        for _ in range(NB):
            ix = np.concatenate([grp[(s, p)] for s, ps in strata.items() for p in rw_pick(rng, list(ps))])
            bs.append(oe(g.iloc[ix], r[ix]))
        rows.append(dict(scenario=name, cycle=k, n=len(g), deaths_2y=int(((g.dead == 1) & (g.fu_y <= 2)).sum()), OE=est, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
R = pd.DataFrame(rows); R.to_csv('out/v13_t_oe_psu.csv', index=False); print(R.round(3).to_string())
