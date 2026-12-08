import pandas as pd, numpy as np
from sksurv.metrics import concordance_index_ipcw
from sksurv.util import Surv
S = pd.read_pickle('out/scores.pkl'); d = S[S.set == 'DER'].reset_index(drop=True); rng = np.random.default_rng(3)
def uno(dd, s): y = Surv.from_arrays(dd.dead.astype(bool).values, dd.fu_y.values); return concordance_index_ipcw(y, y, s, tau=10.0)[0]
sc = {'Chronological age': d.RIDAGEYR.values, 'Age and sex (Cox)': d.oof_agesex.values, 'KDM, 8 markers': d.oof_kdm.values, 'Linear Cox, 8 PhenoAge markers': d.oof_p8lin.values,
      'Elastic-net Cox, 36 markers (BloodAge-EN)': d.oof_en.values, 'Gradient-boosted Cox, 36 markers': d.oof_gb.values}
bt = {k: [] for k in sc}
for b in range(150):
    i = rng.integers(0, len(d), len(d)); db = d.iloc[i]
    for k, s in sc.items(): bt[k].append(uno(db, s[i]))
out = pd.DataFrame([dict(measure=k, uno=uno(d, s), lo=np.percentile(bt[k], 2.5), hi=np.percentile(bt[k], 97.5),
                         dlo=np.percentile(np.array(bt['Elastic-net Cox, 36 markers (BloodAge-EN)']) - np.array(bt[k]), 2.5),
                         dhi=np.percentile(np.array(bt['Elastic-net Cox, 36 markers (BloodAge-EN)']) - np.array(bt[k]), 97.5)) for k, s in sc.items()])
out.to_csv('out/t_uno_der.csv', index=False); print(out.round(3))
