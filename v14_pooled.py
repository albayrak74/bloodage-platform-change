# G5 v14, part A4: the definition used in pooled NHANES papers. Biological age is regressed on chronological age in the pooled 1999-2018 sample
# and a positive residual is labelled "accelerated ageing". Share labelled accelerated per cycle, and the odds ratio of the label for 2017-18 vs 2015-16.
import sys, io, contextlib, warnings; warnings.filterwarnings('ignore')
sys.argv = ['v13_measures.py', '1']
with contextlib.redirect_stdout(io.StringIO()): exec(open('v13_measures.py').read())
rng = np.random.default_rng(41); D = A[A.cycle.isin(CYC) & (A.RIDAGEYR < 80)].reset_index(drop=True).copy()
D['cell'] = D.female.astype(str) + '_' + D.agegrp.astype(str); T = D.cell.value_counts(normalize=True)
def smean(v, w, cell):
    r = pd.Series(v * w).groupby(cell).sum() / pd.Series(w).groupby(cell).sum(); t = T.reindex(r.index); return float((r * t).sum() / t.sum())
def run(D):
    o = {}
    for m in ('EN', 'PA', 'KDM', 'PAfull'):
        d = D[D['m_' + m].notna()]; age = d.RIDAGEYR.values; X = np.column_stack([np.ones(len(d)), age]); y = d['m_' + m].values + age
        res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]; acc = (res > 0) * 1.0
        for k in CYC:
            q = (d.cycle == k).values
            if q.any(): o[(m, YEAR[k])] = 100 * smean(acc[q], d.w.values[q], d.cell.values[q])
        o[(m, '2017-18 minus 2015-16')] = o[(m, '2017-18')] - o[(m, '2015-16')]
        if m != 'PAfull': o[(m, '2013-14 minus 2011-12')] = o[(m, '2013-14')] - o[(m, '2011-12')]
    return o
r0 = run(D); idx = {k: {key: ix.values for key, ix in g.groupby(['SDMVSTRA', 'SDMVPSU']).groups.items()} for k, g in D.groupby('cycle')}; BS = []
for i in range(500):
    sel = []
    for k, grp in idx.items():
        st = {}
        for s, p in grp: st.setdefault(s, []).append(p)
        for s, ps in st.items():
            for p in rw_pick(rng, list(ps)): sel.append(grp[(s, p)])
    BS.append(run(D.iloc[np.concatenate(sel)].reset_index(drop=True)))
R = pd.DataFrame([dict(measure=k[0], period=k[1], pct_accelerated=v, lo=np.percentile([b[k] for b in BS], 2.5), hi=np.percentile([b[k] for b in BS], 97.5)) for k, v in r0.items()])
R.to_csv('out/v14_t_pooled_residual.csv', index=False); print(R.round(1).to_string())
