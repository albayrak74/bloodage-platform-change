# G5 v14, part A: what the documented laboratory changes do to conclusions drawn from biological age (participants 20-79 years).
#  A1 share of adults classified as "biologically older" (gap above the survey-weighted 2005-2010 median gap + 0 / + 5 years)
#  A2 apparent time trend 2005-2018 in mean gap, without and with level shifts at the documented changes
#  A3 differences in gap between exposure groups (smoking, obesity, diabetes) before and after the 2017 change
# Survey-weighted; intervals from 500 resamples of primary sampling units within strata and cycle.
import sys, io, contextlib, warnings; warnings.filterwarnings('ignore')
sys.argv = ['v13_measures.py', '1']
with contextlib.redirect_stdout(io.StringIO()): exec(open('v13_measures.py').read())
NB = 500; rng = np.random.default_rng(1414)
MS = ['EN', 'PA', 'KDM']
D = A[A.cycle.isin(CYC) & (A.RIDAGEYR < 80)].reset_index(drop=True).copy()
p7 = pd.read_pickle('out/p7.pkl')[['SEQN', 'diabetes']].rename(columns={'diabetes': 'diab2'}); D = D.merge(p7, on='SEQN', how='left')
assert D.SEQN.is_unique
# bridged version of 2017-18
Jb = D[D.cycle == 'J']; mb = measures(bridge(Jb)); mp = measures(pct(bridge(Jb)))
for m in MS:
    D['b_' + m] = D['m_' + m]; D.loc[Jb.index, 'b_' + m] = mb[m].values
    D['p_' + m] = D['m_' + m]; D.loc[Jb.index, 'p_' + m] = mp[m].values
D['old'] = np.where(D.RIDAGEYR >= 60, 1, 0)
def wmed(x, w):
    o = np.argsort(x); c = np.cumsum(w[o]); return x[o][np.searchsorted(c, c[-1] / 2)]
R0 = D[D.cycle.isin(list('DEF'))]; CUT = {m: wmed(R0['m_' + m].values, R0.w.values) for m in MS}
T = D.groupby(['female', 'agegrp'], observed=True).size() / len(D); D['cell'] = D.female.astype(str) + '_' + D.agegrp.astype(str)
TW = {f'{f}_{a}': v for (f, a), v in T.items() if v > 0}
def smean(v, w, cell):   # survey-weighted, age-sex-standardised mean
    num = pd.Series(v * w).groupby(cell).sum(); den = pd.Series(w).groupby(cell).sum(); r = num / den; t = pd.Series(TW).reindex(r.index); return float((r * t).sum() / t.sum())
C2 = list('DEFGHIJ'); X0 = np.array([MID[k] for k in C2], float); X0 = (X0 - X0.mean()) / 10
Xn = np.column_stack([np.ones(7), X0]); Xj = np.column_stack([np.ones(7), X0, [k in 'HIJ' for k in C2], [k == 'J' for k in C2]]).astype(float)
def wls_beta(g, y, x):
    ok = g[x].notna().values; g = g[ok]; a = g.RIDAGEYR.values; Z = np.column_stack([np.ones(len(g)), g[x].values, a, a ** 2, g.female.values]).astype(float); w = g.w.values
    return np.linalg.lstsq(Z * np.sqrt(w)[:, None], g[y].values * np.sqrt(w), rcond=None)[0][1]
D['cursmoke'] = np.where(D.smoke.isna(), np.nan, (D.smoke == 2) * 1.0); D['obese'] = np.where(D.BMXBMI.isna(), np.nan, (D.BMXBMI >= 30) * 1.0); D['diabetes_'] = D.diab2
def allstats(D):
    r = {}
    G = {k: g for k, g in D.groupby('cycle')}
    for m in MS:
        for v in ('m', 'b', 'p'):
            c = v + '_' + m; mn = {}
            for k, g in G.items():
                if v != 'm' and k != 'J': 
                    if v in 'bp' and k in C2: mn[k] = r[('mean', m, 'm', k)]
                    continue
                cell = g.cell.values; w = g.w.values; y = g[c].values
                mn[k] = r[('mean', m, v, k)] = smean(y, w, cell)
                for t in (0, 5): r[(f'older{t}', m, v, k)] = 100 * smean((y > CUT[m] + t) * 1.0, w, cell)
            y = np.array([mn[k] for k in C2])
            r[('trend_naive', m, v, '2005-2018')] = np.linalg.lstsq(Xn, y, rcond=None)[0][1]
            r[('trend_joint', m, v, '2005-2018')] = np.linalg.lstsq(Xj, y, rcond=None)[0][1]
        for x in ('cursmoke', 'obese', 'diabetes_'):
            for k in ('H', 'I', 'J'): r[(f'diff_{x}', m, 'm', k)] = wls_beta(G[k], 'm_' + m, x)
            r[(f'diff_{x}', m, 'm', 'I+J pooled')] = wls_beta(pd.concat([G['I'], G['J']]), 'm_' + m, x)
    return r
r0 = allstats(D)
idx = {k: {key: ix.values for key, ix in g.groupby(['SDMVSTRA', 'SDMVPSU']).groups.items()} for k, g in D.groupby('cycle')}
BS = []
for i in range(NB):
    sel = []
    for k, grp in idx.items():
        st = {}
        for s, p in grp: st.setdefault(s, []).append(p)
        for s, ps in st.items():
            for p in rw_pick(rng, list(ps)): sel.append(grp[(s, p)])
    BS.append(allstats(D.iloc[np.concatenate(sel)].reset_index(drop=True)))
rows = [dict(stat=k[0], measure=k[1], data={'m': 'as measured', 'b': 'bridged', 'p': 'bridged + published differences'}[k[2]], period=YEAR.get(k[3], k[3]), value=v,
             lo=np.percentile([b[k] for b in BS], 2.5), hi=np.percentile([b[k] for b in BS], 97.5)) for k, v in r0.items()]
# differences between adjacent cycles
for m in MS:
    for st in ('older0', 'older5', 'mean'):
        for a, b_, v in [('I', 'J', 'm'), ('I', 'J', 'b'), ('I', 'J', 'p'), ('G', 'H', 'm'), ('H', 'I', 'm'), ('F', 'G', 'm'), ('E', 'F', 'm'), ('D', 'E', 'm')]:
            f = lambda q: q[(st, m, v, b_)] - q[(st, m, 'm', a)]
            z = [f(b) for b in BS]; rows.append(dict(stat='change_' + st, measure=m, data={'m': 'as measured', 'b': 'bridged', 'p': 'bridged + published differences'}[v], period=f'{YEAR[a]} to {YEAR[b_]}', value=f(r0), lo=np.percentile(z, 2.5), hi=np.percentile(z, 97.5)))
R = pd.DataFrame(rows); R.to_csv('out/v14_t_consequences.csv', index=False); json.dump({'cut': CUT, 'n': len(D), 'NB': NB}, open('out/v14_consequences_info.json', 'w'), default=float)
pd.set_option('display.width', 200); pd.set_option('display.max_rows', 500)
print(CUT, len(D)); print(R[R.stat.str.contains('change|trend|diff')].round(2).to_string()); print(R[R.stat.str.startswith('older')&(R.data=='as measured')].round(1).to_string())
