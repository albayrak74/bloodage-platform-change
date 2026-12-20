# G5 v17: does the 2017 shift persist in an independent later sample?
# August 2021-August 2023 (L; Roche cobas 8000) is a separate sample measured four years after the 2017 change; 2017-March 2020 (P) contains
# the 2017-2018 participants and is shown only for completeness. For L we report (i) the measures as measured, (ii) after converting the bridged
# chemistry analytes back to the cobas 6000 scale with the inverse of the NCHS 2021 forward equations, and (iii) after additionally converting
# to the Beckman scale with the NCHS 2017 bridging equations (and the published mean differences for the nine non-bridged analytes).
# Classification: biological minus chronological age > 5 years above the survey-weighted 2005-2010 median (as in v14_consequences.py).
# Means are survey-weighted and standardised for age and sex to the 1999-2018 sample; adults aged 20-79 years.
# A segmented model of unweighted standardised cycle means (as in Table 3) adds 2021-2023 as a second post-change point.
# Intervals: 500 rescaled bootstrap resamples of primary sampling units within strata and file (rw.py); across-cycle t intervals for the
# segmented model. Run: python v17_persistence.py 500
import sys, io, contextlib, warnings, json; warnings.filterwarnings('ignore')
NBOOT = int(sys.argv[1]) if len(sys.argv) > 1 else 500
sys.argv = ['v13_measures.py', '1']
with contextlib.redirect_stdout(io.StringIO()): exec(open('v13_measures.py').read())
rng = np.random.default_rng(1717)
MS = ['EN', 'PA', 'KDM']
D = A[(A.RIDAGEYR < 80)].reset_index(drop=True).copy()
def inv_fwd(d):
    d = d.copy()
    for c, (a, b) in FWD.items(): d[c] = (d[c] - a) / b
    return d
L = D[D.cycle == 'L']
VER = {'L6000': measures(inv_fwd(L)), 'Lbeck': measures(bridge(inv_fwd(L))), 'Lbeckpct': measures(pct(bridge(inv_fwd(L)))),
       'Ldirect': measures(pct(bridge(L)))}   # 2017 conversion only, treating cobas 8000 as cobas 6000 (the 2021 forward equations did not reproduce the observed change)
J = D[D.cycle == 'J']; VERJ = {'Jbeck': measures(bridge(J)), 'Jbeckpct': measures(pct(bridge(J)))}
for v, M in {**VER, **VERJ}.items():
    for m in MS + ['EN_BIO', 'PA_BIO', 'KDM_BIO']:
        D['%s_%s' % (v, m)] = np.nan; D.loc[M.index, '%s_%s' % (v, m)] = M[m].values
def wmed(x, w):
    o = np.argsort(x); c = np.cumsum(w[o]); return x[o][np.searchsorted(c, c[-1] / 2)]
R0 = D[D.cycle.isin(list('DEF'))]; CUT = {m: wmed(R0['m_' + m].values, R0.w.values) for m in MS}
T0 = D[D.cycle.isin(CYC)]; T = T0.groupby(['female', 'agegrp'], observed=True).size() / len(T0)
D['cell'] = D.female.astype(str) + '_' + D.agegrp.astype(str); TW = {f'{f}_{a}': v for (f, a), v in T.items() if v > 0}
def smean(v, w, cell):
    num = pd.Series(v * w).groupby(cell).sum(); den = pd.Series(w).groupby(cell).sum(); r = num / den; t = pd.Series(TW).reindex(r.index); return float((r * t).sum() / t.sum())
SETS = [('2015-16', 'I', 'm'), ('2017-18', 'J', 'm'), ('2017-18, Beckman scale', 'J', 'Jbeck'), ('2017-18, Beckman scale + published differences', 'J', 'Jbeckpct'),
        ('2017-Mar 2020', 'P', 'm'), ('2021-23', 'L', 'm'), ('2021-23, cobas 6000 scale', 'L', 'L6000'), ('2021-23, Beckman scale', 'L', 'Lbeck'),
        ('2021-23, Beckman scale + published differences', 'L', 'Lbeckpct'),
        ('2021-23, 2017 conversion only (bridging + published differences)', 'L', 'Ldirect')]
def allstats(D):
    r = {}; G = {k: g for k, g in D.groupby('cycle')}
    for lab, k, v in SETS:
        g = G[k]; cell = g.cell.values; w = g.w.values
        for m in MS:
            y = g[('m_' + m) if v == 'm' else f'{v}_{m}'].values
            r[('mean', m, lab)] = smean(y, w, cell); r[('older5', m, lab)] = 100 * smean((y > CUT[m] + 5) * 1.0, w, cell)
    for m in MS:
        for st in ('mean', 'older5'):
            for lab in ['2021-23', '2021-23, cobas 6000 scale', '2021-23, Beckman scale', '2021-23, Beckman scale + published differences', '2021-23, 2017 conversion only (bridging + published differences)', '2017-18', '2017-18, Beckman scale', '2017-18, Beckman scale + published differences']:
                r[(st + ' change from 2015-16', m, lab)] = r[(st, m, lab)] - r[(st, m, '2015-16')]
    return r
r0 = allstats(D)
idx = {k: {key: ix.values for key, ix in g.groupby(['SDMVSTRA', 'SDMVPSU']).groups.items()} for k, g in D.groupby('cycle') if k in 'IJPL'}
BS = []
for i in range(NBOOT):
    sel = []
    for k, grp in idx.items():
        st = {}
        for s, p in grp: st.setdefault(s, []).append(p)
        for s, ps in st.items():
            for p in rw_pick(rng, list(ps)): sel.append(grp[(s, p)])
    BS.append(allstats(D.iloc[np.concatenate(sel)].reset_index(drop=True)))
rows = [dict(stat=k[0], measure=k[1], data=k[2], value=v, lo=np.percentile([b[k] for b in BS], 2.5), hi=np.percentile([b[k] for b in BS], 97.5)) for k, v in r0.items()]
# segmented model on unweighted standardised cycle means (Table 3 estimator), with 2021-23 added as a second post-change point
Dm, Wm = prep(A, True)
Lx = Dm[Dm.cycle == 'L']; m6 = measures(inv_fwd(Lx))
Dm6 = Dm.copy()
for c in SV: Dm6.loc[Lx.index, 'm_' + c] = m6[c].values
for lab, DD in [('2021-23 as measured', Dm), ('2021-23 on cobas 6000 scale', Dm6)]:
    M = cmeans(DD, Wm, ['m_' + c for c in SV]); M.columns = SV
    for c in ['EN_BIO', 'PA_BIO', 'KDM_BIO', 'EN', 'PA', 'KDM']:
        for cyc, post, name in [(list('EFGHIJ'), ['J'], 'step, 2007-08 to 2017-18 (Table 3)'), (list('EFGHIJ') + ['L'], ['J', 'L'], 'step, 2007-08 to 2017-18 and 2021-23')]:
            e, lo, hi = seg(M[c], cyc, post); rows.append(dict(stat=name, measure=c, data=lab, value=e, lo=lo, hi=hi))
R = pd.DataFrame(rows); R.to_csv('out/v17_t_persistence.csv', index=False)
json.dump({'cut': CUT, 'n': D.cycle.value_counts().to_dict(), 'NB': NBOOT}, open('out/v17_persistence_info.json', 'w'), default=float, indent=1)
print(R.round(2).to_string())
