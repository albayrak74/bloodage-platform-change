# G5 v18: corrections for chemistry results from 2017 onward, tested in adults aged 20-79 years.
#  C1 NCHS 2017 equations (12 analytes); C2 C1 + published mean differences (9 analytes);
#  C3 adolescent steps 2015-16 -> 2017-18 subtracted for all 21 analytes (model scale: difference, or ratio for log-scaled analytes);
#  C4 C1 for the 12 analytes, adolescent steps for the other nine.
# Outcomes vs 2015-16: standardised weighted mean of biological minus chronological age and share > 5 years above the 2005-2010 median, in 2017-18 and in
# 2021-23, which took no part in deriving the steps; 2-year O/E of BloodAge-EN in 2017-18. The adolescent steps are re-estimated in every resample.
import sys, io, contextlib
NB2 = int(sys.argv[1]) if len(sys.argv) > 1 else 500
sys.argv = ['x', '0']
src = open('v18_adolescent.py').read().split('r0, MU = allst(YT, AT)')[0]
exec(src)
IY = {(k, s, p): ix.values for (k, s, p), ix in Y.groupby(['cycle', 'SDMVSTRA', 'SDMVPSU']).groups.items()}
D = AD.copy(); MS = ['EN', 'PA', 'KDM']
def meas3(d):  # as measures(), without homeostatic dysregulation (speed)
    age = d.RIDAGEYR.values; return {'EN': ba(lp_en(d).values, d.female.values) - age, 'PA': pheno(d) - age, 'KDM': kdm(d) - age}
def wmed(x, w):
    o = np.argsort(x); c = np.cumsum(w[o]); return x[o][np.searchsorted(c, c[-1] / 2)]
R0 = D[D.cycle.isin(list('DEF'))]; CUT = {m: wmed(R0['m_' + m].values, R0.w.values) for m in MS}
TW = WA.rename(lambda x: x)
def smean(v, w, d):
    g = pd.DataFrame({'n': v * w, 'd': w, 'f': d.female.values, 'a': d.agegrp.values}).groupby(['f', 'a']).sum(); r = g.n / g.d
    t = WA.reindex(r.index); return float((r * t).sum() / t.sum())
def ystep(yt):
    M = cm(yt[yt.cycle.isin(['I', 'J'])], WY, BIO); return M.loc['J'] - M.loc['I']
def ycorr(d, s, cols):
    d = d.copy()
    for c in cols: d[c] = d[c] / np.exp(s[c]) if c in SKEW else d[c] - s[c]
    return d
def oe(d, m):
    lp = lp_en(m).values; e = np.average(1 - np.exp(-H0[2.0] * np.exp(lp)), weights=d.w); return km(d.fu_y.values, d.dead.values, 2.0, d.w.values) / e
JF = A[(A.cycle == 'J')].reset_index(drop=True)
def run(dI, dJ, dL, s):
    r = {}; base = {}
    for m in MS:
        y = dI['m_' + m].values; base[m] = (smean(y, dI.w.values, dI), 100 * smean((y > CUT[m] + 5) * 1., dI.w.values, dI)); r[('mean', '2015-16', 'as measured', m)], r[('older5', '2015-16', 'as measured', m)] = base[m]
    for per, d in [('2017-18', dJ), ('2021-23', dL)]:
        V = {'as measured': d, 'C1': bridge(d), 'C2': pct(bridge(d)), 'C3': ycorr(d, s, BIO), 'C4': ycorr(bridge(d), s, NB9)}
        for lab, x in V.items():
            q = meas3(x)
            for m in MS:
                y = q[m]; a, b = smean(y, d.w.values, d), 100 * smean((y > CUT[m] + 5) * 1., d.w.values, d)
                r[('mean', per, lab, m)] = a; r[('older5', per, lab, m)] = b; r[('mean change', per, lab, m)] = a - base[m][0]; r[('older5 change', per, lab, m)] = b - base[m][1]
    return r
KEEP = ['RIDAGEYR', 'female', 'agegrp', 'w', 'SDMVSTRA', 'SDMVPSU', 'cycle', 'dead', 'fu_y'] + MARK + ['m_' + m for m in MS]
G = {k: D.loc[D.cycle == k, KEEP].reset_index(drop=True) for k in 'IJL'}; JF = JF[[c for c in KEEP if c in JF]]; s0 = ystep(YT); r0 = run(G['I'], G['J'], G['L'], s0)
def OE(d, s): return {('OE 2y', '2017-18', l, 'EN'): oe(d, x) for l, x in {'as measured': d, 'C1': bridge(d), 'C2': pct(bridge(d)), 'C3': ycorr(d, s, BIO), 'C4': ycorr(bridge(d), s, NB9)}.items()}
r0.update(OE(JF, s0))
# resamples: a PSU contributes its adults and adolescents
IG = {k: {key: ix.values for key, ix in g.groupby(['SDMVSTRA', 'SDMVPSU']).groups.items()} for k, g in G.items()}
IJF = {key: ix.values for key, ix in JF.groupby(['SDMVSTRA', 'SDMVPSU']).groups.items()}
YS = YT[YT.cycle.isin(['I', 'J'])]; YT = YS.reset_index(drop=True); IY = {(k, s, p): ix.values for (k, s, p), ix in YT.groupby(['cycle', 'SDMVSTRA', 'SDMVPSU']).groups.items()}
BS, SB = [], []
for i in range(NB2):
    sel = {}; yy = []; jf = []
    for k in 'IJL':
        st = {}; a = []
        for s, p in IG[k]: st.setdefault(s, []).append(p)
        for s, ps in st.items():
            for p in rw_pick(rng, sorted(ps)):
                a.append(IG[k][(s, p)]); yy.append(IY.get((k, s, p), np.array([], int)))
                if k == 'J': jf.append(IJF[(s, p)])
        sel[k] = G[k].iloc[np.concatenate(a)].reset_index(drop=True)
    sb = ystep(YT.iloc[np.concatenate(yy)].reset_index(drop=True)); SB.append(sb); r = run(sel['I'], sel['J'], sel['L'], sb); r.update(OE(JF.iloc[np.concatenate(jf)].reset_index(drop=True), sb)); BS.append(r)
P = lambda k: np.percentile([b[k] for b in BS], [2.5, 97.5])
R = pd.DataFrame([dict(stat=k[0], period=k[1], data=k[2], measure=k[3], value=v, lo=P(k)[0], hi=P(k)[1]) for k, v in r0.items()]); R.to_csv('out/v18_t_correction.csv', index=False)
# factors in released units
SB = pd.DataFrame(SB); rows = []; md = D[D.cycle == 'I'][BIO].median()
imp = {}
for c in BIO:
    x = md[c]
    if c in BRIDGE_J:
        ty, b, a = BRIDGE_J[c]; new = 10 ** ((np.log10(x) - a) / b) if ty == 'log10' else (x - a) / b
    else: new = x * (1 + NCHS_PCT[c] / 100)
    lo, hi = np.percentile(SB[c], [2.5, 97.5]); f = (lambda z: (np.exp(z) - 1) * 100) if c in SKEW else (lambda z: z)
    pc = f(s0[c]) if c in SKEW else s0[c] / x * 100
    rows.append(dict(marker=c, name=NAMES[c], form='multiplicative' if c in SKEW else 'additive', adolescent=f(s0[c]), lo=f(lo), hi=f(hi), adolescent_pct=pc, nchs_pct=(new / x - 1) * 100,
                     nchs_equation=c in BRIDGE_J, adult_median_2015=x, years_EN=s0[c] * YEN[c], years_KDM=s0[c] * YKD[c], years_PA=s0[c] * YPA[c]))
pd.DataFrame(rows).to_csv('out/v18_t_factors.csv', index=False)
pd.set_option('display.width', 230, 'display.max_rows', 300)
R['t'] = R.value.round(2).astype(str) + ' (' + R.lo.round(2).astype(str) + ', ' + R.hi.round(2).astype(str) + ')'
print(R.pivot_table(index=['stat', 'period', 'data'], columns='measure', values='t', aggfunc='first').to_string()); print(pd.DataFrame(rows).round(2).to_string())
