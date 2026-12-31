# G5 v18: external check of the 2017 chemistry step in adolescents (12-19 years), who are not expected to change within two years, are examined
# in the same mobile centres and whose serum went through the same laboratories. Idea of an adolescent referent: Barreira et al. 2026 (medRxiv),
# who applied it to the 2012 CBC change. Design fixed before the estimates were seen:
#  - ages 12-19, not known pregnant, survey-weighted means standardised over sex x (12-15, 16-19) to the pooled 1999-2018 adolescent sample;
#  - values on the model scale (log for skewed analytes), steps in the 2005-2010 ADULT SD as in Table S6; creatinine recalibrated as in adults;
#  - primary: adjacent step 2015-16 -> 2017-18, adults 20-79 vs adolescents, and their difference (adult-only change), 1,000 rescaled PSU resamples with adults and
#    adolescents of a PSU drawn together; secondary: trend-adjusted step (Table 3 windows); comparison: the other nine adjacent boundaries;
#  - years: step x coefficient of the frozen BloodAge-EN / PhenoAge / KDM model (adult models; the adolescents' own biological age is not interpreted);
#  - correction test: adolescent steps subtracted from adult values of 2017-18 and, unseen by the derivation, 2021-23.
import sys, io, contextlib, warnings, json; warnings.filterwarnings('ignore')
NBOOT = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
sys.argv = ['v13_measures.py', '1']
with contextlib.redirect_stdout(io.StringIO()): exec(open('v13_measures.py').read())
from build_names import nm, REN
rng = np.random.default_rng(1818)
def rd(f): return pd.read_sas(f'data/{f}.xpt', format='xport')
def ado(k):
    if k == 'P': dm, bio, cbc, wc = rd('P_DEMO'), rd('P_BIOPRO'), rd('P_CBC'), 'WTMECPRP'
    elif k == 'L': dm, bio, cbc, wc = rd('DEMO_L'), rd('BIOPRO_L'), rd('CBC_L'), 'WTMEC2YR'
    else: dm, bio, cbc, wc = rd(nm('DEMO', k)), rd(nm('BIOPRO', k)).rename(columns=REN), rd(nm('CBC', k)), 'WTMEC2YR'
    if k in 'AB': wc = 'WTMEC4YR'
    d = dm[['SEQN', 'RIDAGEYR', 'RIAGENDR', 'SDMVPSU', 'SDMVSTRA', wc] + (['RIDEXPRG'] if 'RIDEXPRG' in dm else [])].rename(columns={wc: 'w'})
    d = d.merge(bio[['SEQN'] + [c for c in BIO if c in bio]], on='SEQN', how='left').merge(cbc[['SEQN'] + [c for c in CBC if c in cbc]], on='SEQN', how='left')
    d = d[d.RIDAGEYR.between(12, 19)]
    if 'RIDEXPRG' in d: d = d[d.RIDEXPRG != 1]
    d = d.assign(cycle=k, female=(d.RIAGENDR == 2).astype(int), agegrp=np.where(d.RIDAGEYR < 16, '12-15', '16-19'))
    if k == 'A': d['LBXSCR'] = 1.013 * d.LBXSCR + 0.147
    if k == 'D': d['LBXSCR'] = -0.016 + 0.978 * d.LBXSCR
    return d[d.w > 0]
Y = pd.concat([ado(k) for k in CY], ignore_index=True)
Y['n_mark'] = Y[MARK].notna().sum(1); Y = Y[Y.n_mark >= 30].reset_index(drop=True)
AD = A[(A.RIDAGEYR < 80)].reset_index(drop=True).copy(); AD['agegrp'] = AD.agegrp.astype(str)
SD10 = tr(A[A.cycle.isin(list('DEF'))])[MARK].std()
YT, AT = Y.copy(), AD.copy(); YT[MARK] = tr(Y)[MARK]; AT[MARK] = tr(AD)[MARK]
def cw(D): T = D[D.cycle.isin(CYC)]; return (T.groupby(['female', 'agegrp']).size() / len(T))
WY, WA = cw(YT), cw(AT)
def cm(D, W, cols=MARK):
    X = D[cols].values; w = D.w.values[:, None]; ok = ~np.isnan(X); f = [D.cycle.values, D.female.values, D.agegrp.values]
    num = pd.DataFrame(np.where(ok, X, 0) * w, columns=cols).groupby(f).sum(); den = pd.DataFrame(ok * w, columns=cols).groupby(f).sum(); r = num / den
    return pd.DataFrame({k: r.loc[k].mul(W.reindex(r.loc[k].index), axis=0).sum() / W.sum() for k in D.cycle.unique()}).T.loc[[c for c in CY if c in D.cycle.unique()]]
# years per unit on the model scale (linear models); PhenoAge uses untransformed values, so its coefficient is taken at the adult 2015-16 mean
b_ = np.mean([bref[0], bref[1]]); YEN = pd.Series({c: beta[c] / sd[c] / b_ for c in MARK}); I16 = AD[AD.cycle == 'I']
YPA = pd.Series({c: (PAB[c] / 0.090165 * (I16[c].mean() if c in SKEW else 1)) if c in PAB else 0.0 for c in MARK})
YKD = pd.Series({c: (KPAR[c][0] / KPAR[c][2] ** 2 / (KDEN + 1 / SBA2)) if c in KPAR else 0.0 for c in MARK}); YR_ = {'EN': YEN, 'PA': YPA, 'KDM': YKD}
ELY = ['LBXSNASI', 'LBXSKSI', 'LBXSCLSI', 'LBXSC3SI']; NB9 = list(NCHS_PCT); B12 = list(BRIDGE_J)
PAIRS = [(CY_[i], CY_[i + 1]) for CY_ in [CYC] for i in range(9)]
def allst(yt, at):
    r = {}; mu_ = {'adolescents': cm(yt, WY), 'adults': cm(at, WA)}
    for g, M in mu_.items():
        for a, b in PAIRS:
            s = M.loc[b] - M.loc[a]
            if (a, b) == ('I', 'J') or (a, b) == ('G', 'H'):
                for c in MARK: r[('step SD', g, a + b, c)] = s[c] / SD10[c]
            for m, yc in YR_.items():
                r[('years', g, a + b, m + ' chemistry')] = float((s[BIO] * yc[BIO]).sum()); r[('years', g, a + b, m + ' CBC')] = float((s[CBC] * yc[CBC]).sum())
            if (a, b) == ('I', 'J'):
                for lab, S in [('electrolytes', ELY), ('albumin', ['LBXSAL']), ('12 bridged', B12), ('9 non-bridged', NB9)]: r[('years', g, a + b, 'EN ' + lab)] = float((s[S] * YEN[S]).sum())
        for m, yc in YR_.items():
            for lab, S, win, post in [('chemistry', BIO, list('EFGHIJ'), ['J']), ('CBC', CBC, list('DEFGHIJ'), list('HIJ'))]:
                y = (M[S] * yc[S]).sum(1); r[('trend-adjusted years', g, lab, m)] = seg(y, win, post)[0]
        s = M.loc['L'] - M.loc['P']
        for m, yc in YR_.items(): r[('years', g, 'PL', m + ' chemistry')] = float((s[BIO] * yc[BIO]).sum())
    for k in [k for k in r if k[1] == 'adults']: r[(k[0], 'adults minus adolescents') + k[2:]] = r[k] - r[(k[0], 'adolescents') + k[2:]]
    return r, mu_
r0, MU = allst(YT, AT)
def idxs(D): return {(k, s, p): ix.values for (k, s, p), ix in D.groupby(['cycle', 'SDMVSTRA', 'SDMVPSU']).groups.items()}
IY, IA = idxs(YT), idxs(AT); ST = {}
for k, s, p in IA: ST.setdefault((k, s), []).append(p)
def draw():
    yy, aa = [], []
    for (k, s), ps in ST.items():
        for p in rw_pick(rng, sorted(ps)): aa.append(IA[(k, s, p)]); yy.append(IY.get((k, s, p), np.array([], int)))
    return np.concatenate(yy), np.concatenate(aa)
BS = []
for i in range(NBOOT):
    y, a = draw(); BS.append(allst(YT.iloc[y].reset_index(drop=True), AT.iloc[a].reset_index(drop=True))[0])
rows = [dict(stat=k[0], group=k[1], boundary=k[2], item=k[3], value=v, lo=np.nanpercentile([b[k] for b in BS], 2.5), hi=np.nanpercentile([b[k] for b in BS], 97.5)) for k, v in r0.items()]
R = pd.DataFrame(rows); R.to_csv('out/v18_t_adolescent.csv', index=False)
for g, M in MU.items(): M.to_csv(f'out/v18_means_{g}.csv')
json.dump({'n_adolescents': Y.cycle.value_counts().sort_index().to_dict(), 'NB': NBOOT}, open('out/v18_adolescent_info.json', 'w'), indent=1)
