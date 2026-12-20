# G5 v16: three analyses added after journal rejection (exploratory).
#  B1 same person, two scales: results of 2015-16 participants converted to the cobas scale with the inverse of the NCHS bridging equations,
#     and results of 2017-18 participants converted back; share of persons whose classification changes. Systematic differences only.
#  B2 pooled analyses: odds ratio of a positive residual (pooled 1999-2018 regression) for real exposures without and with adjustment for cycle,
#     and false-positive rate for a simulated exposure that is unrelated to health but changes in prevalence over the cycles.
#  B3 negative control: a mortality-based age without any laboratory input (blood pressure, pulse, body mass index, waist, self-rated health,
#     smoking), fitted in 1999-2010, examined with the same segmented estimator in the same participants.
#  B4 change in exposure-group differences at both boundaries (difference in differences).
# Revised after an independent check: rescaled bootstrap (rw.py), doubled 4-year weights in pooled models, uncertainty of the bridging equations.
# Exploratory: added after the main results were known.
import sys, io, contextlib, warnings; warnings.filterwarnings('ignore')
sys.argv = ['v13_measures.py', '1']
with contextlib.redirect_stdout(io.StringIO()): exec(open('v13_measures.py').read())
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv
from scipy.special import expit
from rw import rw_pick
MS = ['EN', 'PA', 'KDM']; rng = np.random.default_rng(1616)
D = A[A.cycle.isin(CYC) & (A.RIDAGEYR < 80)].reset_index(drop=True).copy()
p7 = pd.read_pickle('out/p7.pkl'); add = [c for c in ['SBP','DBP','pulse','srh_poor','statin','diabetes','RIDRETH1','dead','fu_m'] if c not in D.columns or True]
D = D.drop(columns=[c for c in add if c in D.columns]).merge(p7[['SEQN'] + add], on='SEQN', how='left')
wa = pd.concat([read('BMX' + s)[['SEQN', 'BMXWAIST']] for s in ['', '_B', '_C', '_D', '_E', '_F', '_G', '_H', '_I', '_J']]); D = D.merge(wa, on='SEQN', how='left'); assert D.SEQN.is_unique
D['cell'] = D.female.astype(str) + '_' + D.agegrp.astype(str); T = D.cell.value_counts(normalize=True); out = []
def rec(part, quantity, measure, value, lo=np.nan, hi=np.nan, note=''): out.append(dict(part=part, quantity=quantity, measure=measure, value=value, lo=lo, hi=hi, note=note))
def smean(v, w, cell):
    r = pd.Series(v * w).groupby(cell).sum() / pd.Series(w).groupby(cell).sum(); t = T.reindex(r.index); return float((r * t).sum() / t.sum())
def psu_draw(D):
    sel = []
    for k, g in D.groupby('cycle'):
        st = {}
        for (s, p), ix in g.groupby(['SDMVSTRA', 'SDMVPSU']).groups.items(): st.setdefault(s, []).append(ix.values)
        for s, ps in st.items(): sel += rw_pick(rng, ps)
    return np.concatenate(sel)
def wmed(x, w): o = np.argsort(x); c = np.cumsum(w[o]); return x[o][np.searchsorted(c, c[-1] / 2)]
R0 = D[D.cycle.isin(list('DEF'))]; CUT = {m: wmed(R0['m_' + m].values, R0.w.values) for m in MS}
# ---------- B1 ----------
def unbridge(d):
    d = d.copy()
    for c, (ty, b, a) in BRIDGE_J.items():
        x = d[c]; d[c] = 10 ** ((np.log10(x.clip(lower=0.1)) - a) / b) if ty == 'log10' else (x - a) / b
        d[c] = d[c].clip(lower=x.min() * 0.5)
    return d
def unpct(d):
    d = d.copy()
    for c, p in NCHS_PCT.items(): d[c] = d[c] * (1 + p / 100)
    return d
PAR = {}
for m in MS:
    age = D.RIDAGEYR.values; X = np.column_stack([np.ones(len(D)), age]); PAR[m] = np.linalg.lstsq(X, D['m_' + m].values + age, rcond=None)[0]
def pos(gap, age, m): return (gap + age - PAR[m][0] - PAR[m][1] * age > 0)
for k, lab, fs in [('I', '2015-16 participants, DxC to cobas', {'12 equations': unbridge, '12 equations + published differences': lambda d: unpct(unbridge(d))}),
                   ('J', '2017-18 participants, cobas to DxC', {'12 equations': bridge, '12 equations + published differences': lambda d: pct(bridge(d))})]:
    g = D[D.cycle == k].reset_index(drop=True)
    for fl, f in fs.items():
        M = measures(f(g))
        for m in MS:
            a0, a1, w, c, age = g['m_' + m].values, M[m].values, g.w.values, g.cell.values, g.RIDAGEYR.values
            o0, o1 = a0 > CUT[m] + 5, a1 > CUT[m] + 5; q0, q1 = pos(a0, age, m), pos(a1, age, m)
            F = {'mean shift, years': a1 - a0, '>5 y older, before %': 100. * o0, '>5 y older, after %': 100. * o1, '>5 y: newly labelled %': 100. * (~o0 & o1), '>5 y: label lost %': 100. * (o0 & ~o1),
                 'positive residual, before %': 100. * q0, 'positive residual, after %': 100. * q1, 'positive residual: label changes %': 100. * (q0 != q1)}
            bs = {z: [] for z in F}
            if m == MS[0]: DR = [psu_draw(g) for _ in range(500)]
            for ix in DR:
                for z, v in F.items(): bs[z].append(smean(v[ix], w[ix], c[ix]))
            for z, v in F.items(): rec('B1', z, m, smean(v, w, c), *np.percentile(bs[z], [2.5, 97.5]), note=lab + '; ' + fl)
# B1b: 2015-16 participants on the cobas scale with uncertain equations (95% CI of the published forward equations) and with the scatter of the split-sample comparison (r)
FC = {'LBXSAL': (.9581,.9282,.9881,-.0108,-.1413,.1197,.968), 'LBXSAPSI': (.9986,.9915,1.006,.04288,.02936,.05640,1.0), 'LBXSASSI': (.9822,.9673,.9970,-3.695,-4.093,-3.298,.990),
      'LBXSATSI': (.9869,.9762,.9976,-2.653,-2.919,-2.387,.997), 'LBXSBU': (.9992,.9827,1.016,-.4484,-.6835,-.2134,.992), 'LBXSCH': (.9556,.9419,.9693,2.105,-.1178,4.328,.990),
      'LBXSCR': (.9515,.9365,.9665,.06608,.05252,.07963,.993), 'LBXSGTSI': (1.243,1.223,1.263,-2.938,-3.352,-2.524,.999), 'LBXSIR': (1.023,1.013,1.033,4.597,3.839,5.354,.998),
      'LBXSLDSI': (1.167,1.141,1.194,-2.407,-5.758,.9439,.987), 'LBXSTR': (1.036,.9973,1.074,7.271,3.361,11.18,.997), 'LBXSUA': (1.073,1.060,1.085,-.2495,-.3167,-.1823,.996)}
RN = {'LBXSGL': .999, 'LBXSTP': .932, 'LBXSTB': .938, 'LBXSCA': .892, 'LBXSPH': .992, 'LBXSNASI': .605, 'LBXSKSI': .970, 'LBXSCLSI': .756, 'LBXSC3SI': .749}
g = D[D.cycle == 'I'].reset_index(drop=True)
def convert(g, scatter, nonb):
    d = g.copy()
    for c, (b, bl, bh, a, al, ah, r_) in FC.items():
        L = c == 'LBXSAPSI'; x = np.log10(g[c].clip(lower=.1).values) if L else g[c].values; sb, sa = (bh - bl) / 3.92, (ah - al) / 3.92; rho = -min(.98, x.mean() * sb / sa)
        e = rng.multivariate_normal([0, 0], [[sb ** 2, rho * sb * sa], [rho * sb * sa, sa ** 2]]); y = (b + e[0]) * x + a + e[1]
        if scatter and r_ < 1: y = y + rng.normal(0, b * x.std() * np.sqrt(1 - r_ ** 2), len(x))
        d[c] = np.maximum(10 ** y if L else y, g[c].min() * .5)
    if nonb:
        for c, p in NCHS_PCT.items(): d[c] = g[c] * (1 + p / 100) + rng.normal(0, g[c].std() * np.sqrt(1 - RN[c] ** 2), len(g))
    return d
for lab, sc, nb in [('equation uncertainty', False, False), ('equation uncertainty + split-sample scatter', True, False), ('equation uncertainty + scatter, all 21 analytes', True, True)]:
    acc = {m: [] for m in MS}
    for it in range(500):
        M1 = measures(convert(g, sc, nb)); ix = psu_draw(g)
        for m in MS:
            o0, o1 = g['m_' + m].values > CUT[m] + 5, M1[m].values > CUT[m] + 5; w_, c_ = g.w.values, g.cell.values; q = [100. * (~o0 & o1), 100. * (o0 & ~o1), 100. * o1 - 100. * o0, M1[m].values - g['m_' + m].values]
            acc[m].append([smean(v, w_, c_) for v in q] + [smean(v[ix], w_[ix], c_[ix]) for v in q])
    for m in MS:
        z = np.array(acc[m])
        for j, nme in enumerate(['newly labelled %', 'label lost %', 'net change, points', 'mean shift, years']): rec('B1b', '>5 y: ' + nme if j < 3 else nme, m, z[:, j].mean(), *np.percentile(z[:, j + 4], [2.5, 97.5]), note='2015-16 participants, DxC to cobas; ' + lab)
# ---------- B3 ----------
NLV = ['SBP', 'DBP', 'pulse', 'BMXBMI', 'bmi2', 'BMXWAIST', 'srh_poor', 'cs', 'fs']
D['bmi2'] = (D.BMXBMI - 28) ** 2; D['cs'] = np.where(D.smoke.isna(), np.nan, D.smoke == 2).astype(float); D['fs'] = np.where(D.smoke.isna(), np.nan, D.smoke == 1).astype(float)
N = D.dropna(subset=NLV).reset_index(drop=True); rec('B3', 'participants with complete non-laboratory data', 'n', len(N), note=f'of {len(D)}')
dn = N[N.cycle.isin(list('ABCDEF')) & N.fu_m.notna() & (N.fu_m > 0)]; XV = ['RIDAGEYR', 'female'] + NLV; mu_, sd_ = dn[XV].mean(), dn[XV].std()
Z = (dn[XV] - mu_) / sd_; cx = CoxPHSurvivalAnalysis(alpha=1e-4).fit(Z.values, Surv.from_arrays(dn.dead.astype(bool), dn.fu_m)); lp = ((N[XV] - mu_) / sd_).values @ cx.coef_
bs_ = {}
for s in (0, 1): q = dn[dn.female == s]; bs_[s] = CoxPHSurvivalAnalysis().fit(q[['RIDAGEYR']].values, Surv.from_arrays(q.dead.astype(bool), q.fu_m)).coef_[0]
N['NL'] = lp / N.female.map(bs_).values - N.RIDAGEYR
from sksurv.metrics import concordance_index_censored as cic
v = N[N.cycle.isin(list('GH')) & (N.fu_m > 0)]; rec('B3', "Harrell's C 2011-14: non-laboratory age", 'NL', cic(v.dead.astype(bool), v.fu_m, (v.NL + v.RIDAGEYR).values)[0]); rec('B3', "Harrell's C 2011-14: chronological age", 'age', cic(v.dead.astype(bool), v.fu_m, v.RIDAGEYR.values)[0])
for m in MS: N['d_' + m] = N['m_' + m] - N.NL
N['SBPc'] = N.SBP; COLS = ['NL'] + ['m_' + m for m in MS] + ['d_' + m for m in MS] + ['m_EN_BIO', 'SBP', 'DBP', 'pulse', 'BMXBMI', 'BMXWAIST', 'srh_poor', 'cs']
def means(N): return {c: {k: smean(g[c].values, g.w.values, g.cell.values) for k, g in N.groupby('cycle')} for c in COLS}
DOCN = {'chemistry 2017': (list('EFGHIJ'), ['J']), 'CBC 2012': (list('DEFGHIJ'), list('HIJ'))}
def steps(M): return {(b, c): seg(M[c], *DOCN[b]) for b in DOCN for c in COLS}
def trends(M):
    cy = list('DEFGHIJ'); x = np.array([MID[k] for k in cy], float); return {c: np.polyfit(x, [M[c][k] for k in cy], 1)[0] * 10 for c in COLS}
M = means(N); S0, T0 = steps(M), trends(M); B = []; Bt = []; Bm = []
for _ in range(500): m_ = means(N.iloc[psu_draw(N)].reset_index(drop=True)); B.append(steps(m_)); Bt.append(trends(m_)); Bm.append(m_['NL'])
for key, v in S0.items():
    z = [b[key][0] for b in B]; rec('B3', 'trend-adjusted step, ' + key[0], key[1], v[0], v[1], v[2], 'interval across cycles'); rec('B3', 'trend-adjusted step, ' + key[0], key[1], v[0], *np.percentile(z, [2.5, 97.5]), 'design-based interval')
for c in COLS: rec('B3', 'linear trend 2005-2018 per decade', c, T0[c], *np.percentile([b[c] for b in Bt], [2.5, 97.5]), 'design-based interval')
ref = lambda q: np.mean([q[k] for k in 'DEF'])
for k in CYC: rec('B3', 'cycle mean minus 2005-10 mean, ' + YEAR[k], 'NL', M['NL'][k] - ref(M['NL']), *np.percentile([b[k] - ref(b) for b in Bm], [2.5, 97.5]), 'design-based interval')
for j, c in enumerate(XV): rec('B3', 'Cox coefficient per SD', c, cx.coef_[j])
# ---------- B2 ----------
def svylogit(X, y, w, st, psu):
    b = np.zeros(X.shape[1])
    for _ in range(30):
        p = expit(X @ b); W = w * p * (1 - p); H = (X * W[:, None]).T @ X; s = np.linalg.solve(H, X.T @ (w * (y - p))); b += s
        if np.abs(s).max() < 1e-9: break
    U = X * (w * (y - expit(X @ b)))[:, None]; Hi = np.linalg.inv(H)
    G = pd.DataFrame(U).groupby([st, psu]).sum(); V = np.zeros_like(H)
    for s, g in G.groupby(level=0):
        n = len(g)
        if n > 1: e = g.values - g.values.mean(0); V += n / (n - 1) * e.T @ e
    V = Hi @ V @ Hi; return b, np.sqrt(np.diag(V))
D['wp'] = D.w * np.where(D.cycle.isin(['A', 'B']), 2, 1); w = D.wp.values / D.wp.mean(); st = D.cycle.map({c: i for i, c in enumerate(CYC)}).values * 1000 + D.SDMVSTRA.values % 1000; psu = D.SDMVPSU.values
a = D.RIDAGEYR.values / 10; base = np.column_stack([np.ones(len(D)), a, a ** 2, D.female.values] + [(D.RIDRETH1 == r).values * 1.0 for r in (1, 2, 4, 5)]); cyd = np.column_stack([(D.cycle == k).values * 1.0 for k in CYC[1:]])
# joint level shifts of v14 removed from the gap ("shift removed")
JW_ = list('DEFGHIJ'); x = np.array([MID[k] for k in JW_], float); XJ = np.column_stack([np.ones(7), x - x.mean(), [k in 'HIJ' for k in JW_], [k == 'J' for k in JW_]]).astype(float); LAB = {}
for m in MS:
    g = D['m_' + m].values; LAB[(m, 'as measured')] = g
    mn = np.array([smean(q['m_' + m].values, q.w.values, q.cell.values) for k, q in D[D.cycle.isin(JW_)].groupby('cycle')]); b = np.linalg.lstsq(XJ, mn, rcond=None)[0]
    LAB[(m, 'level shifts removed')] = g - b[2] * D.cycle.isin(list('HIJ')).values - b[3] * (D.cycle == 'J').values
age = D.RIDAGEYR.values; XA = np.column_stack([np.ones(len(D)), age]); Y = {k: ((g + age) - XA @ np.linalg.lstsq(XA, g + age, rcond=None)[0] > 0) * 1.0 for k, g in LAB.items()}
D['cursmoke'] = D.cs; D = D.merge(p7[['SEQN', 'cvd', 'cancer', 'htn_sr']].rename(columns={'cvd': 'cvd_', 'cancer': 'cancer_', 'htn_sr': 'htn_'}), on='SEQN', how='left')
mc = pd.concat([read('MCQ' + s) for s in ['', '_B', '_C', '_D', '_E', '_F', '_G', '_H', '_I', '_J']])[['SEQN', 'MCQ220', 'MCQ230A', 'MCQ230B', 'MCQ230C', 'MCQ230D']]
mc['digca'] = np.where(mc.MCQ220.isin([1, 2]), mc[['MCQ230A', 'MCQ230B', 'MCQ230C', 'MCQ230D']].isin([16, 17, 18, 22, 29, 31, 35]).any(axis=1), np.nan); D = D.merge(mc[['SEQN', 'digca']], on='SEQN', how='left'); assert len(D) == len(w); rec('B2', 'digestive cancer, n', 'n', D.digca.sum())
D['obese'] = np.where(D.BMXBMI.isna(), np.nan, D.BMXBMI >= 30).astype(float)
for e in ['cursmoke', 'obese', 'statin', 'diabetes', 'srh_poor', 'cvd_', 'cancer_', 'htn_', 'digca']:
    ok = D[e].notna().values; ev = D[e].values.astype(float); pv = [100 * np.average(ev[ok & (D.cycle == k).values], weights=w[ok & (D.cycle == k).values]) for k in ('A', 'J')]
    for m in MS:
        for spec, X in [('not adjusted for cycle', base), ('adjusted for cycle', np.column_stack([base, cyd]))]:
            b, se = svylogit(np.column_stack([ev, X])[ok], Y[(m, 'as measured')][ok], w[ok], st[ok], psu[ok]); rec('B2', f'OR {e}, {spec}', m, np.exp(b[0]), np.exp(b[0] - 1.96 * se[0]), np.exp(b[0] + 1.96 * se[0]), f'prevalence {pv[0]:.1f}% in 1999-00, {pv[1]:.1f}% in 2017-18')
def wb(g, y, x):
    g = g[g[x].notna()]; a_ = g.RIDAGEYR.values; Z_ = np.column_stack([np.ones(len(g)), g[x].values, a_, a_ ** 2, g.female.values]).astype(float); r_ = np.sqrt(g.w.values); return np.linalg.lstsq(Z_ * r_[:, None], g[y].values * r_, rcond=None)[0][1]
def did(D):
    o = {}; G = {k: g for k, g in D[D.cycle.isin(list('GHIJ'))].groupby('cycle')}
    for x in ('cursmoke', 'obese', 'diabetes'):
        for m in MS:
            v = {k: wb(G[k], 'm_' + m, x) for k in 'GHIJ'}
            for k in 'GHIJ': o[(f'{x}: difference {YEAR[k]}', m)] = v[k]
            o[(f'{x}: change 2011-12 to 2013-14', m)] = v['H'] - v['G']; o[(f'{x}: change 2015-16 to 2017-18', m)] = v['J'] - v['I']
    return o
d0 = did(D); 
E4 = D[D.cycle.isin(list('GHIJ'))].reset_index(drop=True); DB = [did(E4.iloc[psu_draw(E4)]) for _ in range(500)]
for k, v in d0.items(): rec('B4', k[0], k[1], v, *np.percentile([b[k] for b in DB], [2.5, 97.5]))
ci_ = D.cycle.map({c: i for i, c in enumerate(CYC)}).values; NS = 400
for pat, pr in [('rising 10% to 40%', 0.10 + 0.30 * ci_ / 9), ('falling 40% to 10%', 0.40 - 0.30 * ci_ / 9), ('constant 25%', np.full(len(D), .25))]:
    acc = {}
    for _ in range(NS):
        ev = (rng.random(len(D)) < pr) * 1.0
        for (m, lab), y in Y.items():
            for spec, X in [('not adjusted for cycle', base), ('adjusted for cycle', np.column_stack([base, cyd]))]:
                if lab != 'as measured' and spec == 'adjusted for cycle': continue
                b, se = svylogit(np.column_stack([ev, X]), y, w, st, psu); acc.setdefault((m, lab, spec), []).append((b[0], abs(b[0] / se[0]) > 1.96))
    for (m, lab, spec), z in acc.items():
        z = np.array(z, float); rec('B2', f'simulated exposure, {pat}: mean OR', m, np.exp(z[:, 0].mean()), *np.exp(np.percentile(z[:, 0], [2.5, 97.5])), f'{lab}; {spec}'); rec('B2', f'simulated exposure, {pat}: false-positive rate %', m, 100 * z[:, 1].mean(), note=f'{lab}; {spec}')
R = pd.DataFrame(out); R.to_csv('out/v16_t_strength.csv', index=False); pd.set_option('display.width', 230, 'display.max_rows', 900, 'display.max_colwidth', 75); print(R.round(3).to_string())
