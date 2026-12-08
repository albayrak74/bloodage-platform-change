# G5 v6 analysis 1: comparison boundaries within the Beckman period (they include smaller documented changes).
# The same segmented estimator used for the documented boundaries (v5_trend.py: cycle-level age-sex-standardised means,
# y_c = a + b*year_c + delta*post_c) is applied at boundaries where no laboratory change was documented.
#   chemistry: one laboratory and Beckman DxC platform from 2007-08 to 2015-16 -> window 2007-08..2015-16 (cycles E-I),
#              placebo boundaries E|F, F|G, G|H, H|I (G|H is the CBC change, a placebo for chemistry)
#   CBC: Beckman Coulter MAXM/HMX until 2011-12 -> window 2005-06..2011-12 (cycles D-G), placebo boundaries E|F, F|G
#        (plus the chemistry boundary I|J, estimated in window H-J+P is not possible: too few cycles; we report the adjacent step only)
# Outputs: trend-adjusted placebo steps for the chemistry contribution, CBC contribution, total gap and each analyte (SD units),
#          with t-based intervals and participant-bootstrap intervals (200), plus adjacent steps at every boundary.
import pandas as pd, numpy as np, warnings
from scipy import stats
from v5_core import *
warnings.filterwarnings('ignore'); rng = np.random.default_rng(61)
A = build_all(); A = A[A.cycle.isin(CYC)].copy(); W = strw(A)
TA = tr(A); SDREF = TA[TA.cycle.isin(['D', 'E', 'F'])][MARK].std()
for c in ['yrs_BIO', 'yrs_CBC'] + ['y_' + m for m in MARK]: TA[c] = A[c]
TA['gap'] = A.BA_en - A.RIDAGEYR
def cyc_means(d, cols): return pd.DataFrame({k: {c: std_mean(g, c, W) for c in cols} for k, g in d.groupby('cycle')}).T
def seg(y, cycles, post):
    x = np.array([MID[k] for k in cycles], float); p = np.array([k in post for k in cycles], float); X = np.column_stack([np.ones_like(x), x - x.mean(), p])
    yy = np.array([y[k] for k in cycles]); b, *_ = np.linalg.lstsq(X, yy, rcond=None); dfree = len(yy) - 3
    s2 = float(np.sum((yy - X @ b) ** 2) / dfree); se = np.sqrt((s2 * np.linalg.inv(X.T @ X))[2, 2]); q = stats.t.ppf(0.975, dfree)
    return b[2], b[2] - q * se, b[2] + q * se
# placebo designs: (panel, window, boundary label, post cycles)
DES = []
for cut in ['F', 'G', 'H', 'I']:
    win = list('EFGHI'); DES.append(('chemistry', win, f'{CYC[CYC.index(cut) - 1]}|{cut}', win[win.index(cut):]))
for cut in ['E', 'F', 'G']:
    win = list('DEFG'); DES.append(('CBC', win, f'{CYC[CYC.index(cut) - 1]}|{cut}', win[win.index(cut):]))
# documented boundaries re-estimated with the v5 windows for side-by-side reporting
DOC = [('chemistry', list('EFGHIJ'), 'I|J', ['J']), ('CBC', list('DEFGHIJ'), 'G|H', list('HIJ'))]
cols = MARK + ['gap', 'yrs_BIO', 'yrs_CBC']
M = cyc_means(TA, cols)
def panel_cols(p): return (BIO if p == 'chemistry' else CBC) + ['gap', 'yrs_BIO' if p == 'chemistry' else 'yrs_CBC']
rows = []
for kind, designs in [('placebo', DES), ('documented', DOC)]:
    for panel, win, lab, post in designs:
        for c in panel_cols(panel):
            sc = SDREF[c] if c in MARK else 1.0; e, lo, hi = seg(M[c], win, post)
            rows.append(dict(kind=kind, panel=panel, boundary=lab, window=win[0] + '-' + win[-1], var=c, name=NAMES.get(c, c),
                             unit='SD' if c in MARK else 'years', est=e / sc, pi_lo=lo / sc, pi_hi=hi / sc))
R = pd.DataFrame(rows)
BS = {i: [] for i in range(len(R))}
for it in range(200):
    d = TA.groupby('cycle', group_keys=False).apply(lambda g: g.sample(len(g), replace=True, random_state=int(rng.integers(1e9))))
    Mb = cyc_means(d, cols)
    for i, r in R.iterrows():
        des = [x for x in (DES if r.kind == 'placebo' else DOC) if x[0] == r.panel and x[2] == r.boundary][0]
        sc = SDREF[r['var']] if r['var'] in MARK else 1.0; BS[i].append(seg(Mb[r['var']], des[1], des[3])[0] / sc)
R['boot_lo'] = [np.percentile(BS[i], 2.5) for i in range(len(R))]; R['boot_hi'] = [np.percentile(BS[i], 97.5) for i in range(len(R))]
R.to_csv('out/v6_t_comparison_boundaries.csv', index=False)
# adjacent (unadjusted) steps at every boundary for the two panel contributions and the gap
adj = []
for a, b in zip(CYC[:-1], CYC[1:]):
    for c in ['yrs_BIO', 'yrs_CBC', 'gap']: adj.append(dict(boundary=f'{a}|{b}', years=f'{YEAR[a]} to {YEAR[b]}', var=c, step=M.loc[b, c] - M.loc[a, c]))
pd.DataFrame(adj).to_csv('out/v6_t_adjacent_steps.csv', index=False)
pd.set_option('display.width', 250)
print(R[R['var'].isin(['gap', 'yrs_BIO', 'yrs_CBC'])].round(3).to_string())
S = R[R['var'].isin(MARK)]
print('\nanalyte-level |est| (SD): placebo vs documented, by panel')
print(S.assign(a=S.est.abs()).groupby(['panel', 'kind']).a.describe().round(3))
print('\nshare of analytes whose bootstrap CI excludes 0:'); print(S.assign(sig=(S.boot_lo > 0) | (S.boot_hi < 0)).groupby(['panel', 'kind', 'boundary']).sig.mean().round(2))
print('\nshare whose t-interval excludes 0:'); print(S.assign(sig=(S.pi_lo > 0) | (S.pi_hi < 0)).groupby(['panel', 'kind', 'boundary']).sig.mean().round(2))
print(pd.DataFrame(adj).pivot(index='boundary', columns='var', values='step').round(2))
