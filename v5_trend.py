# G5 v5 analysis 3: trend-adjusted (segmented) step estimates at the two documented boundaries, for analytes and for the
# BloodAge-EN decomposition. Model on cycle-level age-sex-standardised means: y_c = a + b*year_c + delta*post_c.
#   chemistry boundary (2015-16 -> 2017-18): cycles 2007-08 to 2017-18 (same laboratory and Beckman platform until 2015-16), post = 2017-18
#   CBC boundary (2011-12 -> 2013-14): cycles 2005-06 to 2017-18 (CBC unchanged after 2013-14), post = 2013-14 onwards
# Intervals: (i) 95% interval from the regression (t distribution; reflects between-cycle variation), (ii) participant bootstrap within cycles (200).
import pandas as pd, numpy as np, json, warnings
from scipy import stats
from v5_core import *
warnings.filterwarnings('ignore'); rng = np.random.default_rng(31)
A = build_all(); A = A[A.cycle.isin(CYC)].copy(); W = strw(A)
TA = tr(A); SDREF = TA[TA.cycle.isin(['D', 'E', 'F'])][MARK].std()
for c in ['BA_en', 'yrs_BIO', 'yrs_CBC'] + ['y_' + m for m in MARK]: TA[c] = A[c]
TA['gap'] = A.BA_en - A.RIDAGEYR
BND = {'chemistry': (list('EFGHIJ'), ['J']), 'CBC': (list('DEFGHIJ'), list('HIJ'))}
def cyc_means(d, cols): return pd.DataFrame({k: {c: std_mean(g, c, W) for c in cols} for k, g in d.groupby('cycle')}).T
def seg(y, cycles, post):
    x = np.array([MID[k] for k in cycles], float); p = np.array([k in post for k in cycles], float); X = np.column_stack([np.ones_like(x), x - x.mean(), p])
    yy = np.array([y[k] for k in cycles]); b, res, *_ = np.linalg.lstsq(X, yy, rcond=None); dfree = len(yy) - 3
    s2 = float(np.sum((yy - X @ b) ** 2) / dfree); cov = s2 * np.linalg.inv(X.T @ X); se = np.sqrt(cov[2, 2]); q = stats.t.ppf(0.975, dfree)
    return b[2], b[2] - q * se, b[2] + q * se, b[1]
cols_an = MARK; cols_ba = ['gap', 'yrs_BIO', 'yrs_CBC'] + ['y_' + m for m in MARK]
M = cyc_means(TA, cols_an + cols_ba)
rows = []
for bname, (cycles, post) in BND.items():
    panel = BIO if bname == 'chemistry' else CBC
    a, b = (('I', 'J') if bname == 'chemistry' else ('G', 'H'))
    for c in panel + ['gap', 'yrs_BIO', 'yrs_CBC'] + ['y_' + m for m in panel]:
        scale = SDREF[c] if c in MARK else 1.0
        est, lo, hi, slope = seg(M[c], cycles, post)
        rows.append(dict(boundary=bname, var=c, name=NAMES.get(c, NAMES.get(c[2:], c)), unit='SD' if c in MARK else 'years', adjacent_step=(M.loc[b, c] - M.loc[a, c]) / scale,
                         trend_adjusted_step=est / scale, pi_lo=lo / scale, pi_hi=hi / scale, trend_per_decade=slope * 10 / scale))
R = pd.DataFrame(rows)
# participant bootstrap of the trend-adjusted step (sampling variation only)
BS = {i: [] for i in range(len(R))}
for it in range(200):
    d = TA.groupby('cycle', group_keys=False).apply(lambda g: g.sample(len(g), replace=True, random_state=int(rng.integers(1e9))))
    Mb = cyc_means(d, cols_an + cols_ba)
    for i, r in R.iterrows():
        cycles, post = BND[r.boundary]; scale = SDREF[r['var']] if r['var'] in MARK else 1.0; BS[i].append(seg(Mb[r['var']], cycles, post)[0] / scale)
R['boot_lo'] = [np.percentile(BS[i], 2.5) for i in range(len(R))]; R['boot_hi'] = [np.percentile(BS[i], 97.5) for i in range(len(R))]
R.to_csv('out/v5_t_trend_steps.csv', index=False)
pd.set_option('display.width', 250); print(R[~R['var'].str.startswith('y_')].round(3).to_string())
print(R[R['var'].str.startswith('y_')].sort_values('trend_adjusted_step').round(3).to_string())
