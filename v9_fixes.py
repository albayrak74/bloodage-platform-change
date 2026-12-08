# G5 v9: (1) one seeded bootstrap (1,000 resamples) for every O/E in Table 3; (2) non-circular correction of the nine non-bridged
# chemistry analytes with the mean split-sample differences published by NCHS (BIOPRO_J) instead of the empirical boundary step.
import pandas as pd, numpy as np, warnings, io, contextlib
warnings.filterwarnings('ignore')
with contextlib.redirect_stdout(io.StringIO()):
    from harm_v4 import *
NCHS_PCT = {'LBXSGL': 2.4, 'LBXSTP': 0.4, 'LBXSTB': -3.2, 'LBXSCA': -2.1, 'LBXSPH': -1.8, 'LBXSNASI': 0.8, 'LBXSKSI': -1.4, 'LBXSCLSI': -1.4, 'LBXSC3SI': 1.7}  # cobas 6000 relative to DxC 660i, %
def nchs_mean(d):
    d = d.copy(); m = d.cycle == 'J'
    for c, p in NCHS_PCT.items(): d.loc[m, c] = d.loc[m, c] / (1 + p / 100)
    return d
SC['Bridging + step correction of non-bridged chemistry'] = apply_steps(bridge(V), 'bio+bridge')
SC['Bridging + NCHS mean differences for non-bridged chemistry'] = nchs_mean(bridge(V))
def oe_ci(d, r, tau, B=1000, seed=1):
    g = np.random.default_rng(seed); w = svyw(d).values; t, e = d.fu_y.values, d.dead.values; est = km(t, e, tau, w) / np.average(r, weights=w); bs = []
    for _ in range(B):
        j = g.integers(0, len(d), len(d)); bs.append(km(t[j], e[j], tau, w[j]) / np.average(r[j], weights=w[j]))
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)
rows = []
for name, d in list(SC.items()) + [('Reference: age and sex', None)]:
    if d is None: d = V.assign(lp=np.nan); r2, r5 = V.r2_agesex.values, V.r5_agesex.values; lp = None
    else:
        lp = lp_en(d).values; d = d.assign(lp=lp, BA=ba(lp, d.female.values)); r2 = 1 - np.exp(-H0[2.0] * np.exp(lp)); r5 = 1 - np.exp(-H0[5.0] * np.exp(lp))
    row = dict(scenario=name)
    for per, cyc, tau, r in [('H', ['H'], 5.0, r5), ('J', ['J'], 2.0, r2)]:
        m = d.cycle.isin(cyc).values; dm = d[m]; e, lo, hi = oe_ci(dm, r[m], tau); row.update({f'OE_{per}': e, f'lo_{per}': lo, f'hi_{per}': hi})
        if lp is not None:
            w = svyw(dm).values; u = dm.RIDAGEYR.values < 80; row[f'gap_{per}'] = np.average((dm.BA - dm.RIDAGEYR)[u], weights=w[u])
    for s, lab in ((1, 'women'), (0, 'men')):
        m = (d.cycle.isin(['I', 'J']) & (d.female == s)).values; dm = d[m]; w = svyw(dm).values; row['OE_IJ_' + lab] = km(dm.fu_y.values, dm.dead.values, 2.0, w) / np.average(r2[m], weights=w)
    if lp is not None: dj = d[d.cycle == 'J']; row['uno2y_J'] = uno(dj, dj.lp.values, 2.0)
    rows.append(row)
R = pd.DataFrame(rows); R.to_csv('out/v9_t_table3.csv', index=False); pd.set_option('display.width', 250); print(R.round(3).to_string())
