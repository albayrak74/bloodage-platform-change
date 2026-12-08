# G5 v6 analysis 2: source of the miscalibration in women.
# (1) observed and expected risk by sex for the age-and-sex model and BloodAge-EN in each period, and the ratio of the two O/E values
#     (BloodAge-EN O/E divided by age-and-sex O/E = miscalibration attributable to the blood analytes), with a joint bootstrap (1000);
# (2) the same after the main outcome-free correction (bridging + boundary-step correction);
# (3) women by age band (20-59, 60-79) and number of deaths behind each estimate;
# (4) temporal recalibration-in-the-large by sex estimated in 2011-2014 and applied to 2015-2018 (does an update from the previous period fix women?).
import pandas as pd, numpy as np, json, warnings
from common import *
warnings.filterwarnings('ignore'); rng = np.random.default_rng(71)
S = pd.read_pickle('out/scores.pkl'); MJ = json.load(open('out/bloodage_en_model.json')); H0 = {float(k): v for k, v in MJ['H0'].items()}
LPS = pd.read_pickle('out/harm_lps.pkl'); NAMES_SC = json.load(open('out/harm_names.json'))
k_corr = [i for i, n in enumerate(NAMES_SC) if n.startswith('Bridging + boundary-step correction (documented')][0]
V = S[S.set.isin(['V1', 'V2'])].copy().reset_index(drop=True)
assert (LPS.SEQN.values == V.SEQN.values).all()
V['r_en_corr2'] = 1 - np.exp(-H0[2.0] * np.exp(LPS[f'lp{k_corr}'].values))
V['r_en_corr5'] = 1 - np.exp(-H0[5.0] * np.exp(LPS[f'lp{k_corr}'].values))
D = S[S.set == 'DER'].copy()
def oe_pair(d, ra, rb, tau, w):
    obs = km(d.fu_y.values, d.dead.values, tau, w); ea = np.average(ra, weights=w); eb = np.average(rb, weights=w); return obs, ea, eb
def summarise(d, ra, rb, tau, lab, sex, period, B=1000):
    w = svyw(d).values; obs, ea, eb = oe_pair(d, ra, rb, tau, w)
    nd = int(((d.dead == 1) & (d.fu_y <= tau)).sum()); bb = []
    g = np.random.default_rng(len(d) * 1000 + int(tau))   # same resamples for every scenario of one sex x period x age group
    for _ in range(B):
        j = g.integers(0, len(d), len(d)); o, a, b = oe_pair(d.iloc[j], ra[j], rb[j], tau, w[j]); bb.append((o / a, o / b, a / b))
    bb = np.array(bb); q = lambda k: np.percentile(bb[:, k], [2.5, 97.5])
    return dict(period=period, sex=sex, comparison=lab, tau=tau, n=len(d), deaths_within_tau=nd, observed=obs, exp_agesex=ea, exp_en=eb,
                OE_agesex=obs / ea, OE_agesex_lo=q(0)[0], OE_agesex_hi=q(0)[1], OE_en=obs / eb, OE_en_lo=q(1)[0], OE_en_hi=q(1)[1],
                ratio_en_vs_agesex=ea / eb, ratio_lo=q(2)[0], ratio_hi=q(2)[1])
rows = []
for sex, sv in [('women', 1), ('men', 0)]:
    d = D[D.female == sv]; rows.append(summarise(d, d.oof_r10_agesex.values, d.oof_r10_en.values, 10.0, 'as measured', sex, '1999-2010 (derivation, out-of-fold)'))
    for per, cyc, tau in [('2011-2014', ['G', 'H'], 5.0), ('2015-2018', ['I', 'J'], 2.0), ('2015-2016', ['I'], 2.0), ('2017-2018', ['J'], 2.0)]:
        d = V[(V.female == sv) & V.cycle.isin(cyc)]; t = int(tau)
        rows.append(summarise(d, d[f'r{t}_agesex'].values, d[f'r{t}_en'].values, tau, 'as measured', sex, per))
        rows.append(summarise(d, d[f'r{t}_agesex'].values, d[f'r_en_corr{t}'].values, tau, 'bridging + boundary-step correction', sex, per))
    for band, lo, hi in [('20-59', 20, 60), ('60-79', 60, 80), ('80+', 80, 200)]:
        d = V[(V.female == sv) & V.cycle.isin(['I', 'J']) & (V.RIDAGEYR >= lo) & (V.RIDAGEYR < hi)]
        rows.append(summarise(d, d.r2_agesex.values, d.r2_en.values, 2.0, f'as measured, age {band}', sex, '2015-2018'))
R = pd.DataFrame(rows); R.to_csv('out/v6_t_women_calibration.csv', index=False)
# (4) recalibration-in-the-large by sex, estimated in 2011-2014 at 2 years (same horizon as 2015-2018) and applied unchanged to 2015-2018
rec = []
for sex, sv in [('women', 1), ('men', 0)]:
    d1 = V[(V.female == sv) & V.cycle.isin(['G', 'H'])]; w1 = svyw(d1).values
    o1 = km(d1.fu_y.values, d1.dead.values, 2.0, w1); e1 = np.average(d1.r2_en.values, weights=w1); f = o1 / e1
    d2 = V[(V.female == sv) & V.cycle.isin(['I', 'J'])]; w2 = svyw(d2).values; o2 = km(d2.fu_y.values, d2.dead.values, 2.0, w2)
    for lab, col in [('as measured', 'r2_en'), ('bridging + boundary-step correction', 'r_en_corr2')]:
        e2 = np.average(d2[col].values, weights=w2); rec.append(dict(sex=sex, scenario=lab, factor_2011_2014_at_2y=f, OE_2015_2018_before=o2 / e2, OE_2015_2018_after=o2 / (e2 * f)))
pd.DataFrame(rec).to_csv('out/v6_t_women_recal.csv', index=False)
pd.set_option('display.width', 260)
print(R[['period', 'sex', 'comparison', 'n', 'deaths_within_tau', 'OE_agesex', 'OE_agesex_lo', 'OE_agesex_hi', 'OE_en', 'OE_en_lo', 'OE_en_hi', 'ratio_en_vs_agesex', 'ratio_lo', 'ratio_hi']].round(3).to_string())
print(pd.DataFrame(rec).round(3).to_string())
