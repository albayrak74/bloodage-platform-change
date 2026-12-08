import pandas as pd, numpy as np, json
from common import *
from sklearn.linear_model import LogisticRegression
S = pd.read_pickle('out/scores.pkl'); MJ = json.load(open('out/bloodage_en_model.json'))
bref = {s: MJ['ref_models'][str(s)]['b'] for s in (0, 1)}; H0ref = {s: MJ['ref_models'][str(s)]['H0_10y_at_age50'] for s in (0, 1)}; H010 = MJ['H0']['10']
b = np.where(S.female == 1, bref[1], bref[0]); h = np.where(S.female == 1, H0ref[1], H0ref[0])
S['BA_en'] = 50 + (np.log(H010) + S.en - np.log(h)) / b      # analytic (no clipping)
S['BA_en_oof'] = np.where(S.set == 'DER', 50 + (np.log(H010) + S.oof_en - np.log(h)) / b, np.nan)  # approx (fold baseline differs slightly)
S['w'] = np.nan
for k in ('DER', 'V1', 'V2'):
    m = S.set == k; S.loc[m, 'w'] = svyw(S[m]).values
# inclusion-probability weights among all eligible participants (blood results available or not)
A = pd.read_pickle('out/p7_all.pkl'); A['set'] = np.where(A.cycle.isin(list('ABCDEF')), 'DER', np.where(A.cycle.isin(['G', 'H']), 'V1', 'V2'))
X = pd.get_dummies(pd.DataFrame({'age': A.RIDAGEYR, 'age2': A.RIDAGEYR ** 2, 'female': A.female, 'race': A.RIDRETH1.astype(str), 'cyc': A.cycle,
                                  'pir': A.INDFMPIR.fillna(A.INDFMPIR.median()), 'pirna': A.INDFMPIR.isna().astype(int), 'srh': A.srh_poor.fillna(0), 'cvd': A.cvd.fillna(0),
                                  'can': A.cancer.fillna(0), 'dia': A.diabetes.fillna(0)}), columns=['race', 'cyc'], dtype=float)
lr = LogisticRegression(max_iter=2000).fit(X, A.included); A['p_incl'] = lr.predict_proba(X)[:, 1]
S = S.merge(A[['SEQN', 'cycle', 'p_incl']], on=['SEQN', 'cycle'], how='left')
inc = A.groupby('set').apply(lambda g: pd.Series({'eligible': len(g), 'included': int(g.included.sum()), 'mort_rate_incl_per1000py': 1000 * g[g.included == 1].dead.sum() / g[g.included == 1].fu_m.div(12).sum(),
                                                  'mort_rate_excl_per1000py': 1000 * g[g.included == 0].dead.sum() / g[g.included == 0].fu_m.div(12).sum(),
                                                  'excl_age_mean': g[g.included == 0].RIDAGEYR.mean(), 'incl_age_mean': g[g.included == 1].RIDAGEYR.mean(),
                                                  'excl_black_pct': 100 * (g[g.included == 0].RIDRETH1 == 4).mean(), 'incl_black_pct': 100 * (g[g.included == 1].RIDRETH1 == 4).mean()}))
inc.to_csv('out/t_inclusion.csv'); print(inc.round(2))
cols = ['SEQN', 'set', 'cycle', 'SDMVPSU', 'SDMVSTRA', 'w', 'p_incl', 'RIDAGEYR', 'female', 'RIDRETH1', 'smoke', 'BMXBMI', 'INDFMPIR', 'cvd', 'cancer', 'diabetes', 'ckd', 'liver', 'copd',
        'htn_sr', 'n_rx', 'diuretic', 'statin', 'adl_diff', 'mob_diff', 'srh_poor', 'DSST', 'fu_y', 'dead', 'death_heart', 'death_cancer', 'BA_en', 'BA_en_oof', 'BA_gb', 'oof_BA_gb', 'PhenoAge', 'kdm', 'oof_kdm', 'FI_lab', 'en', 'gb', 'oof_en']
S[cols].to_csv('out/forR.csv', index=False); print(S[cols].describe().T[['count', 'mean']].round(2).to_string())
