# G5 v14: time trend 2005-2018 in the survey-weighted, age-sex-standardised mean gap; intervals across cycles (t distribution, regression residuals)
import pandas as pd, numpy as np; from scipy import stats
R = pd.read_csv('out/v14_t_consequences.csv'); C = ['2005-06','2007-08','2009-10','2011-12','2013-14','2015-16','2017-18']; x = np.array([2006,2008,2010,2012,2014,2016,2018.]); x = (x - x.mean()) / 10
X1 = np.column_stack([np.ones(7), x]); X2 = np.column_stack([X1, np.arange(7) >= 4, np.arange(7) == 6]).astype(float); out = []
for m in ['EN','PA','KDM']:
    q = R[(R.stat == 'mean') & (R.measure == m) & (R.data == 'as measured')].set_index('period').value; y = q[C].values
    for lab, X in [('linear trend only', X1), ('trend + level shifts at 2013-14 and 2017-18', X2)]:
        b, *_ = np.linalg.lstsq(X, y, rcond=None); df = 7 - X.shape[1]; V = ((y - X @ b) ** 2).sum() / df * np.linalg.inv(X.T @ X); t = stats.t.ppf(.975, df)
        for j, nm in enumerate(['intercept', 'trend per decade', 'shift 2013-14', 'shift 2017-18'][:X.shape[1]]):
            if j: out.append(dict(measure=m, model=lab, term=nm, value=b[j], lo=b[j] - t * V[j, j] ** .5, hi=b[j] + t * V[j, j] ** .5, df=df))
O = pd.DataFrame(out); O.to_csv('out/v14_t_trend.csv', index=False); print(O.round(2).to_string())
print(R[(R.stat.isin(['older5','older0','mean'])) & (R.period == '2017-18')].round(2).to_string()); print(R[(R.stat=='mean')&(R.data=='as measured')].round(2).to_string())
