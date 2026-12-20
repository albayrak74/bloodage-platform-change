# G5 v17: which analytes carry the part of the 2015-16 -> 2017-18 change in BloodAge-EN that remains after the NCHS bridging equations and
# published mean differences? Age- and sex-standardised (unweighted, as in Table 3) mean contribution of each analyte, in years, 2017-18 after
# conversion minus 2015-16; adults 20-79 years. Also the share > 5 years older in 2017-18 when, in addition, the four electrolytes are set to
# their 2015-16 standardised level (descriptive decomposition, not a correction).
import sys, io, contextlib, warnings; warnings.filterwarnings('ignore')
sys.argv = ['v13_measures.py', '1']
with contextlib.redirect_stdout(io.StringIO()): exec(open('v13_measures.py').read())
D, W = prep(A, True)
I = D[D.cycle == 'I']; J = D[D.cycle == 'J']; Jc = pct(bridge(J))
def cmean_contrib(d):
    Y = contrib_years(d); Y['female'] = d.female.values; Y['agegrp'] = d.agegrp.values
    m = Y.groupby(['female', 'agegrp'], observed=True)[MARK].mean(); w = W.reindex(m.index).fillna(0); return m.mul(w, axis=0).sum() / w.sum()
cI, cJ, cJc = cmean_contrib(I), cmean_contrib(J), cmean_contrib(Jc)
R = pd.DataFrame({'as_measured': cJ - cI, 'after_bridging_and_published_differences': cJc - cI}).sort_values('after_bridging_and_published_differences', key=abs, ascending=False)
R.loc['TOTAL'] = R.sum(); R.loc['electrolytes (Na, K, Cl, HCO3)'] = R.loc[['LBXSNASI', 'LBXSKSI', 'LBXSCLSI', 'LBXSC3SI']].sum()
R.loc['CBC indices'] = R.loc[CBC].sum(); R.loc['other chemistry'] = R.loc['TOTAL'] - R.loc['electrolytes (Na, K, Cl, HCO3)'] - R.loc['CBC indices']
R.to_csv('out/v17_t_residual.csv'); print(R.round(2).head(12).to_string()); print(R.round(2).tail(4).to_string())
