# example: anion gap in adults aged 20-79 years, survey-weighted (not age-standardised), before and after correction
import pandas as pd, sys, warnings; warnings.filterwarnings('ignore')
from nhanes_chem import correct
P=sys.argv[1]  # folder with DEMO_I/J/L.xpt and BIOPRO_I/J/L.xpt
def get(k):
    d=pd.read_sas(f'{P}/DEMO_{k}.xpt',format='xport').merge(pd.read_sas(f'{P}/BIOPRO_{k}.xpt',format='xport'),on='SEQN'); return d[d.RIDAGEYR.between(20,79)&(d.RIDEXPRG!=1)]
def gap(d): v=d.LBXSNASI-d.LBXSCLSI-d.LBXSC3SI; k=v.notna(); return (v[k]*d.WTMEC2YR[k]).sum()/d.WTMEC2YR[k].sum()
print('2015-2016 as measured  %.1f mmol/L'%gap(get('I')))
for c,k in (('2017-2018','J'),('2021-2023','L')):
    d=get(k); print(c,'as measured  %.1f, corrected  %.1f mmol/L'%(gap(d),gap(correct(d,c))))
