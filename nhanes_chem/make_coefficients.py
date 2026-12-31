# builds coefficients.csv from the published NCHS equations and the adolescent steps (v18_t_factors.csv)
import pandas as pd, numpy as np, sys
sys.path.insert(0,'..')
from v13_helpers import BRIDGE_J, NCHS_PCT
FWD={'LBXSAPSI':(-0.6745,1.106),'LBXSATSI':(1.477,0.9663),'LBXSBU':(-0.09197,0.9798),'LBXSC3SI':(-1.341,0.9788),'LBXSCLSI':(-9.942,1.088),'LBXSGL':(0.8089,1.034),'LBXSGTSI':(-1.031,1.059),'LBXSIR':(1.693,1.008),'LBXSKSI':(-0.2283,1.083),'LBXSLDSI':(-2.513,1.021),'LBXSNASI':(-60.07,1.432),'LBXSTB':(-0.01772,0.9881),'LBXSTR':(0.8567,1.012)}
U=dict(LBXSAL='g/dL',LBXSCR='mg/dL',LBXSGL='mg/dL',LBXSAPSI='U/L',LBXSUA='mg/dL',LBXSBU='mg/dL',LBXSTP='g/dL',LBXSCH='mg/dL',LBXSTR='mg/dL',LBXSGTSI='U/L',LBXSATSI='U/L',LBXSASSI='U/L',LBXSLDSI='U/L',LBXSTB='mg/dL',LBXSCA='mg/dL',LBXSPH='mg/dL',LBXSNASI='mmol/L',LBXSKSI='mmol/L',LBXSCLSI='mmol/L',LBXSC3SI='mmol/L',LBXSIR='ug/dL')
F=pd.read_csv('../results/v18_t_factors.csv').set_index('marker'); o=[]
for m,r in F.iterrows():
    mult=r.form=='multiplicative'; k=(lambda z:1+z/100) if mult else (lambda z:z)
    ty,b,a=BRIDGE_J.get(m,('',np.nan,np.nan)); fa,fb=FWD.get(m,(np.nan,np.nan))
    o.append(dict(variable=m,analyte=r['name'],unit=U[m],eq2017_scale={'lin':'linear','log10':'log10','':''}[ty],eq2017_slope=b,eq2017_intercept=a,published_diff_pct=NCHS_PCT.get(m,np.nan),
      eq2021_slope=fb,eq2021_intercept=fa,adolescent_form='divide' if mult else 'subtract',adolescent_step=float('%.6g'%k(r.adolescent)),adolescent_lo=float('%.4g'%k(r.lo)),adolescent_hi=float('%.4g'%k(r.hi))))
pd.DataFrame(o).to_csv('coefficients.csv',index=False)
