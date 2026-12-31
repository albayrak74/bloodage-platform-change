# checks the tool against the analysis code and hand-calculated values; optional comparison with the R version
import sys, subprocess, shutil, os, tempfile; import numpy as np, pandas as pd
from nhanes_chem import correct, COEF
d=pd.DataFrame({'SEQN':[1,2,3],'LBXSAL':[4.0,3.5,np.nan],'LBXSNASI':[140.,138,142],'LBXSCLSI':[101.,99,104],'LBXSC3SI':[25.,27,22],'LBXSATSI':[20.,5,100],'LBXSAPSI':[70.,45,120],'LBXSGL':[95.,80,250],'LBXSTB':[.4,.6,1.2]}); d0=d.copy()
r=correct(d,'2017-2018')
assert abs(r.LBXSAL[0]-(1.044*4+.01128))<1e-12 and np.isnan(r.LBXSAL[2]) and (r.SEQN==d.SEQN).all()      # equation, missing kept, other columns kept
assert abs(r.LBXSNASI[0]-(140-1.35744))<1e-9 and abs(r.LBXSGL[0]-95/1.00705)<1e-9                           # adolescent step, subtracted / divided
assert abs(r.LBXSAPSI[0]-10**(1.001*np.log10(70)-.04294))<1e-9                                             # log10 equation
l=correct(d,'2021-2023'); assert (l.LBXSNASI==r.LBXSNASI).all()                                            # no 2021 equation for electrolytes
assert abs(l.LBXSATSI[0]-(1.013*(20-1.477)/.9663+2.688))<1e-9                                              # inverse 2021 equation first
p=correct(d,'2017-2018','published'); assert abs(p.LBXSCLSI[0]-101/(1-.014))<1e-9
e=correct(d,'2017-2018','equations'); assert (e.LBXSNASI==d.LBXSNASI).all()
assert d.equals(d0)                                                                                        # input not changed
for bad in (dict(cycle='2015-2016'),dict(cycle='2017-2018',method='x')):
    try: correct(d,**bad); raise SystemExit('no error raised')
    except ValueError: pass
if shutil.which('Rscript'):
    t=tempfile.mkdtemp(); rng=np.random.default_rng(1); m=pd.DataFrame({v:np.abs(rng.normal(50,15,400)) for v in COEF.index}); m.iloc[3,2]=np.nan; m.to_csv(t+'/i.csv',index=False)
    for c in ('2017-2018','2021-2023'):
        for k in ('equations','published','adolescent','recommended'):
            subprocess.run(['Rscript','-e',f'source("nhanes_chem.R"); write.csv(format(correct_nhanes(read.csv("{t}/i.csv"),"{c}","{k}"),digits=15),"{t}/o.csv",row.names=FALSE)'],check=True,cwd=os.path.dirname(os.path.abspath(__file__)))
            q=pd.read_csv(t+'/o.csv',skipinitialspace=True,na_values=['NA'],converters=None).replace(r'^\s*NA\s*$',np.nan,regex=True); x=correct(m,c,k); assert np.allclose(q.values.astype(float),x.values,rtol=1e-9,equal_nan=True),(c,k)
    print('R and Python agree')
print('all tests passed')
