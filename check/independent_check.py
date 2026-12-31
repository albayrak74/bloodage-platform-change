# Independent recalculation from the raw NHANES files; shares no code with v18/v19 scripts. Corrections come from the released tool.
import sys; sys.path.insert(0,'../nhanes_chem')
import pandas as pd, numpy as np, json, xgboost as xgb, warnings; warnings.filterwarnings('ignore')
from nhanes_chem import correct, COEF
R='../data/'; rd=lambda f:pd.read_sas(R+f+'.xpt',format='xport')
F={'1999-2000':('DEMO','LAB18','LAB25'),'2001-2002':('DEMO_B','L40_B','L25_B'),'2003-2004':('DEMO_C','L40_C','L25_C')}
for y,s in zip(['2005-2006','2007-2008','2009-2010','2011-2012','2013-2014','2015-2016','2017-2018','2021-2023'],'DEFGHIJL'): F[y]=(f'DEMO_{s}',f'BIOPRO_{s}',f'CBC_{s}')
F['2017-2020']=('P_DEMO','P_BIOPRO','P_CBC')
CH=list(COEF.index); CB='LBXWBCSI LBXLYPCT LBXMOPCT LBXNEPCT LBXEOPCT LBXBAPCT LBXRBCSI LBXHGB LBXHCT LBXMCVSI LBXMCHSI LBXMC LBXRDW LBXPLTSI LBXMPSI'.split(); AN=CH+CB
def load(y):
    a,b,c=F[y]; d,b,c=rd(a),rd(b),rd(c); b=b.rename(columns={v.replace('LBX','LBD'):v for v in CH if v not in b})
    x=d.merge(b[['SEQN']+CH],on='SEQN').merge(c[['SEQN']+CB],on='SEQN')
    wt='WTMEC4YR' if y in('1999-2000','2001-2002') else 'WTMECPRP' if y=='2017-2020' else 'WTMEC2YR'
    x=x.assign(w=x[wt],age=x.RIDAGEYR,fem=x.RIAGENDR==2,y=y)
    if 'RIDEXPRG' in x: x=x[x.RIDEXPRG!=1]
    if y=='1999-2000': x['LBXSCR']=1.013*x.LBXSCR+.147
    if y=='2005-2006': x['LBXSCR']=.978*x.LBXSCR-.016
    x=x[(x[AN].notna().sum(axis=1)>=30)&(x.w>0)&(x.age>=12)]
    return x[['SEQN','y','w','age','fem','SDMVSTRA','SDMVPSU']+AN]
X=pd.concat([load(y) for y in F],ignore_index=True)
ad=X[X.age>=20].copy(); yo=X[X.age<20].copy(); main=[y for y in F if y not in('2017-2020','2021-2023')]
der=ad[ad.y.isin(main[:6])]
for s in (False,True): ad.loc[ad.fem==s,AN]=ad.loc[ad.fem==s,AN].fillna(der[der.fem==s][AN].median())
ad=ad[ad.age<80]; ad['g']=pd.cut(ad.age,[19,39,59,79]).astype(str)+ad.fem.astype(str); yo['g']=(yo.age>15).astype(str)+yo.fem.astype(str)
sw={n:d[d.y.isin(main)].g.value_counts(normalize=True) for n,d in(('a',ad),('y',yo))}
def std(v,d,n):  # direct standardisation, weighted
    k=np.isfinite(v); z=pd.DataFrame({'g':d.g.values,'w':d.w.values*k,'x':np.where(k,v,0)*d.w.values}).groupby('g').sum(); return float((z.x/z.w*sw[n]).sum())
AG=lambda d:(d.LBXSNASI-d.LBXSCLSI-d.LBXSC3SI).values
M=json.load(open('../bloodage_en_model.json')); lg=lambda d:d.assign(**{c:np.log(d[c].clip(lower=.1)) for c in M['log_transformed']})
def en(d):
    z=lg(d).assign(RIDAGEYR=d.age,female=d.fem*1.); lp=sum(M['beta'][c]*(z[c]-M['mean'][c])/M['sd'][c] for c in M['cols']); r=lambda k:np.where(d.fem,M['ref_models']['1'][k],M['ref_models']['0'][k])
    return (50+(np.log(M['H0']['10'])+lp-np.log(r('H0_10y_at_age50')))/r('b')-d.age).values
def pheno(d):  # Levine 2018, SI units; log CRP (mg/dL) held at sex-specific medians
    crp=np.where(d.fem,-1.35,-1.77); xb=-19.907-.0336*d.LBXSAL*10+.0095*d.LBXSCR*88.4+.1953*d.LBXSGL*.0555+.0954*crp-.0120*d.LBXLYPCT+.0268*d.LBXMCVSI+.3306*d.LBXRDW+.00188*d.LBXSAPSI+.0554*d.LBXWBCSI+.0804*d.age
    m=1-np.exp(-np.exp(xb)*(np.exp(120*.0076927)-1)/.0076927); return (141.50225+np.log(-.00553*np.log(1-m))/.090165-d.age).values
P8=['LBXSAL','LBXSCR','LBXSGL','LBXLYPCT','LBXMCVSI','LBXRDW','LBXSAPSI','LBXWBCSI']; dr=lg(ad.assign()[ad.y.isin(main[:6])]); K={}
G=xgb.Booster(); G.load_model('../gb_final.json')
def gb(d): z=d.assign(RIDAGEYR=d.age,female=d.fem*1)[G.feature_names].astype(float); return G.predict(xgb.DMatrix(z),output_margin=True)/np.where(d.fem,M['ref_models']['1']['b'],M['ref_models']['0']['b'])-d.age.values
MS={'EN':en,'PA':pheno,'GB':gb}
def wmed(v,w): o=np.argsort(v); c=np.cumsum(w[o]); return v[o][np.searchsorted(c,c[-1]/2)]
b=ad[ad.y.isin(main[3:6])]; cut={m:wmed(f(b),b.w.values)+5 for m,f in MS.items()}
def steps(yy):  # adolescent steps on the model scale, re-estimated
    q=yy.assign(**{c:np.log(yy[c].clip(lower=.1)) for c in CH if COEF.adolescent_form[c]=='divide'}); return {c:std(q[q.y=='2017-2018'][c].values,q[q.y=='2017-2018'],'y')-std(q[q.y=='2015-2016'][c].values,q[q.y=='2015-2016'],'y') for c in CH}
import nhanes_chem as T
def settool(s):
    for c,v in s.items(): T.COEF.loc[c,'adolescent_step']=np.exp(v) if COEF.adolescent_form[c]=='divide' else v
out=[]
def res(ad,yo,ser=True):
    r={}
    if ser:
        for y in F:
            for n,d in(('adults',ad),('adolescents',yo)): e=d[d.y==y]; v=AG(e); r['AG series',y,n]=std(v,e,n[0] if n=='adults' else 'y'); r['AG >16 series',y,n]=100*std(np.where(np.isnan(v),np.nan,v>16),e,'a' if n=='adults' else 'y')
    settool(steps(yo)); i=ad[ad.y=='2015-2016']; hi=lambda d:100*std((d.LBXSNASI.round()-d.LBXSCLSI.round()-d.LBXSC3SI.round()>16).values*1.,d,'a')
    r0=(std(AG(i),i,'a'),hi(i)); bi={m:f(i) for m,f in MS.items()}
    for y in('2017-2018','2021-2023'):
        e=ad[ad.y==y]
        for m_ in('published','adolescent','recommended'):
            c=correct(e,y,m_); r['AG change',y,m_]=std(AG(c),c,'a')-r0[0]; r['AG >16 change',y,m_]=hi(c)-r0[1]
            if m_=='recommended':
                for m,f in MS.items(): v=f(c); r['mean change',y,m]=std(v,c,'a')-std(bi[m],i,'a'); r['older change',y,m]=100*(std((v>cut[m])*1.,c,'a')-std((bi[m]>cut[m])*1.,i,'a'))
    return r
if __name__=='__main__':
    r0=res(ad,yo)
    # delete-one-PSU jackknife (JKn) instead of the bootstrap
    U=X[X.y.isin(['2015-2016','2017-2018','2021-2023'])][['SDMVSTRA','SDMVPSU']].drop_duplicates(); nh=U.groupby('SDMVSTRA').size(); var={k:0 for k in r0 if 'series' not in k[0]}
    A3,Y3=[d[d.y.isin(['2015-2016','2017-2018','2021-2023'])] for d in(ad,yo)]
    for s,p in U.values:
        n=nh[s]
        def dp(d): k=(d.SDMVSTRA==s); d=d[~(k&(d.SDMVPSU==p))]; return d.assign(w=np.where(d.SDMVSTRA==s,d.w*n/(n-1),d.w))
        q=res(dp(A3),dp(Y3),False)
        for k in var: var[k]+=(n-1)/n*(q[k]-r0[k])**2
    settool(steps(yo))
    pd.DataFrame([dict(stat=k[0],period=k[1],item=k[2],value=v,lo=v-1.96*np.sqrt(var[k]) if k in var else np.nan,hi=v+1.96*np.sqrt(var[k]) if k in var else np.nan) for k,v in r0.items()]).to_csv('independent_check.csv',index=False)
    print(len(ad[ad.y.isin(main)]),yo.y.value_counts().to_dict())
