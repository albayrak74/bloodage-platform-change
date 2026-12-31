# G5 v19, combined correction for 2021-23 (chosen after the other results were known): inverse 2021 equations except electrolytes, then C4.
# Based on v19_scores.py: (a) clinical scores, (b) transfer of the adolescent factors, (c) per-cycle standardisation. Definitions fixed before any result was seen:
#  scores in adults 20-79 y: anion gap Na-Cl-HCO3, mmol/L (high: >16); albumin-adjusted calcium Ca+0.8*(4-Alb), mg/dL (high: >10.2);
#  FIB-4 = age*AST/(platelets*sqrt(ALT)) (>=1.30 and >=2.67); eGFR CKD-EPI 2021 (<60). Same corrections as v18 (C1, C2, C3, C5).
#  transfer: chemistry step 2015-16 -> 2017-18 by adult age group (20-39, 40-59, 60-79) and, per analyte, in the lower and upper half of the
#  weighted distribution within sex x age strata (model scale, SD of adults 2005-2010); change in the measures after C3 by age group.
#  per-cycle: each chemistry analyte standardised within cycle to the 2015-16 mean and SD; a real change of +1 year (albumin) is added to 2017-18 adults only.
import sys
NB4=int(sys.argv[1])
exec(open('v18_correction.py').read().split('KEEP = [')[0].replace('NB2 = int(sys.argv[1]) if len(sys.argv) > 1 else 500','NB2=0'))
def inv_fwd(d):
    d=d.copy()
    for c,(a_,b_) in FWD.items(): d[c]=(d[c]-a_)/b_
    return d
def scores(d):
    age=d.RIDAGEYR.values.astype(float); f=d.female.values==1; cr=d.LBXSCR.clip(lower=.05).values
    k=np.where(f,.7,.9); al=np.where(f,-.241,-.302)
    return {'AG':(d.LBXSNASI-d.LBXSCLSI-d.LBXSC3SI).values,'cCa':(d.LBXSCA+.8*(4-d.LBXSAL)).values,
      'lnFIB4':np.log(age*d.LBXSASSI.clip(lower=1).values/(d.LBXPLTSI.values*np.sqrt(d.LBXSATSI.clip(lower=1).values))),
      'eGFR':142*np.minimum(cr/k,1)**al*np.maximum(cr/k,1)**-1.2*.9938**age*np.where(f,1.012,1)}
CUTS=[('AG','>16',lambda v:v>16),('cCa','>10.2',lambda v:v>10.2+1e-6),('lnFIB4','>=1.30',lambda v:v>=np.log(1.3)),('lnFIB4','>=2.67',lambda v:v>=np.log(2.67)),('eGFR','<60',lambda v:v<60)]
KEEP=['RIDAGEYR','female','agegrp','w','SDMVSTRA','SDMVPSU','cycle']+MARK+['m_'+m for m in MS]
G={k:D.loc[D.cycle==k,KEEP].reset_index(drop=True) for k in 'IJL'}
YR=Y[Y.cycle.isin(['I','J'])].reset_index(drop=True); YS=YT[YT.cycle.isin(['I','J'])].reset_index(drop=True); assert len(YR)==len(YS)
AGS=list(G['I'].agegrp.unique()); AGS.sort(); print(AGS)
def summ(d,x=None):
    s=scores(d if x is None else x); w=d.w.values; r={}
    for k,v in s.items(): r[(k,'mean')]=smean(v,w,d)
    q=d if x is None else x; s['AG']=(q.LBXSNASI.round()-q.LBXSCLSI.round()-q.LBXSC3SI.round()).values  # share: electrolytes in whole numbers, as reported
    for k,l,fn in CUTS: r[(k,l)]=100*smean(fn(s[k])*1.,w,d)
    return r
def ysm(yr):
    s=scores(yr); r={}
    for k in ('AG','cCa','lnFIB4'):
        ok=np.isfinite(s[k]); g=pd.DataFrame({'v':np.where(ok,s[k],0)*yr.w.values,'w':ok*yr.w.values,'f':yr.female.values,'a':yr.agegrp.values}).groupby(['f','a']).sum(); t=WY.reindex(g.index); r[k]=float((g.v/g.w*t).sum()/t.sum())
    return r
TRX={}
def model(d): z=d.copy(); z[MARK]=tr(d)[MARK]; return z
def halves(z):  # mean of lower and upper half within strata, standardised
    out={}
    for c in BIO:
        lo=hi=T=0
        for key,ix in z.groupby(['female','agegrp']).indices.items():
            v=z[c].values[ix]; w=z.w.values[ix]; ok=~np.isnan(v); v,w=v[ok],w[ok]; o=np.argsort(v,kind='stable'); v,w=v[o],w[o]; cw_=np.cumsum(w)-w; H=w.sum()/2
            wl=np.clip(H-cw_,0,w); wh=w-wl; t=WA.get(key,0); lo+=t*np.sum(v*wl)/wl.sum(); hi+=t*np.sum(v*wh)/wh.sum(); T+=t
        out[c]=(lo/T,hi/T)
    return out
def agesteps(zi,zj):
    r={}
    for a_ in AGS:
        m=[]
        for z in (zi,zj):
            q=z[z.agegrp==a_]; X=q[BIO].values; w=q.w.values[:,None]; ok=~np.isnan(X); S=0;T=0
            for f in (0,1):
                e=q.female.values==f; mu=(np.where(ok,X,0)*w)[e].sum(0)/(ok*w)[e].sum(0); t=WA.get((f,a_)); S=S+t*mu; T+=t
            m.append(S/T)
        s_=pd.Series(m[1]-m[0],index=BIO)
        for k,v in YR_.items(): r[('age step',a_,k,'chemistry')]=float((s_*v[BIO]).sum())
    return r
def sub(v,w,d,a_): e=(d.agegrp==a_).values; return smean(v[e],w[e],d[e])
def percyc(dj,di):
    z=dj.copy(); a_,b_=model(di),model(dj)
    for c in BIO:
        mi,mj=smean(a_[c].fillna(a_[c].mean()).values,di.w.values,di),smean(b_[c].fillna(b_[c].mean()).values,dj.w.values,dj)
        si=np.sqrt(np.cov(a_[c].fillna(a_[c].mean()),aweights=di.w)); sj=np.sqrt(np.cov(b_[c].fillna(b_[c].mean()),aweights=dj.w))
        v=(b_[c]-mj)/sj*si+mi; z[c]=np.exp(v) if c in SKEW else v
    return z
DALB=1/YEN['LBXSAL']
ELS=['LBXSNASI','LBXSKSI','LBXSCLSI','LBXSC3SI']
import xgboost as xgb
GB=xgb.Booster(); GB.load_model('gb_final.json'); FN=GB.feature_names
def gbgap(d): return GB.predict(xgb.DMatrix(d[FN].astype(float)),output_margin=True)/np.where(d.female.values==1,bref[1],bref[0])-d.RIDAGEYR.values
D['m_GB']=gbgap(D); e_=D.cycle.isin(list('DEF')); CUT['GB']=wmed(D.loc[e_,'m_GB'].values,D.loc[e_,'w'].values); M4=['EN','KDM','PA','GB']
KEEP=KEEP+['m_GB']; G={k:D.loc[D.cycle==k,KEEP].reset_index(drop=True) for k in 'IJL'}
def inv_ne(d):
    d=d.copy()
    for c,(a_,b_) in FWD.items():
        if c not in ELS: d[c]=(d[c]-a_)/b_
    return d
def everything(g,yr,ys):
    s_=ystep(ys); b=summ(g['I']); d=g['L']; r={}; x=ycorr(bridge(inv_ne(d)),s_,NB9)
    for q,v in summ(d,x).items(): r[('score change','2021-23','C7')+q]=v-b[q]
    q=meas3(x); q['GB']=gbgap(x)
    for m in M4:
        y=g['I']['m_'+m].values
        r[('mean change','2021-23','C7',m,'')]=smean(q[m],d.w.values,d)-smean(y,g['I'].w.values,g['I']); r[('older5 change','2021-23','C7',m,'')]=100*(smean((q[m]>CUT[m]+5)*1.,d.w.values,d)-smean((y>CUT[m]+5)*1.,g['I'].w.values,g['I']))
    return r
r0=everything(G,YR,YS); rng=np.random.default_rng(1902)
IG={k:{key:ix.values for key,ix in g.groupby(['SDMVSTRA','SDMVPSU']).groups.items()} for k,g in G.items()}
IY={(k,s_,p_):ix.values for (k,s_,p_),ix in YS.groupby(['cycle','SDMVSTRA','SDMVPSU']).groups.items()}; BS=[]
for i in range(NB4):
    sel={}; yy=[]
    for k in 'IJL':
        S={}; a_=[]
        for s_,p_ in IG[k]: S.setdefault(s_,[]).append(p_)
        for s_,ps in S.items():
            for p_ in rw_pick(rng,sorted(ps)): a_.append(IG[k][(s_,p_)]); yy.append(IY.get((k,s_,p_),np.array([],int)))
        sel[k]=G[k].iloc[np.concatenate(a_)].reset_index(drop=True)
    yy=np.concatenate(yy); BS.append(everything(sel,YR.iloc[yy].reset_index(drop=True),YS.iloc[yy].reset_index(drop=True)))
R=pd.DataFrame([dict(zip(['stat','a','b','c','d'],list(k)+['']*(5-len(k))),value=v,lo=np.nanpercentile([b[k] for b in BS],2.5),hi=np.nanpercentile([b[k] for b in BS],97.5)) for k,v in r0.items()])
R.to_csv(f'out/v19_t_combined{"" if NB4>=300 else "_test"}.csv',index=False)
pd.set_option('display.width',200,'display.max_rows',500); print(R.round(3).to_string())
