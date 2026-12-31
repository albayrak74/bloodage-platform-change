# G5 v21: common unsupervised harmonisation methods compared with the reference-group (adolescent) correction. Design fixed before any result was seen.
#  All methods map the 21 chemistry analytes (model scale, log for skewed) of adults 20-79 y in 2017-18 or 2021-23 to those of 2015-16:
#   per-cycle  mean and SD (weighted, age/sex-standardised mean), as in v19_scores.py
#   quantile   empirical quantile mapping, survey-weighted, per analyte; random ranks within ties (the first version mapped a tie to one value and did not reproduce the 2015-16 mean; kept as v21_alignment_v1_midties.py)
#   ComBat     location/scale with parametric empirical Bayes; covariates sex and age (linear and squared); 2015-16 as reference batch; survey weights not used, as usual
#   CORAL      weighted mean and covariance alignment (whitening with target, colouring with 2015-16 covariance)
#   C4 / C7    NCHS equations + adolescent steps (2021-23: C7)
#  Outcomes for BloodAge-EN and the gradient-boosted model: difference from 2015-16 in the mean and in the share >5 y older, and the change recovered after a known
#  change is added to the adults of the later cycle only (albumin lowered by the amount that raises BloodAge-EN by 1 y). Ideal: 0 without and +1 y with the added change.
import sys
NB5=int(sys.argv[1])
src=open('v19_combined.py').read().split('def everything(')[0].replace('NB4=int(sys.argv[1])','NB4=0'); exec(src)
CV=lambda X,w:np.cov(X.T,aweights=w)
def ms(d): z=model(d); return z[BIO].values.copy()
def back(d,X):
    z=d.copy()
    for j,c in enumerate(BIO): z[c]=np.exp(X[:,j]) if c in SKEW else X[:,j]
    return z
def quant(d,i):  # tied (rounded) results get random ranks within the tie (fixed seed), so that the mapped results reproduce the 2015-16 distribution
    X,R=ms(d),ms(i); wi,wd=i.w.values,d.w.values; O=X.copy(); rng=np.random.default_rng(7)
    for j in range(len(BIO)):
        a=np.lexsort((rng.random(len(X)),X[:,j])); u=np.empty(len(X)); u[a]=(np.cumsum(wd[a])-.5*wd[a])/wd.sum(); q=np.argsort(R[:,j]); F=np.cumsum(wi[q])/wi.sum(); O[:,j]=R[q,j][np.clip(np.searchsorted(F,u),0,len(q)-1)]
    return back(d,O)
def coral(d,i):
    X,R=ms(d),ms(i); md,mi=np.average(X,axis=0,weights=d.w),np.average(R,axis=0,weights=i.w)
    def pw(C,p): l,U=np.linalg.eigh(C); return (U*np.clip(l,1e-10,None)**p)@U.T
    return back(d,(X-md)@pw(CV(X,d.w.values),-.5)@pw(CV(R,i.w.values),.5)+mi)
def combat(d,i):
    X,R=ms(d),ms(i); cov=lambda q:np.column_stack([q.female.values,(q.RIDAGEYR.values-50)/10.,((q.RIDAGEYR.values-50)/10.)**2])
    n1,n0=len(X),len(R); Y_=np.vstack([R,X]); D_=np.column_stack([np.r_[np.ones(n0),np.zeros(n1)],np.r_[np.zeros(n0),np.ones(n1)],np.vstack([cov(i),cov(d)])]); B=np.linalg.lstsq(D_,Y_,rcond=None)[0]
    base=B[0]+D_[:,2:]@B[2:]; res0=(Y_-D_@B)[:n0]; s=np.sqrt((res0**2).mean(0)); Z=((Y_-base)/s)[n0:]
    g,dl=Z.mean(0),Z.var(0,ddof=1); gb,t2=g.mean(),g.var(ddof=1); m,v=dl.mean(),dl.var(ddof=1); a,b=(2*v+m*m)/v,(m*v+m**3)/v; gs,ds=g.copy(),dl.copy()
    for _ in range(200):
        gn=(n1*t2*g+ds*gb)/(n1*t2+ds); dn=(b+.5*((Z-gn)**2).sum(0))/(n1/2+a-1); e=max(np.abs(gn-gs).max(),np.abs(dn-ds).max()); gs,ds=gn,dn
        if e<1e-8: break
    return back(d,(Z-gs)/np.sqrt(ds)*s+base[n0:])
def al(g,ys):
    s_=ystep(ys); i=g['I']; r={}; b={m:(smean(i['m_'+m].values,i.w.values,i),100*smean((i['m_'+m].values>CUT[m]+5)*1.,i.w.values,i)) for m in ('EN','GB')}
    for per,k in (('2017-18','J'),('2021-23','L')):
        for lab,add in (('observed',0),('added +1 y',DALB)):
            d=g[k].copy(); d['LBXSAL']=d.LBXSAL+add
            V={'as measured':d,'per-cycle':percyc(d,i),'quantile':quant(d,i),'CORAL':coral(d,i),'ComBat':combat(d,i),'reference group':ycorr(bridge(d if k=='J' else inv_ne(d)),s_,NB9)}
            for l,x in V.items():
                q={'EN':meas3(x)['EN'],'GB':gbgap(x)}
                for m in q: r[(per,lab,l,m,'mean')]=smean(q[m],d.w.values,d)-b[m][0]; r[(per,lab,l,m,'older5')]=100*smean((q[m]>CUT[m]+5)*1.,d.w.values,d)-b[m][1]
        for l in V:
            for m in ('EN','GB'): r[(per,'recovered',l,m,'mean')]=r[(per,'added +1 y',l,m,'mean')]-r[(per,'observed',l,m,'mean')]
    return r
if __name__=='__main__':
    r0=al(G,YS); rng=np.random.default_rng(2101); BS=[]
    IG={k:{key:ix.values for key,ix in g.groupby(['SDMVSTRA','SDMVPSU']).groups.items()} for k,g in G.items()}
    IY={(k,s_,p_):ix.values for (k,s_,p_),ix in YS.groupby(['cycle','SDMVSTRA','SDMVPSU']).groups.items()}
    for n_ in range(NB5):
        sel={}; yy=[]
        for k in 'IJL':
            S={}; a_=[]
            for s_,p_ in IG[k]: S.setdefault(s_,[]).append(p_)
            for s_,ps in S.items():
                for p_ in rw_pick(rng,sorted(ps)): a_.append(IG[k][(s_,p_)]); yy.append(IY.get((k,s_,p_),np.array([],int)))
            sel[k]=G[k].iloc[np.concatenate(a_)].reset_index(drop=True)
        BS.append(al(sel,YS.iloc[np.concatenate(yy)].reset_index(drop=True)))
    R=pd.DataFrame([dict(zip(['period','data','method','measure','stat'],k),value=v,**({'lo':np.percentile([b[k] for b in BS],2.5),'hi':np.percentile([b[k] for b in BS],97.5)} if BS else {})) for k,v in r0.items()])
    R.to_csv(f'out/v21_t_alignment{"" if NB5>=300 else "_test"}.csv',index=False); pd.set_option('display.width',200,'display.max_rows',500); print(R.round(2).to_string())
