# G5 v18, after internal review: (a) full NCHS chain for 2021-23 (inverse 2021 equations, 2017 equations, published differences), (b) 2013-2016 instead of
# 2015-2016 as reference, (c) the gradient-boosted model (nonlinear) with the same corrections. Design as v18_correction.py.
import sys
NB3=int(sys.argv[1]); 
exec(open('v18_correction.py').read().split('KEEP = [')[0].replace('NB2 = int(sys.argv[1]) if len(sys.argv) > 1 else 500','NB2=0'))
import xgboost as xgb
GB=xgb.Booster(); GB.load_model('gb_final.json'); FN=GB.feature_names; print(FN[:5],len(FN))
def inv_fwd(d):
    d=d.copy()
    for c,(a_,b_) in FWD.items(): d[c]=(d[c]-a_)/b_
    return d
bs=np.where(np.array([0,1])==1,bref[1],bref[0]) if not isinstance(bref,dict) else None
def gbgap(d):
    eta=GB.predict(xgb.DMatrix(d[FN].astype(float)),output_margin=True); return eta/np.where(d.female.values==1,bref[1],bref[0])-d.RIDAGEYR.values
def m4(x): q=meas3(x); q['GB']=gbgap(x); return q
M4=['EN','KDM','PA','GB']; D['m_GB']=gbgap(D)
CUT['GB']=wmed(D.loc[D.cycle.isin(list('DEF')),'m_GB'].values,D.loc[D.cycle.isin(list('DEF')),'w'].values)
KEEP=['RIDAGEYR','female','agegrp','w','SDMVSTRA','SDMVPSU','cycle']+MARK+['m_'+m for m in M4]
G={k:D.loc[D.cycle==k,KEEP].reset_index(drop=True) for k in 'HIJL'}
YS=YT[YT.cycle.isin(list('HIJ'))].reset_index(drop=True)
def ysteps(yt): M=cm(yt,WY,BIO); return {'2015-16':M.loc['J']-M.loc['I'],'2013-16':M.loc['J']-(M.loc['I']+M.loc['H'])/2}
ELS=['LBXSNASI','LBXSKSI','LBXSCLSI','LBXSC3SI']
def inv_ne(d):
    d=d.copy()
    for c,(a_,b_) in FWD.items():
        if c not in ELS: d[c]=(d[c]-a_)/b_
    return d
def st(q,d):
    w=d.w.values; return {m:(smean(q[m],w,d),100*smean((q[m]>CUT[m]+5)*1.,w,d)) for m in M4}
def run2(g,S):
    r={}; b={k:st({m:g[k]['m_'+m].values for m in M4},g[k]) for k in 'HI'}
    ref={'2015-16':b['I'],'2013-16':{m:tuple((np.array(b['H'][m])+np.array(b['I'][m]))/2) for m in M4}}
    for rn,z in ref.items():
        for m in M4: r[('older5',rn,'reference',m)]=z[m][1]
    for per,k in (('2017-18','J'),('2021-23','L')):
        d=g[k]; V={('any','as measured'):d,('any','C1'):bridge(d),('any','C2'):pct(bridge(d))}
        if k=='L': V[('any','C5 full NCHS chain')]=pct(bridge(inv_fwd(d))); V[('any','C6 full chain, equations only')]=bridge(inv_fwd(d))
        for rn,s_ in S.items(): V[(rn,'C3')]=ycorr(d,s_,BIO); V[(rn,'C4')]=ycorr(bridge(d),s_,NB9); V.update({(rn,'C7'):ycorr(bridge(inv_ne(d)),s_,NB9)} if k=='L' else {})
        for (rn,l),x_ in V.items():
            q=st(m4(x_),d)
            for rr in (ref if rn=='any' else [rn]):
                for m in M4: r[('mean change vs '+rr,per,l,m)]=q[m][0]-ref[rr][m][0]; r[('older5 change vs '+rr,per,l,m)]=q[m][1]-ref[rr][m][1]
    return r
s0=ysteps(YS); r0=run2(G,s0)
IG={k:{key:ix.values for key,ix in g.groupby(['SDMVSTRA','SDMVPSU']).groups.items()} for k,g in G.items()}
IY={(k,s_,p_):ix.values for (k,s_,p_),ix in YS.groupby(['cycle','SDMVSTRA','SDMVPSU']).groups.items()}
rng=np.random.default_rng(1820); BS=[]
for i in range(NB3):
    sel={}; yy=[]
    for k in 'HIJL':
        S={}; a_=[]
        for s_,p_ in IG[k]: S.setdefault(s_,[]).append(p_)
        for s_,ps in S.items():
            for p_ in rw_pick(rng,sorted(ps)): a_.append(IG[k][(s_,p_)]); yy.append(IY.get((k,s_,p_),np.array([],int)))
        sel[k]=G[k].iloc[np.concatenate(a_)].reset_index(drop=True)
    BS.append(run2(sel,ysteps(YS.iloc[np.concatenate(yy)].reset_index(drop=True))))
R=pd.DataFrame([dict(stat=k[0],period=k[1],data=k[2],measure=k[3],value=v,lo=np.percentile([b[k] for b in BS],2.5),hi=np.percentile([b[k] for b in BS],97.5)) for k,v in r0.items()]); R.to_csv('out/v19_t_robust.csv',index=False)
R['t']=R.value.round(1).astype(str)+' ('+R.lo.round(1).astype(str)+', '+R.hi.round(1).astype(str)+')'
print(R.pivot_table(index=['stat','period','data'],columns='measure',values='t',aggfunc='first').to_string())
