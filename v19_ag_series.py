# weighted, standardised mean anion gap by cycle in adults and adolescents (descriptive), and share >16 in adults
import sys; sys.argv=['x','0']
exec(open('v18_adolescent.py').read().split('r0, MU = allst(YT, AT)')[0])
rng=np.random.default_rng(1903); o=[]
SRC={'adults':(AD,WA),'adolescents':(Y,WY)}
def prep_(Dt): 
    d=Dt.assign(AG=Dt.LBXSNASI-Dt.LBXSCLSI-Dt.LBXSC3SI); d['hi']=(d.AG>16)*100.; d.loc[d.AG.isna(),'hi']=np.nan; return d.reset_index(drop=True)
for n,(Dt,W) in SRC.items():
    d=prep_(Dt); M=cm(d,W,['AG','hi']); IX={k:{q:ix.values for q,ix in g.groupby(['SDMVSTRA','SDMVPSU']).groups.items()} for k,g in d.groupby('cycle')}; B=[]
    for i in range(500):
        ii=[]
        for k,gr in IX.items():
            S={}
            for s_,p_ in gr: S.setdefault(s_,[]).append(p_)
            for s_,ps in S.items(): ii+= [gr[(s_,p_)] for p_ in rw_pick(rng,sorted(ps))]
        B.append(cm(d.iloc[np.concatenate(ii)],W,['AG','hi']).stack())
    B=pd.DataFrame(B); R_=pd.DataFrame({'value':M.stack(),'lo':B.quantile(.025),'hi':B.quantile(.975)}); R_['group']=n; o.append(R_)
R=pd.concat(o); R.index.names=['cycle','item']; R.to_csv('out/v19_ag_series.csv'); print(R.round(2).to_string())
