# 2021 upgrade in adults and adolescents: observed weighted chemistry change (years, BloodAge-EN/KDM/PhenoAge) 2017-Mar 2020 -> 2021-23 vs change predicted by the NCHS forward equations
import sys; sys.argv=['x','0']
exec(open('v18_adolescent.py').read().split('r0, MU = allst(YT, AT)')[0])
rng=np.random.default_rng(1821)
def fr(D):
    P=D[D.cycle=='P'].reset_index(drop=True); L=D[D.cycle=='L'].reset_index(drop=True); Q=P.copy(); Q[BIO]=fwd(P)[BIO]; o={}
    for k,X in (('P',P),('L',L),('Q',Q)): Z=X.copy(); Z[MARK]=tr(X)[MARK]; Z['cycle']='J' if k=='Q' else k; o[k]=Z
    return o
g={'adults':(fr(AD),WA),'adol':(fr(Y),WY)}
def st(o,W): M=cm(pd.concat([o['P'],o['L'],o['Q']],ignore_index=True),W,BIO); return M.loc['L']-M.loc['P'],M.loc['J']-M.loc['P']
def allr(F):
    r={}
    for n,(o,W) in F.items():
        ob,pr=st(o,W)
        for m,v in YR_.items(): r[(m,n,'observed')]=(ob*v[BIO]).sum(); r[(m,n,'predicted')]=(pr*v[BIO]).sum(); r[(m,n,'observed minus predicted')]=r[(m,n,'observed')]-r[(m,n,'predicted')]
        for c in ELY: r[('EN '+c,n,'observed minus predicted')]=((ob-pr)*YEN)[c]
        r[('EN electrolytes',n,'observed minus predicted')]=((ob-pr)*YEN)[ELY].sum()
    return pd.Series(r)
r0=allr(g); IX={(n,k):{q:ix.values for q,ix in o[k].groupby(['SDMVSTRA','SDMVPSU']).groups.items()} for n,(o,_) in g.items() for k in 'PL'}; B=[]
for i in range(1000):
    F={n:({},W) for n,(o,W) in g.items()}
    for k in 'PL':
        S={}
        for s,p in IX[('adults',k)]: S.setdefault(s,[]).append(p)
        pk=[(s,p) for s,ps in S.items() for p in rw_pick(rng,sorted(ps))]
        for n,(o,W) in g.items():
            ii=np.concatenate([IX[(n,k)].get(q,np.array([],int)) for q in pk]); F[n][0][k]=o[k].iloc[ii]
            if k=='P': F[n][0]['Q']=o['Q'].iloc[ii]
    B.append(allr(F))
B=pd.DataFrame(B); R=pd.DataFrame({'value':r0,'lo':B.quantile(.025),'hi':B.quantile(.975)}); R.index.names=['measure','group','stat']; R.to_csv('out/v18_t_upgrade2021.csv'); print(R.round(2).to_string())
x=pd.read_csv('out/v18_t_split_vs_survey.csv').set_index(['item','marker']).value
for n in ('adults','adol'):
    e=(x.loc[n+' excess']*SD10[BIO]*YEN[BIO]).sort_values(key=abs,ascending=False); e.index=[NAMES[i] for i in e.index]; print(n,e.round(2).head(9).to_dict(), 'bridged12',round((x.loc[n+' excess']*SD10[BIO]*YEN[BIO])[B12].sum(),2))
