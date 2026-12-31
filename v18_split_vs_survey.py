# NCHS-implied change evaluated in the same people (each group's own concentrations) vs the observed step, adults and adolescents, SD units; 1,000 PSU resamples
import sys; sys.argv=['x','0']
exec(open('v18_adolescent.py').read().split('r0, MU = allst(YT, AT)')[0])
rng=np.random.default_rng(1819)
def imp(raw,W):  # raw = raw-unit frame, cycle J: observed (cobas) minus converted to the DxC scale
    b=raw.copy(); b[BIO]=pct(bridge(raw))[BIO] if raw.cycle.iloc[0]=='J' else raw[BIO]; return b
def prep(D):
    J=D[D.cycle=='J'].reset_index(drop=True); I=D[D.cycle=='I'].reset_index(drop=True); K=J.copy(); K[BIO]=pct(bridge(J))[BIO]
    out={}
    for nme,X in (('I',I),('J',J),('K',K)): Z=X.copy(); Z[MARK]=tr(X)[MARK]; Z['cycle']=nme; out[nme]=Z
    return out
CY=['I','J','K']
gA,gY=prep(AD),prep(Y)
def st(o,W): M=cm(pd.concat([o['I'],o['J'],o['K']],ignore_index=True),W,BIO); return (M.loc['J']-M.loc['I'])/SD10[BIO],(M.loc['J']-M.loc['K'])/SD10[BIO]
def allr(a,y):
    oa,ia=st(a,WA); oy,iy=st(y,WY); return pd.concat({'adults obs':oa,'adults implied':ia,'adol obs':oy,'adol implied':iy,'adults excess':oa-ia,'adol excess':oy-iy,'obs diff':oa-oy,'implied diff':ia-iy})
r0=allr(gA,gY)
def yrs(r):
    q={(m,k):float((r[k+' excess']*SD10[BIO]*v[BIO]).sum()) for m,v in YR_.items() for k in ('adults','adol')}
    for m in YR_: q[(m,'diff')]=q[(m,'adults')]-q[(m,'adol')]
    return pd.Series(q)
IX={(n,k):{key:ix.values for key,ix in o[k].groupby(['SDMVSTRA','SDMVPSU']).groups.items()} for n,o in (('a',gA),('y',gY)) for k in 'IJ'}
B_=[];BY=[]
for i in range(1000):
    a,y={},{}
    for k in 'IJ':
        S={}
        for s_,p_ in IX[('a',k)]: S.setdefault(s_,[]).append(p_)
        pk=[(s_,p_) for s_,ps in S.items() for p_ in rw_pick(rng,sorted(ps))]
        for n,o,t in (('a',gA,a),('y',gY,y)):
            ii=np.concatenate([IX[(n,k)].get(q,np.array([],int)) for q in pk]); t[k]=o[k].iloc[ii]
            if k=='J': t['K']=o['K'].iloc[ii]
    r=allr(a,y); B_.append(r); BY.append(yrs(r))
B_=pd.DataFrame(B_); R=pd.DataFrame({'value':r0,'lo':B_.quantile(.025),'hi':B_.quantile(.975)}); R.index.names=['item','marker']; R.to_csv('out/v18_t_split_vs_survey.csv')
BY=pd.DataFrame(BY); y0=yrs(r0); Q=pd.DataFrame({'value':y0,'lo':BY.quantile(.025),'hi':BY.quantile(.975)}); Q.index.names=['measure','group']; Q.to_csv('out/v18_t_split_vs_survey_years.csv'); print(Q.round(2))
t=R.value.unstack(0).round(2); t['adol ex CI']=[f"{R.loc[('adol excess',m)].lo:.2f},{R.loc[('adol excess',m)].hi:.2f}" for m in t.index]; t['ad ex CI']=[f"{R.loc[('adults excess',m)].lo:.2f},{R.loc[('adults excess',m)].hi:.2f}" for m in t.index]; t.index=[NAMES[m] for m in t.index]; print(t.to_string())
