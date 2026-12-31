import pandas as pd
I=pd.read_csv('independent_check.csv'); o='../results/'
S=pd.read_csv(o+'v19_ag_series.csv'); SC=pd.read_csv(o+'v19_t_scores.csv',keep_default_na=False); CB=pd.read_csv(o+'v19_t_combined.csv',keep_default_na=False); RB=pd.read_csv(o+'v19_t_robust.csv')
cy=dict(zip(['1999-2000','2001-2002','2003-2004','2005-2006','2007-2008','2009-2010','2011-2012','2013-2014','2015-2016','2017-2018','2017-2020','2021-2023'],'ABCDEFGHIJPL')); per={'2017-2018':'2017-18','2021-2023':'2021-23'}
def old(r):
    if 'series' in r.stat: q=S[(S.cycle==cy[r.period])&(S.group==r['item'])&(S['item']==('AG' if r.stat=='AG series' else 'hi'))]
    elif r.stat.startswith('AG'):
        it='mean' if r.stat=='AG change' else '>16'; c={'published':'C2','adolescent':'C3','recommended':'C4'}[r['item']]
        q=SC[(SC.stat=='score change')&(SC.a==per[r.period])&(SC.b==c)&(SC.c=='AG')&(SC.d==it)]
        if c=='C4' and r.period=='2021-2023': q=CB[(CB.stat=='score change')&(CB.c=='AG')&(CB.d==it)]
    else:
        n=('mean' if r.stat[0]=='m' else 'older5')+' change vs 2015-16'; q=RB[(RB.stat==n)&(RB.period==per[r.period])&(RB.data==('C4' if r.period=='2017-2018' else 'C7'))&(RB.measure==r['item'])]
    assert len(q)==1,(r.stat,r.period,r['item'],len(q)); q=q.iloc[0]; return pd.Series([float(q.value),float(q.lo),float(q.hi)],index=['old','olo','ohi'])
C=pd.concat([I,I.apply(old,axis=1)],axis=1); C['diff']=C.value-C.old
pd.set_option('display.width',200,'display.max_rows',200); print(C.round(3).to_string()); print('max diff',C.groupby('stat')['diff'].apply(lambda x:x.abs().max()))
C.to_csv('comparison.csv',index=False)
