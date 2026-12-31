# G5 v21: benchmark for the added-change test. The same change (albumin lowered by the amount that raises BloodAge-EN by 1 y) is applied to the adults of 2015-16,
# whose results are on the reference scale. The gradient-boosted model is not linear, so its response depends on the level of the results; this gives the value a correction should return.
import sys; NBB=int(sys.argv[1]); sys.argv=['x','0']
exec(open('v21_alignment.py').read().split("if __name__=='__main__':")[0])
def bm(d):
    e=d.copy(); e['LBXSAL']=e.LBXSAL+DALB; return {'EN':smean(meas3(e)['EN'],d.w.values,d)-smean(meas3(d)['EN'],d.w.values,d),'GB':smean(gbgap(e),d.w.values,d)-smean(gbgap(d),d.w.values,d)}
d=G['I']; r0=bm(d); rng=np.random.default_rng(2102); IX={key:ix.values for key,ix in d.groupby(['SDMVSTRA','SDMVPSU']).groups.items()}; S={}
for s_,p_ in IX: S.setdefault(s_,[]).append(p_)
B=[bm(d.iloc[np.concatenate([IX[(s_,p_)] for s_,ps in S.items() for p_ in rw_pick(rng,sorted(ps))])].reset_index(drop=True)) for _ in range(NBB)]
R=pd.DataFrame([dict(period='2015-16',data='recovered',method='benchmark (reference scale)',measure=m,stat='mean',value=v,lo=np.percentile([b[m] for b in B],2.5),hi=np.percentile([b[m] for b in B],97.5)) for m,v in r0.items()]); R.to_csv('out/v21_t_benchmark.csv',index=False); print(R.round(3).to_string())
