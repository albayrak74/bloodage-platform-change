import sys; sys.argv=['x','0']
exec(open('/home/claude/an/v21_alignment.py').read().split("if __name__=='__main__':")[0])
i=G['I']; b=smean(i.m_EN.values,i.w.values,i)
def qr(d,i,seed=1):
    Y,R=ms(d),ms(i); wi,wd=i.w.values,d.w.values; o=np.zeros_like(Y); rng=np.random.default_rng(seed)
    for j in range(Y.shape[1]):
        a=np.lexsort((rng.random(len(Y)),Y[:,j])); u=np.empty(len(Y)); u[a]=(np.cumsum(wd[a])-.5*wd[a])/wd.sum(); q=np.argsort(R[:,j]); F=np.cumsum(wi[q])/wi.sum(); o[:,j]=R[q,j][np.clip(np.searchsorted(F,u),0,len(q)-1)]
    return back(d,o)
ev=lambda z,d: smean(meas3(z)['EN'],d.w.values,d)-b
for k in 'JL':
    d=G[k]; A,B=quant(d,i),qr(d,i); print(k,'mid',round(ev(A,d),3),'rand',[round(ev(qr(d,i,s),d),3) for s in (1,2,3)])
    # per-analyte: replace one analyte of rand version by the mid version
    for c in BIO:
        z=B.copy(); z[c]=A[c]; dlt=ev(z,d)-ev(B,d)
        if abs(dlt)>.03: print('   ',c,round(dlt,3),'unique target',d[c].nunique(),'unique ref',i[c].nunique(), 'wmean ref',round(np.average(ms(i)[:,BIO.index(c)],weights=i.w),4),'mid',round(np.average(ms(A)[:,BIO.index(c)],weights=d.w),4),'rand',round(np.average(ms(B)[:,BIO.index(c)],weights=d.w),4))
