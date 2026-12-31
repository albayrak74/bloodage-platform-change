# independent check of the ComBat, CORAL and quantile code of v21_alignment.py (public neuroCombat package; plain numpy; scipy interpolation of weighted quantiles)
import sys; sys.argv=['x','0']
exec(open('v21_alignment.py').read().split("if __name__=='__main__':")[0])
np.int=int; from neuroCombat import neuroCombat  # package uses the old numpy alias
i=G['I']; b=smean(i.m_EN.values,i.w.values,i); bg=smean(i.m_GB.values,i.w.values,i)
def ev(z,d): return smean(meas3(z)['EN'],d.w.values,d)-b, smean(gbgap(z),d.w.values,d)-bg
for k in 'JL':
    d=G[k]; X=np.vstack([ms(i),ms(d)]); cv=pd.DataFrame({'b':['I']*len(i)+['K']*len(d),'f':np.r_[i.female,d.female].astype(float),'a':np.r_[i.RIDAGEYR,d.RIDAGEYR]/10.}); cv['a2']=cv.a**2
    o=neuroCombat(dat=X.T,covars=cv,batch_col='b',categorical_cols=['f'],continuous_cols=['a','a2'],ref_batch='I')['data'].T[len(i):]
    print(k,'ComBat   own',np.round(ev(combat(d,i),d),3),'neuroCombat',np.round(ev(back(d,o),d),3))
    R,Y=ms(i),ms(d); wi,wd=i.w.values,d.w.values; mi,md=wi@R/wi.sum(),wd@Y/wd.sum(); Ci=((R-mi)*wi[:,None]).T@(R-mi)/wi.sum(); Cd=((Y-md)*wd[:,None]).T@(Y-md)/wd.sum()
    from scipy.linalg import sqrtm,inv; o=(Y-md)@np.real(inv(sqrtm(Cd)))@np.real(sqrtm(Ci))+mi
    print(k,'CORAL    own',np.round(ev(coral(d,i),d),3),'direct',np.round(ev(back(d,o),d),3))
    o=np.zeros_like(Y); rng=np.random.default_rng(1)
    for j in range(Y.shape[1]):  # randomised rank within ties, then weighted inverse CDF
        a=np.lexsort((rng.random(len(Y)),Y[:,j])); u=np.empty(len(Y)); u[a]=(np.cumsum(wd[a])-.5*wd[a])/wd.sum(); q=np.argsort(R[:,j]); F=np.cumsum(wi[q])/wi.sum(); o[:,j]=R[q,j][np.clip(np.searchsorted(F,u),0,len(q)-1)]
    print(k,'quantile own',np.round(ev(quant(d,i),d),3),'direct',np.round(ev(back(d,o),d),3))
# quantile mapping, second check without random numbers: every tied value gets the weighted mean of the 2015-16 results in its probability range
for k in 'JL':
    d=G[k]; R,Y=ms(i),ms(d); wi,wd=i.w.values,d.w.values; o=np.zeros_like(Y)
    for j in range(Y.shape[1]):
        q=np.argsort(R[:,j]); r=R[q,j]; F=np.r_[0,np.cumsum(wi[q])/wi.sum()]; ux,inv=np.unique(Y[:,j],return_inverse=True); P=np.r_[0,np.cumsum(np.bincount(inv,wd))/wd.sum()]
        cum=np.r_[0,np.cumsum(r*np.diff(F))]; H=lambda p:np.interp(p,F,cum); o[:,j]=((H(P[1:])-H(P[:-1]))/np.diff(P))[inv]
    print(k,'quantile own (random ties)',np.round(ev(quant(d,i),d),3),'tie means',np.round(ev(back(d,o),d),3))
