exec(open('independent_check.py').read().split("if __name__=='__main__':")[0])
X["age"]=X.age.clip(upper=80); full=X[X.age>=20].copy()
for s in (False,True): full.loc[full.fem==s,AN]=full.loc[full.fem==s,AN].fillna(der[der.fem==s][AN].median())
t=lg(full[full.y.isin(main[:6])]); a=t.age.values.astype(float); r2=[]
for c in P8:
    k=np.cov(a,t[c])[0,1]/a.var(ddof=1); q=t[c].mean()-k*a.mean(); K[c]=(k,q,np.sqrt(np.mean((t[c]-q-k*a)**2))); r2.append(abs(np.corrcoef(a,t[c])[0,1]))
r=np.array(r2); rc=(r**2/np.sqrt(1-r**2)).sum()/(r/np.sqrt(1-r**2)).sum(); den=sum(k*k/s/s for k,q,s in K.values()); be=sum((t[c]-q)*k/s/s for c,(k,q,s) in K.items())/den
s2=np.var(be-a)-(1-rc**2)/rc**2*(a.max()-a.min())**2/(12*8); print('s2BA',s2)
def kdm(d): z=lg(d); return ((sum((z[c]-q)*k/s/s for c,(k,q,s) in K.items())+d.age/s2)/(den+1/s2)-d.age).values
MS.clear(); MS['KDM']=kdm; cut['KDM']=wmed(kdm(b),b.w.values)+5
q=res(ad,yo,False); print({k:round(v,3) for k,v in q.items() if k[2]=='KDM'})
