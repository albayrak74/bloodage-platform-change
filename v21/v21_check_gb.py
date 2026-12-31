import sys; sys.argv=['x','0']
exec(open('/home/claude/an/v21_alignment.py').read().split("if __name__=='__main__':")[0])
s_=ystep(YS)
def mm(x,d): return smean(meas3(x)['EN'],d.w.values,d), smean(gbgap(x),d.w.values,d)
for k in 'IJL':
    d=G[k]; e=d.copy(); e['LBXSAL']=e.LBXSAL+DALB; a,b=mm(d,d),mm(e,d); print(k,'as measured: +DALB changes EN,GB by',round(b[0]-a[0],3),round(b[1]-a[1],3),' mean albumin',round(np.average(d.LBXSAL,weights=d.w),3))
    if k!='I':
        c=lambda z:ycorr(bridge(z if k=='J' else inv_ne(z)),s_,NB9); x,y=c(d),c(e); a,b=mm(x,d),mm(y,d); print('   corrected:',round(b[0]-a[0],3),round(b[1]-a[1],3),' mean albumin after correction',round(np.average(x.LBXSAL,weights=d.w),3),'albumin change after correction',round(np.average(y.LBXSAL-x.LBXSAL,weights=d.w),4),'DALB',round(DALB,4))
# reference scale: the same change expressed on the 2015-16 scale, applied to 2015-16 adults
d=G['I']; 
for mult in (1.0,1.05):
    e=d.copy(); e['LBXSAL']=e.LBXSAL+DALB*mult; a,b=mm(d,d),mm(e,d); print('I, albumin +DALB x',mult,':',round(b[0]-a[0],3),round(b[1]-a[1],3))
# GB response to albumin by level: partial dependence in J as measured vs corrected
