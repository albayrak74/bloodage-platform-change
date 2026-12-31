# Figure 3 of v18: adults vs adolescents. A: analyte steps 2015-16 -> 2017-18 (SD) with the change implied by NCHS; B: chemistry steps in BloodAge-EN at all boundaries.
import sys; sys.argv=['x','0']
exec(open('v18_adolescent.py').read().split('r0, MU = allst(YT, AT)')[0])
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','font.size':8.5,'axes.linewidth':.6})
T=pd.read_csv('out/v18_t_adolescent.csv'); F=pd.read_csv('out/v18_t_factors.csv').set_index('marker')
imp={}
for c in BIO:
    x=F.adult_median_2015[c]; new=x*(1+F.nchs_pct[c]/100); imp[c]=((np.log(new/x)) if c in SKEW else (new-x))/SD10[c]
pd.Series(imp).to_csv('out/v18_nchs_implied_sd.csv')
g=lambda st,gr,b,i: T[(T.stat==st)&(T.group==gr)&(T.boundary==b)&(T.item==i)].iloc[0]
o=sorted(BIO,key=lambda c:g('step SD','adults','IJ',c).value)
A_,Y_,K='#2a78d6','#eb6834','#333333'
fig=plt.figure(figsize=(6.9,5.9)); gs=fig.add_gridspec(2,2,width_ratios=[1.25,1],wspace=.34,hspace=.28); a=fig.add_subplot(gs[:,0]); b=fig.add_subplot(gs[0,1]); c3=fig.add_subplot(gs[1,1])
for i,c in enumerate(o):
    for gr,col,dy,m in [('adults',A_,.17,'o'),('adolescents',Y_,-.17,'s')]:
        r=g('step SD',gr,'IJ',c); a.plot([r.lo,r.hi],[i+dy]*2,color=col,lw=1.2,zorder=2); a.plot(r.value,i+dy,m,color=col,ms=4.6,mec='white',mew=.5,zorder=3)
    a.plot(imp[c],i,'D',mfc='none',mec=K,ms=5.2,mew=.9,zorder=4)
nm_={'LBXSGTSI':'GGT','LBXSATSI':'ALT','LBXSASSI':'AST','LBXSLDSI':'LDH'}
a.set_yticks(range(21),[nm_.get(c,F.name[c] if False else F['name'][c])+('' if c in BRIDGE_J else ' *') for c in o]); a.axvline(0,color='#888',lw=.7); a.set_ylim(-.7,20.7)
a.set_xlabel('Change 2015–2016 to 2017–2018, SD'); a.set_title('A',loc='left',fontweight='bold')
P=['AB','BC','CD','DE','EF','FG','GH','HI','IJ']; L=['2001–02','2003–04','2005–06','2007–08','2009–10','2011–12','2013–14','2015–16','2017–18']
for i,p in enumerate(P):
    for gr,col,dx,m in [('adults',A_,-.13,'o'),('adolescents',Y_,.13,'s')]:
        r=g('years',gr,p,'EN chemistry'); b.plot([i+dx]*2,[r.lo,r.hi],color=col,lw=1.2); b.plot(i+dx,r.value,m,color=col,ms=4.6,mec='white',mew=.5,zorder=3)
b.axhline(0,color='#888',lw=.7); b.set_xlim(-1.75,9.6); b.set_xticks(range(9),['']*9); b.set_ylabel('Change in BloodAge-EN\nfrom chemistry, years'); b.set_title('B',loc='left',fontweight='bold')
S=pd.read_csv('out/v19_ag_series.csv').set_index(['group','item','cycle']); CC=list('ABCDEFGHIJ')+['L']; XX=list(range(-1,9))+[9.2]
for gr,col,dx,m in [('adults',A_,-.13,'o'),('adolescents',Y_,.13,'s')]:
    q=S.loc[(gr,'AG')].loc[CC]; xx=np.array(XX)+dx; c3.plot(xx[:-1],q.value.values[:-1],color=col,lw=1.2)
    for x_,(_,r) in zip(xx,q.iterrows()): c3.plot([x_]*2,[r.lo,r.hi],color=col,lw=1.2)
    c3.plot(xx,q.value,m,color=col,ms=4.6,mec='white',mew=.5,ls='none',zorder=3)
for u in (.85,): pass
c3.axvline(0,color='#888',lw=.7,ls='--'); c3.axvline(7.5,color='#888',lw=.7,ls='--')
c3.set_ylim(9.2,15.6); c3.text(-.88,15.1,'Hitachi',ha='center',fontsize=7.5,color=K); c3.text(4,15.1,'Beckman',ha='center',fontsize=7.5,color=K); c3.text(8.6,15.1,'Roche',ha='center',fontsize=7.5,color=K)
c3.set_xlim(-1.75,9.6); c3.set_xticks(XX,['1999–00']+L+['2021–23'],rotation=90); c3.set_ylabel('Anion gap, mmol/L'); c3.set_title('C',loc='left',fontweight='bold')
for x in (a,b,c3): x.spines[['top','right']].set_visible(False); x.grid(axis='x' if x is a else 'y',color='#e6e6e6',lw=.5); x.set_axisbelow(True)
from matplotlib.lines import Line2D as Ln
fig.legend(handles=[Ln([],[],color=A_,marker='o',ms=5,label='Adults, 20–79 years'),Ln([],[],color=Y_,marker='s',ms=5,label='Adolescents, 12–19 years'),Ln([],[],color='none',marker='D',mfc='none',mec=K,ms=5,label='Implied by NCHS split samples (panel A)')],loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,.98))
fig.savefig('out/v20_Figure3.png',dpi=600,bbox_inches='tight'); fig.savefig('out/v20_Figure3.tiff',dpi=600,bbox_inches='tight',pil_kwargs={'compression':'tiff_lzw'}); fig.savefig('out/v20_F3_s.png',dpi=130,bbox_inches='tight')
print(pd.Series(imp).round(2).to_string())
