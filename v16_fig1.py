# Figure 1 (v16): change in mean biological minus chronological age since 2005-2010 with the non-laboratory control, and share >5 years older
s=open('v14_fig3.py').read()
def r(a,b):
    global s
    assert a in s,a; s=s.replace(a,b)
r("a.axvline(6.5,","k0 = s.value.loc[['2005-06','2007-08','2009-10']].mean() if st == 'mean' else 0\n        if st == 'mean': a.errorbar(x + .12, N.value, yerr=[N.value - N.lo, N.hi - N.value], fmt='^-', color='.55', ms=3, lw=1, elinewidth=.8, zorder=1)\n        a.axvline(6.5,")
r("a.errorbar(x, s.value,","a.errorbar(x, s.value - k0,"); r("a.plot(9 + dx, b.value,","a.plot(9 + dx, b.value - k0,")
r("M = [(","V = pd.read_csv('out/v16_t_strength.csv'); N = V[V.quantity.str.startswith('cycle mean minus')].reset_index(drop=True); assert len(N) == 10\nM = [(")
r("'Mean biological minus\\nchronological age, years'","'Change in mean age gap\\nsince 2005–2010, years'")
r("label='As measured (95% interval)'),","label='As measured (95% interval)'), Line2D([], [], marker='^', color='.55', ms=3, lw=1, label='Non-laboratory age (control)'),")
i=s.index("fig.savefig("); s=s[:i]+"fig.savefig('fig/G5_Figure1.tiff',dpi=600,bbox_inches='tight',pil_kwargs={'compression':'tiff_lzw'}); fig.savefig('fig/Figure1_small.png',dpi=300,bbox_inches='tight')"
exec(s)
