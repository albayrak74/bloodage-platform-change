# Figure 3 (v14): mean age gap and share of adults classified as older, by survey cycle, before and after correction
import os; os.makedirs('fig', exist_ok=True)
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .7})
R = pd.read_csv('out/v14_t_consequences.csv'); C = ['1999-00','2001-02','2003-04','2005-06','2007-08','2009-10','2011-12','2013-14','2015-16','2017-18']; x = np.arange(10)
M = [('EN', 'BloodAge-EN', '#1f4e9c'), ('PA', 'PhenoAge', '#b5651d'), ('KDM', 'KDM biological age', '#4f7f3a')]
fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True, sharey='row', gridspec_kw=dict(wspace=.1, hspace=.22))
for j, (m, lab, col) in enumerate(M):
    for i, st in enumerate(['mean', 'older5']):
        a = ax[i, j]; q = R[(R.stat == st) & (R.measure == m)]; s = q[q.data == 'as measured'].set_index('period').loc[C]
        a.axvline(6.5, color='#4a7fb5', ls='--', lw=.9, zorder=0); a.axvline(8.5, color='#d0781e', ls='--', lw=.9, zorder=0)
        a.errorbar(x, s.value, yerr=[s.value - s.lo, s.hi - s.value], fmt='o-', color=col, ms=3.5, lw=1.1, elinewidth=.9)
        for d, mk, dx in [('bridged', 's', .0), ('bridged + published differences', 'D', .0)]:
            b = q[(q.data == d) & (q.period == '2017-18')].iloc[0]; a.plot(9 + dx, b.value, mk, color=col, mfc='white', ms=4.2, zorder=4)
        a.grid(axis='y', color='.92', lw=.6); a.set_axisbelow(True)
        a.text(0.02, 1.03, 'ABCDEF'[i * 3 + j], transform=a.transAxes, fontweight='bold', fontsize=9, va='bottom')
        if i == 0: a.set_title(lab, fontsize=8.5, pad=6)
        a.set_xticks(x); a.set_xticklabels([c.replace('-', '–') for c in C], rotation=90, fontsize=7)
ax[0, 0].set_ylabel('Mean biological minus\nchronological age, years'); ax[1, 0].set_ylabel('Adults classified as\n>5 years older, %'); ax[1, 0].set_ylim(0, 68)
h = [Line2D([], [], marker='o', color='.25', ms=3.5, lw=1.1, label='As measured (95% interval)'), Line2D([], [], marker='s', color='.25', mfc='white', ls='none', ms=4.2, label='NCHS bridging'),
     Line2D([], [], marker='D', color='.25', mfc='white', ls='none', ms=4.2, label='Bridging + published differences'), Line2D([], [], color='#4a7fb5', ls='--', lw=.9, label='Haematology analyser change'), Line2D([], [], color='#d0781e', ls='--', lw=.9, label='Chemistry platform and laboratory change')]
fig.legend(handles=h, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(.5, -.13), fontsize=7.5)
fig.savefig('fig/Figure3.png', dpi=400, bbox_inches='tight'); fig.savefig('fig/Figure3_small.png', dpi=110, bbox_inches='tight')
