import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
if 'panel_letter' not in globals():
    def panel_letter(ax, L, case='upper', dx=-0.18, dy=1.02, **k): ax.text(dx, dy, L, transform=ax.transAxes, fontweight='bold', fontsize=10, va='bottom')
import os
OUT = os.environ.get("OUT", "results")
R = pd.read_csv(OUT + '/v13_t_measures.csv')
def g(est, m): r = R[(R.estimate == est) & (R.measure == m)].iloc[0]; return r.value, r.lo, r.hi
MEAS = [('EN', 'BloodAge-EN'), ('PA', 'PhenoAge'), ('KDM', 'KDM biological age')]
COL = {'EN': '#1f4e9c', 'PA': '#b5651d', 'KDM': '#4f7f3a'}
fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.3), sharey=True, gridspec_kw=dict(wspace=0.12))
ypos = {m: i for i, (m, _) in enumerate(MEAS[::-1])}
# A: chemistry analytes at the 2017 change of platform and laboratory
ax = axes[0]
for m, lab in MEAS:
    y = ypos[m]
    pl = R[R.estimate.isin(['chem F', 'chem G', 'chem H', 'chem I']) & (R.measure == m + '_BIO')].value
    ax.add_patch(plt.Rectangle((pl.min(), y - 0.32), pl.max() - pl.min(), 0.64, color='0.88', lw=0, zorder=0))
    for k, (est, mk, off) in enumerate([('chemistry 2017', 'o', 0.18), ('chemistry 2017 bridged', 's', 0.0), ('chemistry 2017 bridged+pct', 'D', -0.18)]):
        v, lo, hi = g(est, m + '_BIO')
        ax.errorbar(v, y + off, xerr=[[v - lo], [hi - v]], fmt=mk, color=COL[m], mfc=COL[m] if k == 0 else 'white', ms=4.5, lw=1, capsize=0)
ax.axvline(0, color='0.4', lw=0.6)
ax.set_title(pad=4, label='Chemistry, 2017 change', loc='left')
ax.set_xlabel('Trend-adjusted step, years')
# B: CBC indices at the 2012 haematology analyser change
ax = axes[1]
for m, lab in MEAS:
    y = ypos[m]
    pl = R[R.estimate.isin(['CBC E', 'CBC F', 'CBC G']) & (R.measure == m + '_CBC')].value
    ax.add_patch(plt.Rectangle((pl.min(), y - 0.32), pl.max() - pl.min(), 0.64, color='0.88', lw=0, zorder=0))
    v, lo, hi = g('CBC 2012', m + '_CBC')
    ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt='o', color=COL[m], ms=4.5, lw=1)
ax.axvline(0, color='0.4', lw=0.6)
ax.set_title(pad=4, label='CBC, 2012 change', loc='left', x=0.07)
ax.set_xlabel('Trend-adjusted step, years')
# C: 2021 cobas 6000 -> cobas 8000 upgrade, chemistry analytes: predicted from forward equations vs observed
ax = axes[2]
for m, lab in MEAS:
    y = ypos[m]
    v, lo, hi = g('2021 predicted', m + '_BIO'); ax.plot(v, y + 0.12, marker='^', color=COL[m], mfc='white', ms=5, ls='none')
    v, lo, hi = g('adjacent P-L', m + '_BIO'); ax.errorbar(v, y - 0.12, xerr=[[v - lo], [hi - v]], fmt='o', color=COL[m], ms=4.5, lw=1)
ax.axvline(0, color='0.4', lw=0.6)
ax.set_title(pad=4, label='Chemistry, 2021 upgrade', loc='left', x=0.07)
ax.set_xlabel('Change, years')
axes[0].set_yticks([ypos[m] for m, _ in MEAS]); axes[0].set_yticklabels([l for _, l in MEAS])
for a, L in zip(axes, 'abc'):
    a.margins(x=0.08); a.set_ylim(-0.6, 2.6); panel_letter(a, L, case='upper', dx=-0.08 if L != 'a' else -0.62, dy=1.04)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker='o', color='0.2', ls='none', ms=4.5, label='As measured / observed'),
     Line2D([], [], marker='s', color='0.2', mfc='white', ls='none', ms=4.5, label='NCHS bridging'),
     Line2D([], [], marker='D', color='0.2', mfc='white', ls='none', ms=4.5, label='Bridging + published differences'),
     Line2D([], [], marker='^', color='0.2', mfc='white', ls='none', ms=5, label='Predicted by forward equations'),
     plt.Rectangle((0, 0), 1, 1, color='0.88', label='Range at comparison boundaries')]
fig.legend(handles=h, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.2), frameon=False)

if __name__ == '__main__':
    fig.savefig('Figure5.png', dpi=400, bbox_inches='tight')
