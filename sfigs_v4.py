import pandas as pd, numpy as np, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from common import *
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.5})
INK, GREY, BLUE, ORANGE = '#222222', '#9a9a9a', '#257de0', '#f47230'
YR = ['1999–00', '2001–02', '2003–04', '2005–06', '2007–08', '2009–10', '2011–12', '2013–14', '2015–16', '2017–18']; CYC = list('ABCDEFGHIJ')
# S1 flow
f = json.load(open('out/models_info.json'))['flow']; A = pd.read_pickle('out/p7_all.pkl')
import pandas as pd
raw = json.load(open('out/flow7.json'))
fig, ax = plt.subplots(figsize=(7, 5)); ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
def box(x, y, t, w=6.0, h=0.9):
    ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc='white', ec='#555555', lw=0.7)); ax.text(x, y, t, ha='center', va='center', fontsize=7.5)
tot = lambda key: sum(raw[k][key] for k in CYC)
box(5, 9.3, f"NHANES 1999–2018 participants, all ages: {tot('all'):,}")
box(5, 7.9, f"Aged ≥20 years: {tot('age20'):,}")
box(5, 6.5, f"Not pregnant: {tot('not_pregnant'):,}")
box(5, 5.1, f"Eligible for mortality linkage with follow-up: {tot('followup'):,}")
inc = sum(f[k]['analysed'] for k in CYC)
box(5, 3.7, f"≥30 of 36 analytes measured (analysed): {inc:,}")
for y0, y1 in [(8.85, 8.35), (7.45, 6.95), (6.05, 5.55), (4.65, 4.15)]: ax.annotate('', xy=(5, y1), xytext=(5, y0), arrowprops=dict(arrowstyle='->', lw=0.7))
ax.text(8.2, 4.4, f"Excluded: {tot('followup') - inc:,}\n(no or incomplete blood results)", fontsize=7, ha='left', va='center')
d = sum(f[k]['analysed'] for k in 'ABCDEF'); v1 = sum(f[k]['analysed'] for k in 'GH'); v2 = sum(f[k]['analysed'] for k in 'IJ')
dd = sum(f[k]['deaths'] for k in 'ABCDEF'); d1 = sum(f[k]['deaths'] for k in 'GH'); d2 = sum(f[k]['deaths'] for k in 'IJ')
for x, t in [(1.8, f'Derivation 1999–2010\n{d:,} adults; {dd:,} deaths'), (5, f'Validation 1 2011–2014\n{v1:,} adults; {d1:,} deaths'), (8.2, f'Validation 2 2015–2018\n{v2:,} adults; {d2:,} deaths')]:
    box(x, 1.8, t, w=3.0, h=1.0); ax.annotate('', xy=(x, 2.3), xytext=(5, 3.25), arrowprops=dict(arrowstyle='->', lw=0.7))
fig.savefig('fig/SuppFigure1.png', dpi=300, bbox_inches='tight'); plt.close()
# S2 all trajectories
tr = pd.read_csv('out/t_trajectories.csv')
fig, axs = plt.subplots(6, 6, figsize=(7.2, 8.6), sharex=True)
for m, ax in zip(MARK, axs.flat):
    d = tr[tr.marker == m].set_index('cycle').loc[CYC]
    ax.axvspan(-0.5, 5.5, color='#f2f2f2'); ax.axvline(6.5, color=BLUE, lw=0.6, ls='--'); ax.axvline(8.5, color=ORANGE, lw=0.6, ls='--'); ax.axhline(0, color='#cccccc', lw=0.4)
    ax.plot(range(10), d.z_all, '-o', color=INK, ms=1.8, lw=0.8); ax.plot(range(10), d.z_healthy, '-', color=GREY, lw=0.6)
    ax.set_title(NAMES[m], fontsize=6.5); ax.set_ylim(-1.3, 1.3); ax.tick_params(labelsize=5)
    ax.set_xticks(range(10)); ax.set_xticklabels(YR, rotation=90, fontsize=4.5)
fig.supylabel('Difference from 2005–2010, SD', fontsize=7); fig.tight_layout(); fig.savefig('fig/SuppFigure2.png', dpi=300); plt.close()
# S3 derivation calibration deciles
dec = pd.read_csv('out/t_cal_deciles.csv'); d = dec[dec.set == 'DER']
fig, ax = plt.subplots(figsize=(3.2, 3)); mx = max(d.predicted.max(), d.observed.max()) * 1.05
ax.plot([0, mx], [0, mx], color='#bbbbbb', lw=0.6); ax.plot(d.predicted, d.observed, '-o', color=INK, ms=3, lw=1)
ax.set_xlabel('Predicted 10-year risk (out-of-fold)'); ax.set_ylabel('Observed 10-year risk (Kaplan–Meier)')
fig.tight_layout(); fig.savefig('fig/SuppFigure3.png', dpi=300); plt.close(); print('ok', inc, d)
