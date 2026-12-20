# G5 v17: study design figure (main-text Figure 1); same drawing as v5_figs.py Figure 1, with the 2021-2023 sample labelled as a persistence and prediction test
import pandas as pd, numpy as np, json, os, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.makedirs('fig17', exist_ok=True)
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'axes.edgecolor': '#555555', 'axes.labelcolor': '#222222', 'xtick.color': '#444444', 'ytick.color': '#444444'})
BLUE, ORANGE, AQUA, YELLOW, GREY, INK, PURPLE = '#257de0', '#f47230', '#00b894', '#f2a600', '#9a9a9a', '#222222', '#8e5cc4'
V4 = 'results/'
YR = ['1999–00', '2001–02', '2003–04', '2005–06', '2007–08', '2009–10', '2011–12', '2013–14', '2015–16', '2017–18', '2021–23']
def save(fig, n): fig.savefig(f'fig17/Figure{n}.png', dpi=600, bbox_inches='tight'); fig.savefig(f'fig17/Figure{n}.tiff', dpi=600, bbox_inches='tight', pil_kwargs={'compression': 'tiff_lzw'}); plt.close(fig)
# ---------- Figure 1 ----------
fig, ax = plt.subplots(figsize=(7.2, 3.3)); ax.set_xlim(-0.6, 11.6); ax.set_ylim(-0.3, 4.7); ax.axis('off')
for i, y in enumerate(YR):
    xi = i if i < 10 else 10.9
    col = '#e8f1fc' if i < 6 else ('#e6f7f2' if i < 8 else ('#fdeee4' if i < 10 else '#f1eafa')); ax.add_patch(plt.Rectangle((xi - 0.45, 2.0), 0.9, 0.65, color=col, ec='#bbbbbb', lw=0.5))
    ax.text(xi, 2.325, y, ha='center', va='center', fontsize=6.6)
ax.text(10.15, 2.325, '…', ha='center', va='center', fontsize=9, color='#777777')
for x0, x1, xc, txt in [(-0.45, 5.45, 2.5, 'Derivation\n1999–2010\n27,507 adults\n6,285 deaths\nfollow-up 12.8 years'),
                        (5.55, 7.45, 6.5, 'Validation 1\n2011–2014\n10,079 adults\n909 deaths\nfollow-up 6.8 years'),
                        (7.55, 9.45, 8.5, 'Validation 2\n2015–2018\n9,885 adults\n335 deaths\nfollow-up 3.0 years'),
                        (10.45, 11.35, 10.9, 'Persistence and\nprediction test\n2017–2020 vs\n2021–2023\n7,797 / 5,386\nadults\n(no mortality data)')]:
    ax.plot([x0, x0, x1, x1], [1.85, 1.75, 1.75, 1.85], color='#888888', lw=0.7); ax.text(xc, 1.6, txt, ha='center', va='top', fontsize=6.1, linespacing=1.25)
ax.plot([6.5, 6.5], [2.0, 3.35], color=BLUE, lw=1.1, ls='--'); ax.plot([8.5, 8.5], [2.0, 4.6], color=ORANGE, lw=1.1, ls='--'); ax.plot([10.45, 10.45], [2.0, 3.35], color=PURPLE, lw=1.1, ls='--')
ax.text(6.42, 3.45, 'Haematology analyser change\nCoulter MAXM/HMX → DxH 800\n(CBC only)', ha='right', va='bottom', fontsize=6.3)
ax.text(8.42, 4.15, 'Chemistry platform and laboratory change:\nBeckman DxC → Roche cobas 6000 (chemistry only)', ha='right', va='bottom', fontsize=6.3)
ax.text(10.53, 3.45, 'Same-manufacturer\nupgrade: cobas\n6000 → 8000\n(chemistry only)', ha='left', va='bottom', fontsize=6.3, color='#4b2a7a')
ax.text(2.5, 2.85, 'Anticoagulant change and platelet trend documented\nbetween 2005–2006 and 2011–2012 (CBC)', ha='center', va='bottom', fontsize=6.2, color='#555555')
save(fig, 1)
