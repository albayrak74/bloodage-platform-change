import pandas as pd, numpy as np, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from common import *
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'axes.edgecolor': '#555555', 'axes.labelcolor': '#222222', 'xtick.color': '#444444', 'ytick.color': '#444444'})
BLUE, ORANGE, AQUA, YELLOW, GREY, INK = '#257de0', '#f47230', '#00b894', '#f2a600', '#9a9a9a', '#222222'
CYC = list('ABCDEFGHIJ'); YR = ['1999–00', '2001–02', '2003–04', '2005–06', '2007–08', '2009–10', '2011–12', '2013–14', '2015–16', '2017–18']
def boundaries(ax, label=True):
    ax.axvline(6.5, color=BLUE, lw=0.8, ls='--'); ax.axvline(8.5, color=ORANGE, lw=0.8, ls='--')
    ax.axvspan(-0.5, 5.5, color='#f2f2f2', zorder=0)
def xcyc(ax, rot=True):
    ax.set_xticks(range(10)); ax.set_xticklabels(YR if rot else ['' for _ in YR], rotation=60 if rot else 0, ha='right' if rot else 'center', fontsize=6.5); ax.set_xlim(-0.5, 9.5)
# ---------- Figure 1: design and documented laboratory changes ----------
fig, ax = plt.subplots(figsize=(7.2, 3.1)); ax.set_xlim(-0.6, 10.4); ax.set_ylim(-0.2, 4.6); ax.axis('off')
for i, y in enumerate(YR):
    col = '#e8f1fc' if i < 6 else ('#e6f7f2' if i < 8 else '#fdeee4'); ax.add_patch(plt.Rectangle((i - 0.45, 2.0), 0.9, 0.65, color=col, ec='#bbbbbb', lw=0.5))
    ax.text(i, 2.325, y, ha='center', va='center', fontsize=6.8)
for x0, x1, xc, txt in [(-0.45, 5.45, 2.5, 'Derivation\n1999–2010\n27,507 adults\n6,285 deaths\nfollow-up 12.8 years'),
                        (5.55, 7.45, 6.5, 'Validation 1\n2011–2014\n10,079 adults\n909 deaths\nfollow-up 6.8 years'),
                        (7.55, 9.45, 8.5, 'Validation 2\n2015–2018\n9,885 adults\n335 deaths\nfollow-up 3.0 years')]:
    ax.plot([x0, x0, x1, x1], [1.85, 1.75, 1.75, 1.85], color='#888888', lw=0.7); ax.text(xc, 1.6, txt, ha='center', va='top', fontsize=6.4, linespacing=1.25)
ax.plot([6.5, 6.5], [2.0, 3.35], color=BLUE, lw=1.1, ls='--'); ax.plot([8.5, 8.5], [2.0, 3.35], color=ORANGE, lw=1.1, ls='--')
ax.text(6.42, 3.45, 'Haematology analyser change\nCoulter MAXM/HMX → DxH 800\n(CBC only)', ha='right', va='bottom', fontsize=6.6)
ax.text(8.58, 3.45, 'Chemistry platform and laboratory change\nBeckman DxC 800/660i → Roche Cobas 6000\n(chemistry only; NCHS bridging equations\nfor 12 analytes)', ha='left', va='bottom', fontsize=6.6)
ax.text(2.5, 2.85, 'Anticoagulant change and platelet trend documented\nbetween 2005–2006 and 2011–2012 (CBC)', ha='center', va='bottom', fontsize=6.4, color='#555555')
fig.savefig('fig/Figure1.png', dpi=600, bbox_inches='tight'); fig.savefig('fig/Figure1.tiff', dpi=600, bbox_inches='tight', pil_kwargs={'compression': 'tiff_lzw'}); plt.close()
# ---------- Figure 2: marker trajectories ----------
tr = pd.read_csv('out/t_trajectories.csv')
sel = [('LBXRDW', 'A'), ('LBXWBCSI', 'B'), ('LBXMC', 'C'), ('LBXHCT', 'D'), ('LBXSAL', 'E'), ('LBXSLDSI', 'F'), ('LBXSATSI', 'G'), ('LBXSCLSI', 'H')]
fig, axs = plt.subplots(2, 4, figsize=(7.2, 4.0), sharey=True)
for (m, lab), ax in zip(sel, axs.flat):
    d = tr[tr.marker == m].set_index('cycle').loc[CYC]; boundaries(ax)
    ax.plot(range(10), d.z_all, '-o', color=INK, ms=3, lw=1.2, label='All participants'); ax.plot(range(10), d.z_healthy, '-o', color=GREY, ms=2.5, lw=0.9, label='Healthy reference group')
    ax.axhline(0, color='#bbbbbb', lw=0.5); ax.set_title(f'({lab}) {NAMES[m]}', fontsize=8, loc='left'); xcyc(ax, rot=ax in axs[1])
    ax.set_ylim(-1.6, 1.6)
axs[0, 0].set_ylabel('Difference from 2005–2010, SD'); axs[1, 0].set_ylabel('Difference from 2005–2010, SD')
axs[0, 0].legend(frameon=False, fontsize=6.5, loc='lower left')
fig.tight_layout(); fig.savefig('fig/Figure2.png', dpi=600); fig.savefig('fig/Figure2.tiff', dpi=600, pil_kwargs={'compression': 'tiff_lzw'}); plt.close()
# ---------- Figure 3: biological age by cycle and decomposition ----------
byc = pd.read_csv('out/t_bycycle.csv').set_index('cycle').loc[CYC]; dec = pd.read_csv('out/t_decomposition.csv')
L = pd.read_pickle('out/harm_lps.pkl'); names = json.load(open('out/harm_names.json')); MJ = json.load(open('out/bloodage_en_model.json'))
S = pd.read_pickle('out/scores.pkl').set_index(['SEQN', 'cycle']); L = L.join(S[['WTMEC2YR']], on=['SEQN', 'cycle'])
bref = {s: MJ['ref_models'][str(s)]['b'] for s in (0, 1)}; H0r = {s: MJ['ref_models'][str(s)]['H0_10y_at_age50'] for s in (0, 1)}; H10 = MJ['H0']['10']
def gap(lp, f, age): b = np.where(f == 1, bref[1], bref[0]); h = np.where(f == 1, H0r[1], H0r[0]); return 50 + (np.log(H10) + lp - np.log(h)) / b - age
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={'width_ratios': [1.25, 1]})
boundaries(a1); a1.plot(range(10), byc.BAgap_w, '-o', color=INK, ms=3.5, lw=1.4, label='As measured')
for j, col, lab in [(1, YELLOW, 'NCHS bridging equations'), (2, AQUA, 'Bridging + boundary-step correction'), (5, GREY, 'Quantile mapping (upper bound)')]:
    ys = []
    for k in 'GHIJ':
        d = L[(L.cycle == k) & (L.RIDAGEYR < 80)]; ys.append(np.average(gap(d[f'lp{j}'].values, d.female.values, d.RIDAGEYR.values), weights=d.WTMEC2YR))
    a1.plot([5] + list(range(6, 10)), [byc.BAgap_w.iloc[5]] + ys, '-o', color=col, ms=3, lw=1.1, label=lab)
pa = byc.PAgap_w.values; a1.plot(range(10), pa, ':s', color=BLUE, ms=2.5, lw=1, label='PhenoAge, as measured (CRP cycles)')
a1.axhline(0, color='#bbbbbb', lw=0.5); xcyc(a1); a1.set_ylabel('Mean biological age − chronological age, years'); a1.set_title('(A)', loc='left', fontsize=8)
a1.legend(frameon=False, fontsize=6, loc='upper left')
x = np.arange(len(dec)); a2.bar(x - 0.18, dec.CBC, 0.34, color=BLUE, label='CBC indices'); a2.bar(x + 0.18, dec.BIO, 0.34, color=ORANGE, label='Chemistry analytes')
a2.axhline(0, color='#888888', lw=0.5); a2.set_xticks(x); a2.set_xticklabels([f'{YR[i]}→\n{YR[i+1]}' for i in range(9)], fontsize=5.6, rotation=60, ha='right')
a2.set_ylabel('Change in BloodAge-EN, years'); a2.set_title('(B)', loc='left', fontsize=8); a2.legend(frameon=False, fontsize=6.5)
fig.tight_layout(); fig.savefig('fig/Figure3.png', dpi=600); fig.savefig('fig/Figure3.tiff', dpi=600, pil_kwargs={'compression': 'tiff_lzw'}); plt.close()
# ---------- Figure 4: empirical boundary step vs NCHS bridging ----------
v = pd.read_csv('out/t_step_validation.csv')
fig, ax = plt.subplots(figsize=(3.4, 3.2)); lim = [-1.0, 1.1]; ax.plot(lim, lim, color='#bbbbbb', lw=0.7)
for sx, col, mk in [('men', BLUE, 'o'), ('women', ORANGE, 's')]:
    d = v[v.sex == sx]; ax.scatter(d.bridging_implied_SD, d.empirical_step_SD, s=18, color=col, marker=mk, edgecolor='white', linewidth=0.5, label=sx.capitalize(), zorder=3)
for _, r in v[v.sex == 'men'].iterrows():
    if abs(r.empirical_step_SD) > 0.25 or abs(r.bridging_implied_SD) > 0.25: ax.annotate(r['name'], (r.bridging_implied_SD, r.empirical_step_SD), xytext=(4, -2), textcoords='offset points', fontsize=6)
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel('Shift implied by NCHS bridging equations, SD'); ax.set_ylabel('Observed 2015–2016 → 2017–2018 step, SD')
ax.legend(frameon=False, fontsize=6.5, loc='upper left'); fig.tight_layout(); fig.savefig('fig/Figure4.png', dpi=600); fig.savefig('fig/Figure4.tiff', dpi=600, pil_kwargs={'compression': 'tiff_lzw'}); plt.close()
# ---------- Figure 5: calibration ----------
H0 = {float(k): v for k, v in MJ['H0'].items()}
def deciles(d, lp, tau):
    r = 1 - np.exp(-H0[tau] * np.exp(lp)); q = pd.qcut(r, 10, labels=False, duplicates='drop'); out = []
    for g in range(q.max() + 1):
        m = q == g; out.append((r[m].mean(), km(d.fu_y.values[m], d.dead.values[m], tau)))
    return np.array(out)
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
panels = [('(A) 2011–2014, 5-year risk', L[L.cycle.isin(['G', 'H'])], 5.0, [(0, INK, 'As measured')]),
          ('(B) 2015–2016, 2-year risk', L[L.cycle == 'I'], 2.0, [(0, INK, 'As measured'), (2, AQUA, 'Bridging + step correction')]),
          ('(C) 2017–2018, 2-year risk', L[L.cycle == 'J'], 2.0, [(0, INK, 'As measured'), (1, YELLOW, 'Bridging equations'), (2, AQUA, 'Bridging + step correction')])]
for ax, (t, d, tau, sc) in zip(axs, panels):
    mx = 0
    for j, col, lab in sc:
        dd = deciles(d, d[f'lp{j}'].values, tau); ax.plot(dd[:, 0], dd[:, 1], '-o', color=col, ms=3, lw=1, label=lab); mx = max(mx, dd.max())
    ax.plot([0, mx * 1.05], [0, mx * 1.05], color='#bbbbbb', lw=0.6); ax.set_title(t, loc='left', fontsize=7.5); ax.set_xlabel('Predicted risk'); ax.legend(frameon=False, fontsize=6)
axs[0].set_ylabel('Observed risk (Kaplan–Meier)')
fig.tight_layout(); fig.savefig('fig/Figure5.png', dpi=600); fig.savefig('fig/Figure5.tiff', dpi=600, pil_kwargs={'compression': 'tiff_lzw'}); plt.close()
print('ok')
