# G5 v5 figures 1, 3, 4 (Figure 2 unchanged from v4; v4 Figure 5 moves to Supplementary Figure 4)
import pandas as pd, numpy as np, json, os, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from v5_core import *
os.makedirs('fig5', exist_ok=True)
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'axes.edgecolor': '#555555', 'axes.labelcolor': '#222222', 'xtick.color': '#444444', 'ytick.color': '#444444'})
BLUE, ORANGE, AQUA, YELLOW, GREY, INK, PURPLE = '#257de0', '#f47230', '#00b894', '#f2a600', '#9a9a9a', '#222222', '#8e5cc4'
V4 = 'results/'
YR = ['1999–00', '2001–02', '2003–04', '2005–06', '2007–08', '2009–10', '2011–12', '2013–14', '2015–16', '2017–18', '2021–23']
def save(fig, n): fig.savefig(f'fig5/Figure{n}.png', dpi=600, bbox_inches='tight'); fig.savefig(f'fig5/Figure{n}.tiff', dpi=600, bbox_inches='tight', pil_kwargs={'compression': 'tiff_lzw'}); plt.close(fig)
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
                        (10.45, 11.35, 10.9, 'Prediction test\n2017–2020 vs\n2021–2023\n7,797 / 5,386\nadults\n(no mortality data)')]:
    ax.plot([x0, x0, x1, x1], [1.85, 1.75, 1.75, 1.85], color='#888888', lw=0.7); ax.text(xc, 1.6, txt, ha='center', va='top', fontsize=6.1, linespacing=1.25)
ax.plot([6.5, 6.5], [2.0, 3.35], color=BLUE, lw=1.1, ls='--'); ax.plot([8.5, 8.5], [2.0, 4.6], color=ORANGE, lw=1.1, ls='--'); ax.plot([10.45, 10.45], [2.0, 3.35], color=PURPLE, lw=1.1, ls='--')
ax.text(6.42, 3.45, 'Haematology analyser change\nCoulter MAXM/HMX → DxH 800\n(CBC only)', ha='right', va='bottom', fontsize=6.3)
ax.text(8.42, 4.15, 'Chemistry platform and laboratory change:\nBeckman DxC → Roche cobas 6000 (chemistry only)', ha='right', va='bottom', fontsize=6.3)
ax.text(10.53, 3.45, 'Same-manufacturer\nupgrade: cobas\n6000 → 8000\n(chemistry only)', ha='left', va='bottom', fontsize=6.3, color='#4b2a7a')
ax.text(2.5, 2.85, 'Anticoagulant change and platelet trend documented\nbetween 2005–2006 and 2011–2012 (CBC)', ha='center', va='bottom', fontsize=6.2, color='#555555')
save(fig, 1)
# ---------- Figure 3 ----------
A = build_all(); W = strw(A)
BRIDGE_J = {'LBXSAL': ('lin', 1.044, 0.01128), 'LBXSAPSI': ('log10', 1.001, -0.04294), 'LBXSASSI': ('lin', 1.018, 3.762), 'LBXSATSI': ('lin', 1.013, 2.688),
            'LBXSBU': ('lin', 1.001, 0.4488), 'LBXSCH': ('lin', 1.046, -2.203), 'LBXSCR': ('lin', 1.051, -0.06945), 'LBXSGTSI': ('lin', 0.8042, 2.363),
            'LBXSIR': ('lin', 0.9776, -4.494), 'LBXSLDSI': ('lin', 0.8568, 2.062), 'LBXSTR': ('lin', 0.9655, -7.020), 'LBXSUA': ('lin', 0.9323, 0.2326)}
NOBR = [c for c in BIO if c not in BRIDGE_J]; CBCDOC = ['LBXRDW', 'LBXWBCSI', 'LBXHCT', 'LBXMCHSI', 'LBXMC']
STEPS = pd.read_csv(V4 + 't_step_values.csv'); ST = {(r.marker, r.sex, r.boundary): r.step for r in STEPS.itertuples()}
def bridge(d):
    d = d.copy()
    for c, (ty, b, a) in BRIDGE_J.items(): d[c] = 10 ** (b * np.log10(d[c].clip(lower=0.1)) + a) if ty == 'log10' else b * d[c] + a
    return d
def stepcorr(d, k):
    d = tr(d)
    for s in (0, 1):
        f = d.female == s
        for c in CBCDOC: d.loc[f, c] -= ST[(c, s, 'GH')]
        if k == 'J':
            for c in NOBR: d.loc[f, c] -= ST[(c, s, 'IJ')]
    return untr(d)
def wgap(d): d = d[d.RIDAGEYR < 80]; return np.average(d.BA_en - d.RIDAGEYR, weights=d.w)
meas = [wgap(A[A.cycle == k]) for k in CYC] + [wgap(A[A.cycle == 'L'])]
br = {k: wgap(score(bridge(A[A.cycle == k])).assign(w=A[A.cycle == k].w.values)) if k == 'J' else meas[CYC.index(k)] for k in 'GHIJ'}
bs = {k: wgap(score(stepcorr(bridge(A[A.cycle == k]) if k == 'J' else A[A.cycle == k], k)).assign(w=A[A.cycle == k].w.values)) for k in 'HIJ'}
byc = pd.read_csv(V4 + 't_bycycle.csv').set_index('cycle').loc[CYC]
dec = pd.read_csv(V4 + 't_decomposition.csv'); third = pd.read_csv('out/v5_t_third_boundary.csv').iloc[0]
xs = list(range(10)) + [10.6]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={'width_ratios': [1.3, 1]})
a1.axvspan(-0.5, 5.5, color='#f2f2f2', zorder=0); a1.axvline(6.5, color=BLUE, lw=0.8, ls='--'); a1.axvline(8.5, color=ORANGE, lw=0.8, ls='--'); a1.axvline(10.05, color=PURPLE, lw=0.8, ls='--')
a1.plot(xs[:10], meas[:10], '-o', color=INK, ms=3.5, lw=1.4, label='As measured'); a1.plot([9, 10.6], [meas[9], meas[10]], ':o', color=INK, ms=3.5, lw=1.0)
a1.plot([5, 6, 7, 8, 9], [meas[5], br['G'], br['H'], br['I'], br['J']], '-o', color=YELLOW, ms=3, lw=1.1, label='NCHS bridging equations (2017–18)')
a1.plot([5, 6, 7, 8, 9], [meas[5], meas[6], bs['H'], bs['I'], bs['J']], '-o', color=AQUA, ms=3, lw=1.1, label='Bridging + boundary-step correction')
lb = third.residual_after_backward_bridging + third.gap_w_pre
from v5_third_eq import BWD
Lb = score(A[A.cycle == 'L'].assign(**{c: (lambda c=c: BWD[c][0] + BWD[c][1] * A[A.cycle == 'L'][c])() for c in BWD}))
a1.plot([10.6], [wgap(Lb)], 'D', color=PURPLE, mfc='white', ms=4, label='2021–23 after NCHS backward equations')
a1.plot(range(10), byc.PAgap_w.values, ':s', color=BLUE, ms=2.5, lw=1, label='PhenoAge, as measured (CRP cycles)')
a1.axhline(0, color='#bbbbbb', lw=0.5); a1.set_xticks(xs); a1.set_xticklabels(YR, rotation=60, ha='right', fontsize=6.3); a1.set_xlim(-0.5, 11.1)
a1.set_ylabel('Mean biological age − chronological age, years'); a1.set_title('(A)', loc='left', fontsize=8); a1.legend(frameon=False, fontsize=5.6, loc='upper left')
lab = [f'{YR[i]}→\n{YR[i+1]}' for i in range(9)] + ['2017–20→\n2021–23']
cbc = list(dec.CBC) + [third.observed_CBC]; bio = list(dec.BIO) + [third.observed_BIO]; x = np.arange(10)
a2.bar(x - 0.18, cbc, 0.34, color=BLUE, label='CBC indices'); a2.bar(x + 0.18, bio, 0.34, color=ORANGE, label='Chemistry analytes')
a2.plot([9 + 0.18], [third.predicted_BA], 'D', color=PURPLE, mfc='white', ms=4, label='Predicted from NCHS equations')
a2.axhline(0, color='#888888', lw=0.5); a2.set_xticks(x); a2.set_xticklabels(lab, fontsize=5.4, rotation=60, ha='right')
a2.set_ylabel('Change in BloodAge-EN, years'); a2.set_title('(B)', loc='left', fontsize=8); a2.legend(frameon=False, fontsize=6)
fig.tight_layout(); save(fig, 3)
# ---------- Figure 4 ----------
v = pd.read_csv(V4 + 't_step_validation.csv'); t3 = pd.read_csv('out/v5_t_third_steps.csv'); t3 = t3[t3.bridged]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.3)); lim = [-1.0, 1.1]
for ax in (a, b): ax.plot(lim, lim, color='#bbbbbb', lw=0.7); ax.set_xlim(lim); ax.set_ylim(lim); ax.axhline(0, color='#eeeeee', lw=0.5); ax.axvline(0, color='#eeeeee', lw=0.5)
for sx, col, mk in [('men', BLUE, 'o'), ('women', ORANGE, 's')]:
    d = v[v.sex == sx]; a.scatter(d.bridging_implied_SD, d.empirical_step_SD, s=18, color=col, marker=mk, edgecolor='white', linewidth=0.5, label=sx.capitalize(), zorder=3)
for _, r in v[v.sex == 'men'].iterrows():
    if abs(r.empirical_step_SD) > 0.25 or abs(r.bridging_implied_SD) > 0.25: a.annotate(r['name'], (r.bridging_implied_SD, r.empirical_step_SD), xytext=(4, -2), textcoords='offset points', fontsize=6)
a.set_xlabel('Shift implied by NCHS bridging equations, SD'); a.set_ylabel('Observed step, SD'); a.set_title('(A) 2015–16 → 2017–18 (platform and laboratory)', loc='left', fontsize=7.5); a.legend(frameon=False, fontsize=6.5, loc='upper left')
LOWR = {'LBXSNASI', 'LBXSCLSI', 'LBXSKSI', 'LBXSC3SI'}
for _, r in t3.iterrows():
    col = PURPLE if r.marker in LOWR else INK
    b.scatter(r.implied_step_SD, r.observed_step_SD, s=20, color=col, marker='o', edgecolor='white', linewidth=0.5, zorder=3)
    if abs(r.implied_step_SD) > 0.12 or abs(r.observed_step_SD) > 0.2: b.annotate(r['name'], (r.implied_step_SD, r.observed_step_SD), xytext=(4, 4), textcoords='offset points', fontsize=6, color=col)
b.scatter([], [], color=PURPLE, s=20, label='Electrolytes (bridging r ≤0.97)'); b.scatter([], [], color=INK, s=20, label='Other bridged analytes'); b.legend(frameon=False, fontsize=6.3, loc='upper left')
b.set_xlabel('Shift implied by NCHS bridging equations, SD'); b.set_title('(B) 2017–20 → 2021–23 (cobas 6000 → 8000)', loc='left', fontsize=7.5)
fig.tight_layout(); save(fig, 4)
print('gaps', np.round(meas, 2), {k: round(v_, 2) for k, v_ in br.items()}, {k: round(v_, 2) for k, v_ in bs.items()})
