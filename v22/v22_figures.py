# G5 v22: Fig4 (algorithm x fitting group) and graphical abstract, drawn from the result files.  python3 v22_figures.py <results folder> <output folder>
import sys, pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R, O = sys.argv[1] + '/', sys.argv[2] + '/'
plt.rcParams.update({'font.family': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6, 'pdf.fonttype': 42})
T, A, INK, G = '#2a78d6', '#eb6834', '#222222', '#8a8a86'
d = pd.read_csv(R + 'v22_t_factorial.csv'); d = d[d.part == 'chemistry 2017']
AL = [('shift', 'Mean shift'), ('mean+SD', 'Mean and SD'), ('quantile', 'Quantile mapping'), ('CORAL', 'CORAL'), ('ComBat', 'ComBat type'), ('equations + shift', 'Equations + shift')]
GR = [('target group (adults)', T, 'o', T, 'Fitted on the target group (adults)', -.16), ('reference group (adolescents)', A, 's', 'white', 'Fitted on the reference group (adolescents)', .16)]
SP = pd.read_csv(R + 'v22_t_extended.csv').fillna('-'); SP = SP[(SP.part == 'kept') & (SP['stat'] == 'albumin, adults only')]
def g(stat, add, al, fit, m):
    if stat == 'kept': z = SP[(SP.algorithm == al) & (SP.fitted_on == fit) & (SP.model == m)]; return z.iloc[0] if len(z) else None
    z = d[(d['stat'] == stat) & (d.added == add) & (d.algorithm == al) & (d.fitted_on == fit) & (d.model == m)]; return z.iloc[0] if len(z) else None
fig, ax = plt.subplots(2, 2, figsize=(174 / 25.4, 125 / 25.4), sharey=True)
for j, (m, mn) in enumerate((('EN', 'BloodAge-EN'), ('GB', 'Gradient-boosted model'))):
    for i, (st, add, xl) in enumerate((('difference', 'none', 'Difference from 2015–2016 (years)'), ('kept', 'albumin, adults only', 'Added change that is kept (years)'))):
        a = ax[i, j]; a.axvline(0, color=G, lw=.6, zorder=0)
        for fit, c, mk, fc, lab, dy in GR:
            for k, (al, _) in enumerate(AL):
                z = g(st, add, al, fit, m)
                if z is None: continue
                a.plot([z.lo, z.hi], [k + dy] * 2, color=c, lw=1.4, solid_capstyle='round', zorder=2); a.plot(z.value, k + dy, mk, ms=5.2, mfc=fc, mec=c, mew=1.3, zorder=3, label=lab if k == 0 else None)
        raw = g(st, add, 'as measured', '-', m)
        if i == 0: a.axvspan(raw.lo, raw.hi, color='#ececea', zorder=0); a.axvline(raw.value, color=INK, lw=1); a.text(raw.value, -.72, 'as measured', ha='center', va='bottom', fontsize=7, color=INK); a.set_xlim(-1.7, 5.9)
        else:
            b = g(st, add, 'benchmark', '-', m); a.axvline(b.value, color=INK, lw=1, ls=(0, (4, 2))); a.text(b.value, -.72, 'benchmark', ha='center', va='bottom', fontsize=7, color=INK); a.set_xlim(-.12, 1.3)
        a.set_ylim(5.6, -.65); a.set_yticks(range(6), [n for _, n in AL]); a.tick_params(length=2, width=.6); a.set_xlabel(xl); a.tick_params(axis='y', length=0)
        a.set_title('abcd'[2 * i + j], loc='left', fontweight='bold', fontsize=10, pad=12); a.set_title(mn, fontsize=8.5, pad=12)
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=2, frameon=False, fontsize=8); fig.tight_layout(rect=(0, .045, 1, 1), h_pad=1.6)
fig.savefig(O + 'Fig4.pdf'); fig.savefig(O + 'Fig4.tiff', dpi=600, pil_kwargs={'compression': 'tiff_lzw'}); fig.savefig(O + 'Fig4_preview.png', dpi=200); plt.close()
# graphical abstract, 32.93 x 37.63 mm
f = plt.figure(figsize=(32.93 / 25.4, 37.63 / 25.4)); a = f.add_axes([.17, .16, .79, .55]); v = lambda st, add, al, fit: g(st, add, al, fit, 'EN').value
v0 = v; v = lambda *k: 0. if abs(v0(*k)) < .05 else v0(*k)
X = [('As\nmeasured', v('difference', 'none', 'as measured', '-'), v('kept', 'albumin, adults only', 'as measured', '-'), G), ('Fitted on\ntarget', v('difference', 'none', 'mean+SD', GR[0][0]), v('kept', 'albumin, adults only', 'mean+SD', GR[0][0]), T), ('Fitted on\nreference', v('difference', 'none', 'mean+SD', GR[1][0]), v('kept', 'albumin, adults only', 'mean+SD', GR[1][0]), A)]
for i, (n, x, y, c) in enumerate(X):
    a.bar(i - .19, x, .34, color=c, lw=0); a.bar(i + .19, y, .34, facecolor='white', edgecolor=c, lw=.8, hatch='//////' if False else None)
    a.text(i - .19, max(x, 0) + .12, f'{x:.1f}'.replace('-', '−'), ha='center', fontsize=3.8, color=INK); a.text(i + .19, max(y, 0) + .12, f'{y:.1f}', ha='center', fontsize=3.8, color=INK)
a.axhline(0, color=INK, lw=.4); a.set_xticks(range(3), [x[0] for x in X], fontsize=4, linespacing=.95); a.tick_params(axis='x', length=0, pad=4); a.set_yticks([0, 2, 4]); a.tick_params(axis='y', labelsize=4, length=1.2, width=.4, pad=1); a.set_ylim(-.7, 5.8); a.set_ylabel('Years of biological age', fontsize=4, labelpad=1)
for s in a.spines.values(): s.set_linewidth(.4)
a.spines['bottom'].set_visible(False)
f.text(.5, .965, 'After a change of\nlaboratory analyser', ha='center', va='top', fontsize=5.2, fontweight='bold', color=INK, linespacing=1.05)
f.text(.5, .80, 'filled: apparent shift remaining\nopen: added 1-year change kept', ha='center', va='top', fontsize=3.9, color=INK, linespacing=1.1)
f.savefig(O + 'Graphical_Abstract_Alkan.tiff', dpi=600, pil_kwargs={'compression': 'tiff_lzw'}); f.savefig(O + 'Graphical_Abstract_preview.png', dpi=600)
