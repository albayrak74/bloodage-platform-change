# Fig. 5 from v23_t_simA/B/C.csv.  python3 v23_fig5.py <folder with csv> <output stem>
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D, O = sys.argv[1] + '/', sys.argv[2]
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'axes.linewidth': .8})
A, B, C = (pd.read_csv(D + f'v23_t_sim{k}.csv') for k in 'ABC'); B_, O_ = '#2a78d6', '#eb6834'
f, ax = plt.subplots(1, 3, figsize=(7.3, 3.15), gridspec_kw={'width_ratios': [1, 1, 1.12], 'wspace': .42}); f.subplots_adjust(left=.065, right=.995, top=.86, bottom=.3)
a = ax[0]; x = np.linspace(0, 2, 50); a.plot(x, x, color=B_, lw=2, label='Fitted on target')
for n, g, s in zip((100, 200, 400, 1000), ('#f6b89f', '#ef8a62', '#d65a2b', '#8c3310'), 'osD^'):
    q = A[A.n_ref == n]; a.plot(q.true, q.rmse_ref_formula, color=g, lw=1.4); a.plot(q.true, q.rmse_ref_MC, s, color=g, ms=4, clip_on=False, zorder=5, label=f'Reference, n = {n:,}')
a.set(xlabel='True change of the target group (years)', ylabel='Root mean squared error (years)', xlim=(0, 2.05), ylim=(0, 2.6)); a.legend(frameon=False, fontsize=7, loc='upper left', bbox_to_anchor=(-.02, 1.04), handletextpad=.4, labelspacing=.25)
b = ax[1]; n = np.geomspace(44, 1150, 200); SE = (5.95 - 4.68) / 3.92
for m, sm, g, s, l, mf in (('EN', 'clustered', '#333333', '^', 'BloodAge-EN, clustered', 'white'), ('EN', 'independent', '#333333', 'o', 'BloodAge-EN, independent', '#333333'), ('GB', 'independent', '#8a5cc2', 's', 'Gradient-boosted, indep.', '#8a5cc2')):
    q = C[(C.model == m) & (C.sampling == sm)]; b.plot(n, np.sqrt(2 * q.sigma_ref.iloc[0] ** 2 / n + (SE ** 2 if sm == 'clustered' else 0)), color=g, lw=1.4, ls='--' if sm == 'clustered' else '-'); b.plot(q.n, q.sd, s, color=g, mfc=mf, ms=4.5, label=l)
b.set_xscale('log'); b.set_xticks([50, 100, 200, 400, 1000], ['50', '100', '200', '400', '1,000']); b.minorticks_off(); b.set(xlabel='Adolescents per period', ylabel='SD of the corrected mean (years)', ylim=(0, 1.35)); b.legend(frameon=False, fontsize=7, loc='upper right', bbox_to_anchor=(1.06, 1.04), handletextpad=.2, labelspacing=.25)
c = ax[2]; q = B[B.fitted_on == 'reference']; AL = list(q.algorithm.unique()); PL = list(q.platform.unique())
for i, (p, g, s, l) in enumerate(zip(PL, ('#999999', '#2f8f6b', O_), 'osD', ('Constant shift', 'Slopes, same mean', 'Slopes, means 0.5 SD apart'))):
    v = q[q.platform == p].set_index('algorithm').bias.reindex(AL); c.plot(v, np.arange(5) + (i - 1) * .2, s, color=g, ms=5, mfc='white' if i == 0 else g, label=l)
c.axvline(0, color='#888', lw=.8, zorder=0); c.set_yticks(range(5), AL); c.invert_yaxis(); c.set(xlabel='Bias (years)', xlim=(-.55, .15)); c.legend(frameon=False, fontsize=7, loc='upper center', bbox_to_anchor=(.35, -.18), ncol=1, handletextpad=.3, labelspacing=.2)
p = c.get_position(); c.set_position([p.x0 + .045, p.y0, p.width - .045, p.height])
for k, z in zip('abc', ax): z.text(0 if k != 'c' else 0, 1.06, k, transform=z.transAxes, fontweight='bold', fontsize=11)
f.savefig(O + '.png', dpi=300); f.savefig(O + '.pdf'); f.savefig(O + '.tif', dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
