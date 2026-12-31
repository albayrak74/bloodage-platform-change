# G5 v23: simulation and closed-form check of target-fitted and reference-fitted calibration transfer.
# Added on 31 December 2026, after all v4-v22 results were known. No participant data are used: weights are the coefficients of BloodAge-EN
# (Supplementary Table 3) divided by the age slope of the reference model, platform shifts are the adolescent steps (correction-factor table).
# (A) constant platform shift: RMSE of the estimated change of the target mean, mean shift fitted on target or reference, by size of the true change and of the reference group.
# (B) platform effect with a slope and a reference group centred elsewhere: bias of four further algorithms.  (C) closed form against the NHANES subsampling experiment (Table of reference-group size).
# python3 v23_simulation.py <output folder> <replicates> <v22_t_size2.csv>
import sys, numpy as np, pandas as pd
OUT, NR = sys.argv[1] + '/', int(sys.argv[2])
# analyte: beta per SD, SD in derivation (model scale), adolescent step on the model scale, slope of the NCHS backward equation (1 = none)
P = {'ALT': (-.316, .470, np.log(.830), 1.013), 'ALB': (-.237, .336, -.25, 1.044), 'AST': (.168, .333, np.log(.844), 1.018), 'GGT': (.158, .661, np.log(.994), .8042), 'CL': (-.131, 2.994, -2.55, 1),
     'K': (.083, .349, .14, 1), 'GLU': (.079, .252, np.log(1.007), 1), 'ALP': (.077, .317, np.log(1.134), 1.001), 'LDH': (.072, .215, np.log(1.215), .8568), 'NA': (.058, 2.401, 1.36, 1), 'BUN': (.057, 6.095, .09, 1.001),
     'HCO3': (-.053, 2.310, .92, 1), 'UA': (.049, 1.455, -.04, .9323), 'P': (.041, .563, -.10, 1), 'TP': (.039, .493, -.03, 1), 'CR': (.030, .284, np.log(1.011), 1.051), 'FE': (-.022, 35.73, 10., .9776), 'CHOL': (-.015, 42.01, -1.1, 1.046),
     'TG': (.012, .610, np.log(1.013), .9655), 'BIL': (-.011, .381, np.log(.810), 1), 'CA': (.009, .382, -.03, 1)}
Q = np.array(list(P.values())); BS = .086           # age slope per year of the reference model, recovered from the albumin row of the correction-factor table
W, D, SL = Q[:, 0] / BS, Q[:, 2] / Q[:, 1], 1 / Q[:, 3]; p = len(W)
R = np.full((p, p), .1) + .9 * np.eye(p); L = np.linalg.cholesky(R); SG = np.sqrt(W @ R @ W)
psd = lambda C, e: (lambda l, U: (U * np.clip(l, 1e-10, None) ** e) @ U.T)(*np.linalg.eigh(C))
PG = np.r_[.01, np.arange(.025, .98, .025), .99]
def fit(a, B, A):
    mb, ma, sb, sa = B.mean(0), A.mean(0), B.std(0, ddof=1), A.std(0, ddof=1)
    if a == 'Mean shift': return lambda V: V + mb - ma
    if a == 'Mean and SD': return lambda V: (V - ma) / sa * sb + mb
    if a == 'CORAL': M = psd(np.cov(A.T), -.5) @ psd(np.cov(B.T), .5); return lambda V: (V - ma) @ M + mb
    if a == 'Quantile mapping': qb, qa = np.quantile(B, PG, axis=0), np.quantile(A, PG, axis=0); return lambda V: np.column_stack([V[:, j] + np.interp(V[:, j], qa[:, j], (qb - qa)[:, j]) for j in range(p)])
    n1 = len(A); g = (ma - mb) / sb; Z = (A - mb) / sb; d = Z.var(0, ddof=1); gb, t2, m, v = g.mean(), g.var(ddof=1), d.mean(), d.var(ddof=1); al, be = (2 * v + m * m) / v, (m * v + m ** 3) / v; gs, ds = g.copy(), d.copy()
    for _ in range(200):
        gn = (n1 * t2 * g + ds * gb) / (n1 * t2 + ds); dn = (be + .5 * ((Z - gn) ** 2).sum(0)) / (n1 / 2 + al - 1); e = max(abs(gn - gs).max(), abs(dn - ds).max()); gs, ds = gn, dn
        if e < 1e-8: break
    return lambda V: (V - sb * gs - mb) / np.sqrt(ds) + mb
ALG = ['Mean shift', 'Mean and SD', 'Quantile mapping', 'CORAL', 'ComBat type']
rng = np.random.default_rng(230000); X = lambda n: rng.standard_normal((n, p)) @ L.T
print('shift of the score, years', W @ D, ' SD of the score', SG)
# (A) sufficient statistics: means only
rows = []; NT = 5000
for nR in (100, 200, 400, 1000):
    e = (rng.standard_normal((20000, p)) @ L.T) @ W   # score means are normal; scale by 1/sqrt(n)
    f = (rng.standard_normal((20000, p)) @ L.T) @ W
    for t in (0, .25, .5, .75, 1, 1.5, 2):
        est = t + e * np.sqrt(2 / NT) - f * np.sqrt(2 / nR)
        rows.append((nR, t, np.sqrt(((est - t) ** 2).mean()), SG * np.sqrt(2 / NT + 2 / nR), t))
A = pd.DataFrame(rows, columns=['n_ref', 'true', 'rmse_ref_MC', 'rmse_ref_formula', 'rmse_target_fitted']); A.to_csv(OUT + 'v23_t_simA.csv', index=False); print(A.round(3).to_string())
# (B) slope and offset, full data; true change 1 year through albumin in the target only
rows = []; v = np.zeros(p); v[1] = 1 / W[1]
for name, sl, off in (('constant shift', np.ones(p), 0.), ('slopes, same centre', SL, 0.), ('slopes, reference 0.5 SD away', SL, .5)):
    o = off * np.sign(W * (sl - 1)) if off else np.zeros(p)   # signs chosen so that the errors of all analytes add up (worst case)
    y = lambda Z: sl * Z + D
    for r in range(NR):
        T0, T1, R0, R1 = X(NT), y(X(NT) + v), X(1000) + o, y(X(1000) + o)
        for a in ALG:
            for g, (b_, a_) in (('target', (T0, T1)), ('reference', (R0, R1))): rows.append((name, a, g, (fit(a, b_, a_)(T1).mean(0) - T0.mean(0)) @ W))
B = pd.DataFrame(rows, columns=['platform', 'algorithm', 'fitted_on', 'est']); B = B.groupby(['platform', 'algorithm', 'fitted_on'], sort=False).est.agg(mean='mean', sd='std').reset_index(); B['bias'] = B['mean'] - 1; B.to_csv(OUT + 'v23_t_simB.csv', index=False); print(B.round(3).to_string())
o = .5 * np.sign(W * (SL - 1)); print('closed form, mean shift, offset 0.5 SD: bias', -np.sum(W * (SL - 1) * o), 'and slope acting on the added change', W[1] * (SL[1]) * v[1])
# (C) closed form against the NHANES experiment on the size of the reference group (v22_t_size2.csv: persons drawn with replacement)
Z = pd.read_csv(sys.argv[3]); SEC = (5.95 - 4.68) / 3.92; rows = []   # SEC: standard error of the adolescent shift in Table 1 (clustered survey)
for m in ('EN', 'GB'):
    q = Z[(Z.model == m) & (Z.sampling == 'independent')]; sig = np.exp(np.mean(np.log(q.sd / np.sqrt(2 / q.n))))
    for _, r in Z[Z.model == m].iterrows(): rows.append((m, r.sampling, r.n, r.sd, np.sqrt(2 * sig ** 2 / r.n + (SEC ** 2 if r.sampling == 'clustered' else 0)) if r.sampling == 'independent' or m == 'EN' else np.nan, sig))
C = pd.DataFrame(rows, columns=['model', 'sampling', 'n', 'sd', 'formula', 'sigma_ref']); C['ratio'] = C.formula / C.sd; C.to_csv(OUT + 'v23_t_simC.csv', index=False); print('SE clustered', SEC); print(C.round(3).to_string())
