# G5 v5 analysis 1: third documented boundary (2017-March 2020 Roche cobas 6000 -> August 2021-August 2023 Roche cobas 8000; CBC unchanged)
# Prediction made from the NCHS bridging equations alone, then compared with the observed shift. No mortality data needed.
import pandas as pd, numpy as np, json, warnings
from v5_core import *
warnings.filterwarnings('ignore'); rng = np.random.default_rng(2026)
A = build_all(); W = strw(A)
SDREF = tr(A[A.cycle.isin(['D', 'E', 'F'])])[MARK].std()
# NCHS BIOPRO_L forward (cobas 6000 -> cobas 8000) and backward equations; analytes without a recommended adjustment are left unchanged
FWD = {'LBXSAPSI': (-0.6745, 1.106), 'LBXSATSI': (1.477, 0.9663), 'LBXSBU': (-0.09197, 0.9798), 'LBXSC3SI': (-1.341, 0.9788), 'LBXSCLSI': (-9.942, 1.088),
       'LBXSGL': (0.8089, 1.034), 'LBXSGTSI': (-1.031, 1.059), 'LBXSIR': (1.693, 1.008), 'LBXSKSI': (-0.2283, 1.083), 'LBXSLDSI': (-2.513, 1.021),
       'LBXSNASI': (-60.07, 1.432), 'LBXSTB': (-0.01772, 0.9881), 'LBXSTR': (0.8567, 1.012)}
BWD = {'LBXSAPSI': (0.6098, 0.9041), 'LBXSATSI': (-1.529, 1.035), 'LBXSBU': (0.09386, 1.021), 'LBXSC3SI': (1.37, 1.022), 'LBXSCLSI': (9.137, 0.919),
       'LBXSGL': (-0.7821, 0.9669), 'LBXSGTSI': (0.9735, 0.9444), 'LBXSIR': (-1.679, 0.9918), 'LBXSKSI': (0.2108, 0.923), 'LBXSLDSI': (2.46, 0.979),
       'LBXSNASI': (41.95, 0.6983), 'LBXSTB': (0.01793, 1.012), 'LBXSTR': (-0.8463, 0.9879)}
PCTDIFF = {'LBXSAL': 1.48, 'LBXSASSI': 0.59, 'LBXSCA': 0.84, 'LBXSCH': 0.61, 'LBXSCR': 1.25, 'LBXSPH': -2.23, 'LBXSTP': 3.13, 'LBXSUA': -0.04}  # % difference, no adjustment recommended
def apply(d, eq, pct=False):
    d = d.copy()
    for c, (a, b) in eq.items(): d[c] = a + b * d[c]
    if pct:
        for c, p in PCTDIFF.items(): d[c] = d[c] * (1 + p / 100)
    return d
def rescore(d): return score(d)
def std_step(d0, d1, c): return (std_mean(tr(d1), c, W) - std_mean(tr(d0), c, W)) / SDREF[c]
def analyse(pre, post, label):
    pf = rescore(apply(pre, FWD)); pf2 = rescore(apply(pre, FWD, pct=True)); lb = rescore(apply(post, BWD))
    out = dict(pre=label, n_pre=len(pre), n_post=len(post))
    out['observed_BA'] = std_mean(post, 'BA_en', W) - std_mean(pre, 'BA_en', W)
    out['observed_BIO'] = std_mean(post, 'yrs_BIO', W) - std_mean(pre, 'yrs_BIO', W); out['observed_CBC'] = std_mean(post, 'yrs_CBC', W) - std_mean(pre, 'yrs_CBC', W)
    out['predicted_BA'] = std_mean(pf, 'BA_en', W) - std_mean(pre, 'BA_en', W)
    out['predicted_BA_withpct'] = std_mean(pf2, 'BA_en', W) - std_mean(pre, 'BA_en', W)
    out['residual_after_backward_bridging'] = std_mean(lb, 'BA_en', W) - std_mean(pre, 'BA_en', W)
    h0, h1 = pre[pre.healthy], post[post.healthy]
    out['observed_BA_healthy'] = (h1.BA_en - h1.RIDAGEYR).mean() - (h0.BA_en - h0.RIDAGEYR).mean()
    for k in ('pre', 'post'):
        d = pre if k == 'pre' else post; d79 = d[d.RIDAGEYR < 80]; out[f'gap_w_{k}'] = np.average(d79.BA_en - d79.RIDAGEYR, weights=d79.w)
    return out
P, L, J = A[A.cycle == 'P'], A[A.cycle == 'L'], A[A.cycle == 'J']
res = [analyse(P, L, '2017-Mar 2020'), analyse(J, L, '2017-2018')]
# bootstrap (participants resampled within cycle)
B = []
for i in range(200):
    p = P.sample(len(P), replace=True, random_state=int(rng.integers(1e9))); l = L.sample(len(L), replace=True, random_state=int(rng.integers(1e9)))
    r = analyse(p, l, 'b'); B.append({k: r[k] for k in ['observed_BA', 'observed_BIO', 'observed_CBC', 'predicted_BA', 'residual_after_backward_bridging', 'observed_BA_healthy']})
B = pd.DataFrame(B)
for k in B: res[0][k + '_lo'], res[0][k + '_hi'] = np.percentile(B[k], [2.5, 97.5])
R = pd.DataFrame(res); R.to_csv('out/v5_t_third_boundary.csv', index=False); print(R.T.round(3).to_string())
# analyte-level: observed P->L step vs step implied by forward equations
pf = apply(P, FWD); rows = []
for c in MARK:
    obs = std_step(P, L, c); imp = (tr(pf)[c].mean() - tr(P)[c].mean()) / SDREF[c] if c in FWD else 0.0
    rows.append(dict(marker=c, name=NAMES[c], panel='CBC' if c in CBC else 'Biochemistry', bridged=c in FWD, observed_step_SD=obs, implied_step_SD=imp,
                     contrib_years=std_mean(L, 'y_' + c, W) - std_mean(P, 'y_' + c, W)))
S = pd.DataFrame(rows); S.to_csv('out/v5_t_third_steps.csv', index=False)
b = S[S.bridged]; print(S.round(3).to_string())
print('r bridged', np.corrcoef(b.observed_step_SD, b.implied_step_SD)[0, 1], 'mean|step| bio', S[S.panel == 'Biochemistry'].observed_step_SD.abs().mean(), 'cbc', S[S.panel == 'CBC'].observed_step_SD.abs().mean())
json.dump({'r_bridged': float(np.corrcoef(b.observed_step_SD, b.implied_step_SD)[0, 1]), 'mean_abs_bio': float(S[S.panel == 'Biochemistry'].observed_step_SD.abs().mean()),
           'mean_abs_cbc': float(S[S.panel == 'CBC'].observed_step_SD.abs().mean())}, open('out/v5_third_summary.json', 'w'), indent=1)
