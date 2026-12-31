# G5 v22: PhenoAge and KDM rows of Tables 1 and 2, point estimates recalculated without code of v4-v21.  python3 v22_check_measures.py <data> <models> <results v18-v19>
import sys, numpy as np, pandas as pd
A_ = sys.argv[1:4]; sys.argv = ['x', A_[0], A_[1], '.', '0', '1']
import v22_reference_vs_target as V
from v22_reference_vs_target import *
DIFF = {'LBXSGL': 2.4, 'LBXSTP': .4, 'LBXSTB': -3.2, 'LBXSCA': -2.1, 'LBXSPH': -1.8, 'LBXSNASI': .8, 'LBXSKSI': -1.4, 'LBXSCLSI': -1.4, 'LBXSC3SI': 1.7}
def pub(T):
    R = unlg(T).copy()
    for c, p in DIFF.items(): R[:, AN.index(c)] /= 1 + p / 100
    return lg(R)
def wmed(v, w): o = np.argsort(v); c = np.cumsum(w[o]); return v[o][np.searchsorted(c, c[-1] / 2)]
def fac(T, C): T = T.copy(); T[:, C] -= sh[C]; return T
P8 = 'LBXSAL LBXSCR LBXSGL LBXLYPCT LBXMCVSI LBXRDW LBXSAPSI LBXWBCSI'.split(); J8 = [AN.index(c) for c in P8]
D0 = der.copy(); MD = D0.groupby('female')[AN].median()
for s in (0, 1): D0.loc[D0.female == s, AN] = D0.loc[D0.female == s, AN].fillna(MD.loc[s])
T0 = lg(D0[AN].values.astype(float)); ag = D0.age.values.astype(float); fit_ = []
for j in J8: k, q = np.polyfit(ag, T0[:, j], 1); fit_.append((k, q, np.std(T0[:, j] - k * ag - q), abs(np.corrcoef(ag, T0[:, j])[0, 1])))
k_, q_, s_, r_ = map(np.array, zip(*fit_)); den = ((k_ / s_) ** 2).sum(); rc = (r_ ** 2 / np.sqrt(1 - r_ ** 2)).sum() / (r_ / np.sqrt(1 - r_ ** 2)).sum()
e_ = ((T0[:, J8] - q_) * k_ / s_ ** 2).sum(1) / den - ag; SB = max(np.mean((e_ - e_.mean()) ** 2) - (1 - rc ** 2) / rc ** 2 * (ag.max() - ag.min()) ** 2 / (12 * 8), 1.)
def KDM(T, a, f): return (((T[:, J8] - q_) * k_ / s_ ** 2).sum(1) + a / SB) / (den + 1 / SB) - a
W = np.array([-.336, .0095 * 88.4, .1953 * .0555, -.0120, .0268, .3306, .00188, .0554])
def PA(T, a, f, d=.090165):  # C-reactive protein is constant within sex and cancels in differences between cycles
    R = unlg(T)[:, J8]; return (R @ W + .0804 * a) / d - a
C1 = pd.read_csv(A_[2] + '/v18_t_correction.csv'); I = SM['I', 'a']; sh = mu(SM['J', 'y'].T, SM['J', 'y'].sw()) - mu(SM['I', 'y'].T, SM['I', 'y'].sw()); rows = []
for m, F in (('KDM', KDM), ('PA', PA)):
    crp = lambda f: 0; cut = wmed(np.concatenate([F(SM[k, 'a'].T, SM[k, 'a'].age, SM[k, 'a'].f) for k in 'DEF']), np.concatenate([SM[k, 'a'].w for k in 'DEF'])) + 5
    for per, k in (('2017-18', 'J'), ('2021-23', 'L')):
        s = SM[k, 'a']
        for l, T in {'as measured': s.T, 'C1': eq(s.T), 'C2': pub(eq(s.T)), 'C3': fac(s.T, CI), 'C4': fac(eq(s.T), N9)}.items():
            for st, g in (('mean change', lambda x: x), ('older5 change', lambda x: 100. * (x > cut))):
                if m == 'PA' and st[0] == 'o': continue
                v = s.sw() @ g(F(T, s.age, s.f)) - I.sw() @ g(F(I.T, I.age, I.f)); rows.append((m, st, per, l, v, C1[(C1['stat'] == st) & (C1.period == per) & (C1['data'] == l) & (C1.measure == m)].value.iloc[0]))
D = pd.DataFrame(rows, columns=['measure', 'stat', 'period', 'data', 'recalculated', 'stored']); D['difference'] = D.recalculated - D.stored; D.round(4).to_csv('v22_check_measures.csv', index=False); print(D.round(3).to_string()); print(D.difference.abs().max())
