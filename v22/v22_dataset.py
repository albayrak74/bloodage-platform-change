# G5 v22: one analysis file from the public NHANES files (written independently of the v4-v21 scripts).
#  python3 v22_dataset.py <folder with .xpt/.dat files> <output.csv.gz>
# Adults >=20 y (not known pregnant, >=30 of 36 analytes; 1999-2018 also eligible for mortality follow-up) and adolescents 12-19 y.
import sys, json, numpy as np, pandas as pd
D, OUT = sys.argv[1].rstrip('/') + '/', sys.argv[2]
CHEM = 'LBXSAL LBXSCR LBXSGL LBXSAPSI LBXSUA LBXSBU LBXSTP LBXSCH LBXSTR LBXSGTSI LBXSATSI LBXSASSI LBXSLDSI LBXSTB LBXSCA LBXSPH LBXSNASI LBXSKSI LBXSCLSI LBXSC3SI LBXSIR'.split()
CBC = 'LBXWBCSI LBXLYPCT LBXMOPCT LBXNEPCT LBXEOPCT LBXBAPCT LBXRBCSI LBXHGB LBXHCT LBXMCVSI LBXMCHSI LBXMC LBXRDW LBXPLTSI LBXMPSI'.split()
F = {'A': ('DEMO', 'LAB18', 'LAB25', 1999), 'B': ('DEMO_B', 'L40_B', 'L25_B', 2001), 'C': ('DEMO_C', 'L40_C', 'L25_C', 2003)}
for i, k in enumerate('DEFGHIJ'): F[k] = (f'DEMO_{k}', f'BIOPRO_{k}', f'CBC_{k}', 2005 + 2 * i)
F['L'] = ('DEMO_L', 'BIOPRO_L', 'CBC_L', None)
rd = lambda f: pd.read_sas(D + f + '.xpt', format='xport')
def elig(y):
    t = [l.rstrip('\r\n').ljust(48) for l in open(f'{D}NHANES_{y}_{y+1}_MORT_2019_PUBLIC.dat', encoding='latin1')]
    return {float(l[:14]) for l in t if l[14] == '1' and l[45:48].strip() not in ('', '.')}
parts = []
for k, (a, b, c, y) in F.items():
    d, b, c = rd(a), rd(b), rd(c)
    b = b.rename(columns={v.replace('LBX', 'LBD'): v for v in CHEM if v not in b})
    w = 'WTMEC4YR' if k in 'AB' else 'WTMEC2YR'
    x = d.merge(b[['SEQN'] + CHEM], on='SEQN', how='left').merge(c[['SEQN'] + CBC], on='SEQN', how='left')
    x = x[(x.RIDAGEYR >= 12) & (x.RIDEXPRG != 1) & (x[CHEM + CBC].notna().sum(axis=1) >= 30)].copy()
    if k == 'A': x['LBXSCR'] = 1.013 * x.LBXSCR + 0.147
    if k == 'D': x['LBXSCR'] = 0.978 * x.LBXSCR - 0.016
    if y: x = x[(x.RIDAGEYR < 20) | x.SEQN.isin(elig(y))]
    x = x.assign(cycle=k, w=x[w], age=x.RIDAGEYR.clip(upper=80), female=(x.RIAGENDR == 2).astype(int))
    parts.append(x[x.w > 0][['SEQN', 'cycle', 'w', 'age', 'female', 'SDMVSTRA', 'SDMVPSU'] + CHEM + CBC])
X = pd.concat(parts, ignore_index=True)
X[['SEQN', 'age', 'SDMVSTRA', 'SDMVPSU']] = X[['SEQN', 'age', 'SDMVSTRA', 'SDMVPSU']].astype(int)
for v in CHEM + CBC: X[v] = X[v].round(5)
X['w'] = X.w.round(3); X.to_csv(OUT, index=False)
print(X[X.age >= 20].cycle.value_counts().sort_index().to_dict(), int((X[X.cycle != 'L'].age >= 20).sum())); print(X[X.age < 20].cycle.value_counts().sort_index().to_dict())
