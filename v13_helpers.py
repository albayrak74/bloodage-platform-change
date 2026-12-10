# NCHS 2017 bridging equations (BIOPRO_J; old = b*new + a, ALP on log10 scale) and published mean differences for the
# nine non-bridged chemistry analytes (cobas 6000 relative to DxC 660i, %), as used in harm_v4.py and v9_fixes.py.
import numpy as np
BRIDGE_J = {'LBXSAL': ('lin', 1.044, 0.01128), 'LBXSAPSI': ('log10', 1.001, -0.04294), 'LBXSASSI': ('lin', 1.018, 3.762), 'LBXSATSI': ('lin', 1.013, 2.688),
            'LBXSBU': ('lin', 1.001, 0.4488), 'LBXSCH': ('lin', 1.046, -2.203), 'LBXSCR': ('lin', 1.051, -0.06945), 'LBXSGTSI': ('lin', 0.8042, 2.363),
            'LBXSIR': ('lin', 0.9776, -4.494), 'LBXSLDSI': ('lin', 0.8568, 2.062), 'LBXSTR': ('lin', 0.9655, -7.020), 'LBXSUA': ('lin', 0.9323, 0.2326)}
NCHS_PCT = {'LBXSGL': 2.4, 'LBXSTP': 0.4, 'LBXSTB': -3.2, 'LBXSCA': -2.1, 'LBXSPH': -1.8, 'LBXSNASI': 0.8, 'LBXSKSI': -1.4, 'LBXSCLSI': -1.4, 'LBXSC3SI': 1.7}
def bridge(d):
    d = d.copy()
    for c, (ty, b, a) in BRIDGE_J.items():
        x = d[c]; d[c] = 10 ** (b * np.log10(x.clip(lower=0.1)) + a) if ty == 'log10' else (b * x + a)
    return d
def pct(d):
    d = d.copy()
    for c, p in NCHS_PCT.items(): d[c] = d[c] / (1 + p / 100)
    return d
