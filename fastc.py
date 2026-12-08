import numpy as np, numba
@numba.njit(cache=True)
def _cidx(t, e, s, w, tie_cens):
    n = len(t); o = np.argsort(t); t = t[o]; e = e[o]; s = s[o]; w = w[o]
    rk = np.empty(n, np.int64); so = np.argsort(s); r = 0
    for k in range(n):
        if k > 0 and s[so[k]] != s[so[k-1]]: r += 1
        rk[so[k]] = r + 1
    m = r + 2; tree = np.zeros(m + 1); tot = 0.0
    conc = 0.0; tie = 0.0; comp = 0.0; hi = n - 1
    while hi >= 0:
        lo = hi
        while lo > 0 and t[lo-1] == t[hi]: lo -= 1
        # optionally count censored at same time as comparable
        for i in range(lo, hi + 1):
            if e[i] == 1 and w[i] > 0:
                q1 = 0.0; k = rk[i] - 1
                while k > 0: q1 += tree[k]; k -= k & (-k)
                q2 = 0.0; k = rk[i]
                while k > 0: q2 += tree[k]; k -= k & (-k)
                c_less = q1; c_eq = q2 - q1; c_tot = tot
                if tie_cens:
                    for j in range(lo, hi + 1):
                        if e[j] == 0:
                            c_tot += w[j]
                            if s[j] < s[i]: c_less += w[j]
                            elif s[j] == s[i]: c_eq += w[j]
                conc += w[i] * c_less; tie += w[i] * c_eq; comp += w[i] * c_tot
        for i in range(lo, hi + 1):
            k = rk[i]
            while k <= m: tree[k] += w[i]; k += k & (-k)
            tot += w[i]
        hi = lo - 1
    return (conc + 0.5 * tie) / comp
def cidx(t, e, s, w=None, tie_cens=True):
    t = np.asarray(t, float); e = np.asarray(e, np.int64); s = np.asarray(s, float)
    w = np.ones(len(t)) if w is None else np.asarray(w, float)
    return _cidx(t, e, s, w, tie_cens)
