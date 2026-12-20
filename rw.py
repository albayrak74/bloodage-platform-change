# Rescaled bootstrap of primary sampling units (Rao & Wu 1988; Rao, Wu & Yue 1992): n-1 of the n units of a stratum are drawn with replacement and
# weighted by n/(n-1). Weights are realised as copies (multiplied by 2): n=2 -> one unit x 4, n=3 -> two units x 3. Drawing n of n units, as in the
# earlier versions, gives (n-1)/n of the variance, i.e. half with two units per stratum.
import numpy as np
def rw_pick(rng, units):
    n = len(units); k = {2: 4, 3: 3}[n]; return [units[j] for j in rng.integers(0, n, n - 1) for _ in range(k)]
