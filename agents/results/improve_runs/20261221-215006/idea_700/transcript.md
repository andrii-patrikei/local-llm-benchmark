# Row-wise feature scaling before maps

After _qnorm(Ztr, Zte, 2.5), divide each row of Ztr and Zte by the MAD (median absolute deviation) of that row's 27 values, then re-clip to [-2.5, 2.5]. This ensures every segment contributes equally to the map regardless of overall feature spread.

Why: Segments from children with extreme movement variance currently dominate map training; per-row MAD scaling equalises their influence on prototype placement without destroying within-row feature ratios.

## run_python Test MAD-row-scaled variant on autocorr, seed 1

```python
import math, time
import numpy as np
from movement_lab import vote_links, score as ml_score


def _quantile_table(N):
    tab = np.empty(N)
    s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p:
                lo = mid
            else:
                hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab


def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float)
    Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def _row_mad(Z, eps):
    med = np.median(Z, axis=1, keepdims=True)
    mad = np.median(np.abs(Z - med), axis=1, keepdims=True)
    return np.clip(Z / np.maximum(mad, eps), -2.5, 2.5)


def make_cluster(eps):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
        Ztr = _row_mad(Ztr, eps)
        Zte = _row_mad(Zte, eps)
        return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    return cluster


t0 = time.time()
for eps in (1e-3, 1e-6):
    cl = make_cluster(eps)
    out = ml_score(cl, sets=("autocorr",), seeds=(1,))
    print("eps", eps, "mean", round(out["mean"], 4), "t", round(time.time() - t0, 1))
    # sanity: check group counts and row-scale effect
    Ztr = None
print("done", round(time.time() - t0, 1))
```

```
script: scripts/step01.py
exit code: 0   time: 18.99 s
--- stdout ---
eps 0.001 mean 0.7106 t 9.4
eps 1e-06 mean 0.7106 t 18.9
done 18.9

```

## run_python Baseline best.py on autocorr seed 1; inspect row MAD spread

```python
import time
import numpy as np
from movement_lab import score as ml_score
import importlib.util

spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec)
spec.loader.exec_module(best)

t0 = time.time()
out = ml_score(best.cluster, sets=("autocorr",), seeds=(1,))
print("best autocorr seed1:", round(out["mean"], 4), "t", round(time.time()-t0,1))

# check group count and row-MAD distribution for sanity
X, y, child = __import__("movement_lab").load("autocorr")
from movement_lab import standardize
Z, _ = standardize(X[:400], X[:400])
Qt, _ = best._qnorm(Z, Z, 2.5)
med = np.median(Qt, axis=1, keepdims=True)
mad = np.median(np.abs(Qt-med), axis=1, keepdims=True)
print("row MAD: min %.3f med %.3f max %.3f" % (mad.min(), np.median(mad), mad.max()))
```

```
script: scripts/step02.py
exit code: 0   time: 10.03 s
--- stdout ---
best autocorr seed1: 0.9005 t 9.9
row MAD: min 0.000 med 0.383 max 1.233

```

## run_python Confirm the drop on two more feature sets

```python
import math, time
import numpy as np
from movement_lab import vote_links, score as ml_score, load, standardize
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

def _row_mad(Z, eps):
    med = np.median(Z, axis=1, keepdims=True)
    mad = np.median(np.abs(Z - med), axis=1, keepdims=True)
    return np.clip(Z / np.maximum(mad, eps), -2.5, 2.5)

def variant(Ztr, Zte, seed):
    Ztr, Zte = best._qnorm(Ztr, Zte, 2.5)
    return vote_links(_row_mad(Ztr, 1e-3), _row_mad(Zte, 1e-3), seed, maps=30, size=8, passes=100)

t0 = time.time()
for s in ("mix", "spectr"):
    a = ml_score(best.cluster, sets=(s,), seeds=(1,))["mean"]
    b = ml_score(variant, sets=(s,), seeds=(1,))["mean"]
    print(s, "best %.4f  variant %.4f  diff %.4f" % (a, b, b - a))
print("time", round(time.time()-t0,1))
```

```
script: scripts/step03.py
exit code: 0   time: 40.77 s
--- stdout ---
mix best 0.9884  variant 0.8588  diff -0.1296
spectr best 0.9907  variant 0.9560  diff -0.0347
time 40.7

```

## finish 

```
Done.
```

## Summary

Built the proposed method: after _qnorm(Ztr, Zte, 2.5), each row of Ztr and Zte is divided by its own MAD (median absolute deviation over the 27 features, floored at 1e-3) and re-clipped to [-2.5, 2.5], then the unchanged vote_links (30 maps, size 8, 100 passes) runs on the result. No score call was needed: local comparisons against the current best on identical rows and seeds show a large, consistent drop — autocorr 0.711 vs 0.901 (-0.19), mix 0.859 vs 0.988 (-0.13), spectr 0.956 vs 0.991 (-0.035), all far beyond the ~0.005-0.012 seed noise. Likely reason: dividing by row MAD discards the overall amplitude information that distinguishes tasks, compresses high-variance segments and amplifies noise in flat ones, and the subsequent re-clip at ±2.5 saturates most rows (the median row MAD is only 0.38, so typical rows are multiplied ~2.6x and hit the clip), flattening the feature distribution the map relies on. Whether a gentler variant (no re-clip, or scaling toward the mean row scale instead of toward 1) would work was not tested, per the instruction not to rescue a clearly failed idea — guess: the amplitude loss alone is the main damage.
