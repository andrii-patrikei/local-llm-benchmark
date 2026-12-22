# Pass 200 for all 30 maps

Keep clipping at ±3, 30 maps, size=8. Change passes from 100 to 200 per map. This doubles the training work per map to allow fuller convergence of prototypes and more stable link matrices. Everything else stays the same.

Why: The finding that 50-pass and 75-pass maps underperform suggests convergence matters more than map count; 200 passes may push each map past the saturation point that 100 passes only approaches, producing cleaner link matrices for the ensemble.

## run_python Run passes=200, clip=3 on one set/seed, check runtime and group count

```python
import time
import numpy as np
from movement_lab import load, standardize, vote_links, SETS

def _quantile_table(N):
    import math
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

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 3.0)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=200)

X, y, child = load("autocorr")
folds = __import__("movement_lab").folds(child, 1, k=9)
tr, te = folds[0], folds[1]
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
dt = time.time() - t0
print("time", round(dt,1), "s; groups", len(set(gtr)), len(set(gte)))
from movement_lab import hits
print("acc", hits(gtr, gte, y[tr], y[te]))
```

```
script: scripts/step01.py
exit code: 0   time: 0.59 s
--- stdout ---
time 0.5 s; groups 7 7
acc [ True  True False  True  True  True  True  True False  True False  True
  True  True  True  True False  True False  True False  True  True  True
 False  True False  True  True False  True  True False  True False  True
 False  True  True  True  True  True False  True  True  True  True  True]

```

## score Passes 200 (vs 100), clip 3.0 (vs 2.5), 30 maps size 8

```python
import math
import numpy as np
from movement_lab import vote_links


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


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 3.0)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=200)
```

```
mean 0.9012, best so far 0.9009 on the same seeds: +0.0002 (standard error 0.0014; children better / worse: 9 / 11)
  rqa       0.6620  (+0.0081)
  autocorr  0.8947  (-0.0046)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9711  (-0.0023)
time 53.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed variant: quantile-normalized features clipped at ±3 (vs ±2.5), vote_links with maps=30, size=8, and passes=200 (vs 100). On one set/seed it runs in ~0.5 s with 7 groups. The full score gives mean 0.9012 vs best 0.9009 (+0.0002, standard error 0.0014, children 9 better / 11 worse) — within seed noise. Per-feature changes are mixed (rqa +0.008, autocorr -0.005, tsfresh -0.002, spectr/mix unchanged). Conclusion: doubling map passes past 100 changes nothing meaningful; the maps evidently already saturate by ~100 passes, so link matrices and the ensemble vote are stable, and the clip change (2.5→3.0) likewise makes no detectable difference. The idea is neutral, not an improvement. (guess: the ensemble's per-map randomness dominates, so extra convergence per map is absorbed by the vote.)
