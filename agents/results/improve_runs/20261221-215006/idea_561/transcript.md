# Winsorize features at 5th/95th percentile before quantile norm

Before applying _qnorm, clip each of the 27 feature columns to the range [5th percentile, 95th percentile] computed on Ztr. Then apply the standard _qnorm(Ztr, Zte, 2.5) on the already-winsorized features. For Zte, clip using the same percentiles from Ztr before quantile mapping. All other steps (30 maps, size 8, 100 passes, vote_links) remain identical.

Why: The features have outliers up to 16 sd; winsorizing before the quantile transform reduces the influence of extreme values on the rank ordering of the middle bulk, potentially giving a cleaner normal distribution for map training.

## run_python Check winsorize+qnorm runs, timing, group count, single-seed sanity

```python
import numpy as np
from movement_lab import score, load, SETS

# --- helpers copied from best.py ---
import math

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

def _winsorize(Ztr, Zte, p=0.05):
    lo = np.percentile(Ztr, 100.0 * p, axis=0)
    hi = np.percentile(Ztr, 100.0 * (1.0 - p), axis=0)
    return np.clip(Ztr, lo, hi), np.clip(Zte, lo, hi)

import time

def cluster_winsor(Ztr, Zte, seed, maps=30, size=8, passes=100, clip=2.5):
    Ztr, Zte = _winsorize(Ztr, Zte, 0.05)
    Ztr, Zte = _qnorm(Ztr, Zte, clip)
    from movement_lab import vote_links
    return vote_links(Ztr, Zte, seed, maps=maps, size=size, passes=passes)

# quick sanity on one set/seed
Ztr, Zte = None, None
from movement_lab import folds
X, y, child = load("autocorr")
from movement_lab import standardize
fl = folds(child, seed=1, k=9)
i_tr = np.array([i for f in fl[:-1] for i in f])
i_te = np.array(fl[-1])
Ztr0, Zte0 = standardize(X[i_tr], X[i_te])
t0 = time.time()
gtr, gte = cluster_winsor(Ztr0, Zte0, 1)
t1 = time.time()
print("groups tr:", sorted(set(gtr.tolist())), "te:", sorted(set(gte.tolist())))
print("time:", t1 - t0)

# compare with plain best (no winsorize) same seed/set
def cluster_best(Ztr, Zte, seed):
    Ztr2, Zte2 = _qnorm(Ztr, Zte, 2.5)
    from movement_lab import vote_links
    return vote_links(Ztr2, Zte2, seed, maps=30, size=8, passes=100)

gtr_b, gte_b = cluster_best(Ztr0, Zte0, 1)
from movement_lab import hits
h_w = hits(gtr, gte, y[i_tr], y[i_te])
h_b = hits(gtr_b, gte_b, y[i_tr], y[i_te])
print("hits winsor:", h_w, " hits best:", h_b)
```

```
script: scripts/step01.py
exit code: 0   time: 4.14 s
--- stdout ---
groups tr: [0, 1, 2, 3, 4, 5, 6] te: [0, 1, 2, 3, 4, 5, 6]
time: 2.0709457397460938
hits winsor: [ True  True  True  True  True  True  True  True False  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True False False  True  True
  True  True  True False False False False False  True  True  True False]  hits best: [ True  True  True  True  True  True  True  True False  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True False False  True  True
  True  True  True False False False False False  True  True  True False]

```

## score Winsorize at 5th/95th percentile before quantile norm, then same vote_links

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


def _winsorize(Ztr, Zte, p=0.05):
    lo = np.percentile(Ztr, 100.0 * p, axis=0)
    hi = np.percentile(Ztr, 100.0 * (1.0 - p), axis=0)
    return np.clip(Ztr, lo, hi), np.clip(Zte, lo, hi)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _winsorize(Ztr, Zte, 0.05)
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8984, best so far 0.9009 on the same seeds: -0.0025 (standard error 0.0018; children better / worse: 11 / 16)
  rqa       0.6516  (-0.0023)
  autocorr  0.8958  (-0.0035)
  spectr    0.9884  (-0.0012)
  mix       0.9873  (-0.0012)
  tsfresh   0.9688  (-0.0046)
time 26.7 s. Score calls left: 2.
```

## score Milder winsorization at 10th/90th percentile before quantile norm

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


def _winsorize(Ztr, Zte, p=0.10):
    lo = np.percentile(Ztr, 100.0 * p, axis=0)
    hi = np.percentile(Ztr, 100.0 * (1.0 - p), axis=0)
    return np.clip(Ztr, lo, hi), np.clip(Zte, lo, hi)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _winsorize(Ztr, Zte, 0.10)
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8928, best so far 0.9009 on the same seeds: -0.0081 (standard error 0.0023; children better / worse: 11 / 31)
  rqa       0.6481  (-0.0058)
  autocorr  0.8947  (-0.0046)
  spectr    0.9873  (-0.0023)
  mix       0.9688  (-0.0197)
  tsfresh   0.9653  (-0.0081)
time 35.8 s. Score calls left: 1.
```

## finish 

```
Done.
```

## Summary

Built the proposed idea: clip each of the 27 feature columns to [5th, 95th] percentile (computed on Ztr, applied to Zte) before the quantile norm, then the identical vote_links pipeline (30 maps, size 8, 100 passes). Result on the fixed scorer: mean 0.8984 vs best 0.9009 (-0.0025, se 0.0018), consistently slightly negative on all five feature sets. I also tried a milder 10%/90% clip once: mean 0.8928 (-0.0081), clearly worse. Conclusion: winsorizing before the quantile transform does not help and hurts. Most likely reason (guess, not separately tested): the rank/quantile transform is already invariant to any monotone transformation of a feature, so winsorizing cannot change the ordering of the middle bulk — it only creates ties in the tails, collapsing tail information and making extreme test rows map to the same extreme quantile, which slightly degrades map training. I did not pursue further variants.
