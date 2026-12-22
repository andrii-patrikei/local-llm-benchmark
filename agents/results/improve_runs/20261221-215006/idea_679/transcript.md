# Rank-then-Gaussian before clipping

Replace the current _qnorm function with a two-step approach: first, compute rank-based normalisation using the quantile table (as now), then apply a power transform to push mid-range values closer together — specifically, map each normalised value v through sign(v)*|v|^0.7 before clipping at ±2.5. This compresses the tails slightly while expanding the mid-range where most rows live, making the Manhattan distances more sensitive to differences among the bulk of the data.

Why: The features are heavy-tailed but quantile normalisation already maps ranks to a Gaussian scale; the remaining information loss comes from the linear distance metric treating all feature differences equally. A power transform on the quantile values redistributes the resolution: mid-range rows (which carry most task-distinguishing signal) get more Manhattan distance separation, while extreme rows that survive clipping still retain some tail information rather than being fully equalised.

## run_python sanity check the power transform distribution

```python
import math
import numpy as np
from movement_lab import load, folds, score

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

def _qnorm_pow(Ztr, Zte, clip, alpha=0.7):
    Qtr, Qte = _qnorm(Ztr, Zte, clip)
    Qtr = np.sign(Qtr) * np.abs(Qtr) ** alpha
    Qte = np.sign(Qte) * np.abs(Qte) ** alpha
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

# quick sanity: distribution comparison
X, y, child = load("mix")
from movement_lab import standardize
Ztr, Zte = standardize(X[:300], X[300:])
Q0, _ = _qnorm(Ztr, Zte, 2.5)
Q1, _ = _qnorm_pow(Ztr, Zte, 2.5)
print("sd before:", Q0.std(), "after:", Q1.std())
print("mean abs before:", np.abs(Q0).mean(), "after:", np.abs(Q1).mean())
print("range:", Q1.min(), Q1.max())
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
sd before: 0.9886233039823362 after: 0.9126841116218202
mean abs before: 0.7938412364566314 after: 0.7979093771543779
range: -1.8991444823309347 1.8991444823309347

```

## run_python test power-transform version vs best on autocorr seed 1

```python
import math
import numpy as np
from movement_lab import load, folds, score
import best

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

def cluster_pow(Ztr, Zte, seed):
    from movement_lab import vote_links
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    Qtr = np.clip(np.sign(Qtr) * np.abs(Qtr) ** 0.7, -2.5, 2.5)
    Qte = np.clip(np.sign(Qte) * np.abs(Qte) ** 0.7, -2.5, 2.5)
    return vote_links(Qtr, Qte, seed, maps=30, size=8, passes=100)

import time
t0 = time.time()
r_new = score(cluster_pow, sets=("autocorr",), seeds=(1,))
t1 = time.time()
print("new:", r_new, f"{t1-t0:.1f}s")
r_old = score(best.cluster, sets=("autocorr",), seeds=(1,))
print("old:", r_old)
```

```
script: scripts/step02.py
exit code: 0   time: 19.71 s
--- stdout ---
new: {'autocorr': 0.8935185185185185, 'mean': 0.8935185185185185} 9.8s
old: {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}

```

## score Rank-Gaussian then power transform v -> sign(v)*|v|^0.7 before clip, then vote_links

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
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    Qtr = np.clip(np.sign(Qtr) * np.abs(Qtr) ** 0.7, -2.5, 2.5)
    Qte = np.clip(np.sign(Qte) * np.abs(Qte) ** 0.7, -2.5, 2.5)
    return vote_links(Ztr=Qtr, Zte=Qte, seed=seed, maps=30, size=8, passes=100)
```

```
mean 0.8905, best so far 0.9009 on the same seeds: -0.0104 (standard error 0.0030; children better / worse: 8 / 28)
  rqa       0.6481  (-0.0058)
  autocorr  0.8831  (-0.0162)
  spectr    0.9861  (-0.0035)
  mix       0.9757  (-0.0127)
  tsfresh   0.9595  (-0.0139)
time 30.0 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the "Rank-then-Gaussian before clipping" idea: kept the existing quantile-normalisation (rank -> Gaussian quantile table, clip ±2.5) from the current best (mean 0.9009), then applied the power transform sign(v)*|v|^0.7 before clipping, feeding the result into vote_links(30 maps, size 8). The scorer gives mean 0.8905 vs best 0.9009 — a drop of -0.0104 (SE 0.0030), worse on 28 of 36 children, and worse on four of the five feature sets (autocorr -0.0162, tsfresh -0.0139, mix -0.0127, rqa -0.0058; only spectr roughly unchanged). Most likely reason: after quantile normalisation the values are already on a Gaussian scale, and compressing the mid-range with exponent 0.7 shrinks the Manhattan distances between the bulk of rows — exactly the rows that carry the task-distinguishing signal — while the surviving tail rows contribute almost nothing after clipping. The equal-weight distance on Gaussian quantiles was already near-optimal, so redistributing resolution away from the mid-range loses information rather than gaining separation. Guess: the mid-range rows are precisely where the task signal lives, so compressing them is the wrong direction; expanding (exponent > 1) might have helped, but that is a different idea and was not tested.
