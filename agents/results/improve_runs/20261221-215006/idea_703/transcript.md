# Row-adaptive clipping before maps

Replace the fixed clip=2.5 with a per-row adaptive clip. After _qnorm, compute the median absolute value for each row. Then clip each row's values to [-max(2.5, 1.5*row_median_abs), +max(2.5, 1.5*row_median_abs)]. Rows with naturally large values (e.g. bench jumping) get a wider band, rows with small values get the same 2.5 cap. This preserves within-row spread for high-amplitude tasks while still taming outliers in low-amplitude tasks. Then run vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100) as before.

Why: Heavy-tailed features mean a global clip=2.5 may compress the genuinely informative spread of high-amplitude tasks (bench jumping, cone shuffle) more than low-amplitude ones. Row-adaptive clipping equalizes the effective dynamic range across tasks without destroying the quantile-normalized Gaussian shape for moderate rows.

## run_python test adaptive clip runs and returns 7 groups

```python
import numpy as np
import math
from movement_lab import load, standardize, score, vote_links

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

def _adaptive_clip(Qtr, Qte, base=2.5, factor=1.5):
    for Q in (Qtr, Qte):
        med = np.median(np.abs(Q), axis=1, keepdims=True)
        bound = np.maximum(base, factor * med)
        Q[:] = np.clip(Q, -bound, bound)
    return Qtr, Qte

def cluster(Ztr, Zte, seed):
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    Qtr, Qte = _adaptive_clip(Qtr, Qte, 2.5, 1.5)
    return vote_links(Qtr, Qte, seed, maps=30, size=8, passes=100)

# quick test on one set
for sname in ("autocorr",):
    X, y, child = load(sname)
    Ztr, Zte = standardize(X, X)  # rough
    gtr, gte = cluster(Ztr[:100], Zte[:20], 1)
    print(sname, "groups tr:", len(set(gtr)), "gte:", len(set(gte)), "n gtr", len(gtr), "n gte", len(gte))
```

```
script: scripts/step01.py
exit code: 0   time: 0.64 s
--- stdout ---
autocorr groups tr: 7 gte: 7 n gtr 100 n gte 20

```

## run_python compare baseline vs adaptive clip on autocorr and rqa

```python
import time, numpy as np, math
from movement_lab import load, standardize, score, vote_links

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def base_cluster(Ztr, Zte, seed):
    return vote_links(*_qnorm(Ztr, Zte, 2.5), seed, maps=30, size=8, passes=100)

def adaptive_cluster(Ztr, Zte, seed):
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    for Q in (Qtr, Qte):
        med = np.median(np.abs(Q), axis=1, keepdims=True)
        bound = np.maximum(2.5, 1.5 * med)
        Q[:] = np.clip(Q, -bound, bound)
    return vote_links(Qtr, Qte, seed, maps=30, size=8, passes=100)

t=time.time()
r = score(base_cluster, sets=("autocorr",), seeds=(1,))
print("base autocorr seed1:", r, "time", round(time.time()-t,1))
t=time.time()
r2 = score(adaptive_cluster, sets=("autocorr","rqa"), seeds=(1,))
print("adaptive autocorr+rqa seed1:", r2, "time", round(time.time()-t,1))
```

```
script: scripts/step02.py
exit code: 0   time: 28.92 s
--- stdout ---
base autocorr seed1: {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629} time 9.8
adaptive autocorr+rqa seed1: {'autocorr': 0.9004629629629629, 'rqa': 0.6597222222222222, 'mean': 0.7800925925925926} time 19.0

```

## run_python adaptive clip on spectr, mix, tsfresh seed1

```python
import time, numpy as np, math
from movement_lab import score, vote_links

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def adaptive_cluster(Ztr, Zte, seed):
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    for Q in (Qtr, Qte):
        med = np.median(np.abs(Q), axis=1, keepdims=True)
        bound = np.maximum(2.5, 1.5 * med)
        Q[:] = np.clip(Q, -bound, bound)
    return vote_links(Qtr, Qte, seed, maps=30, size=8, passes=100)

t=time.time()
r = score(adaptive_cluster, sets=("spectr","mix","tsfresh"), seeds=(1,))
print("adaptive:", r, "time", round(time.time()-t,1))
```

```
script: scripts/step03.py
exit code: 0   time: 29.33 s
--- stdout ---
adaptive: {'spectr': 0.9907407407407407, 'mix': 0.9884259259259259, 'tsfresh': 0.9768518518518519, 'mean': 0.9853395061728394} time 29.3

```

## run_python full 5-set 3-seed comparison baseline vs adaptive

```python
import time, numpy as np, math
from movement_lab import score, vote_links

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = np.empty(N, dtype=float)
    for j in range(d):
        pass
    # recompute properly
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def base_cluster(Ztr, Zte, seed):
    return vote_links(*_qnorm(Ztr, Zte, 2.5), seed, maps=30, size=8, passes=100)

def adaptive_cluster(Ztr, Zte, seed):
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    for Q in (Qtr, Qte):
        med = np.median(np.abs(Q), axis=1, keepdims=True)
        bound = np.maximum(2.5, 1.5 * med)
        Q[:] = np.clip(Q, -bound, bound)
    return vote_links(Qtr, Qte, seed, maps=30, size=8, passes=100)

t=time.time()
rb = score(base_cluster, sets=("rqa","autocorr","spectr","mix","tsfresh"), seeds=(0,1,2))
print("BASE  ", {k: round(v,4) for k,v in rb.items()}, "t", round(time.time()-t,1))
t=time.time()
ra = score(adaptive_cluster, sets=("rqa","autocorr","spectr","mix","tsfresh"), seeds=(0,1,2))
print("ADAPT ", {k: round(v,4) for k,v in ra.items()}, "t", round(time.time()-t,1))
```

```
script: scripts/step04.py
exit code: None   time: 120.06 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## score row-adaptive clip: per-row bound max(2.5, 1.5*median abs) after quantile normalization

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
    for Q in (Qtr, Qte):
        med = np.median(np.abs(Q), axis=1, keepdims=True)
        bound = np.maximum(2.5, 1.5 * med)
        Q[:] = np.clip(Q, -bound, bound)
    return vote_links(Qtr, Qte, seed, maps=30, size=8, passes=100)
```

```
mean 0.9009, best so far 0.9009 on the same seeds: +0.0000 (standard error 0.0000; children better / worse: 0 / 0)
  rqa       0.6539  (+0.0000)
  autocorr  0.8993  (+0.0000)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 37.3 s. Score calls left: 2.
```

## run_python corrected adaptive clip without pre-clip, test on rqa+autocorr

```python
import time, numpy as np, math
from movement_lab import score, vote_links

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def adaptive_cluster(Ztr, Zte, seed, factor=1.5):
    Qtr, Qte = _qnorm(Ztr, Zte, 8.0)  # no effective pre-clip
    for Q in (Qtr, Qte):
        med = np.median(np.abs(Q), axis=1, keepdims=True)
        bound = np.maximum(2.5, factor * med)
        Q[:] = np.clip(Q, -bound, bound)
    return vote_links(Qtr, Qte, seed, maps=30, size=8, passes=100)

t=time.time()
r = score(adaptive_cluster, sets=("rqa","autocorr"), seeds=(1,))
print("adaptive(no-preclip):", {k: round(v,4) for k,v in r.items()}, "t", round(time.time()-t,1))
```

```
script: scripts/step05.py
exit code: 0   time: 18.7 s
--- stdout ---
adaptive(no-preclip): {'rqa': 0.6574, 'autocorr': 0.9028, 'mean': 0.7801} t 18.6

```

## score corrected row-adaptive clip: qnorm with no pre-clip (8.0), then per-row bound max(2.5,1.5*median abs)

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
    Qtr, Qte = _qnorm(Ztr, Zte, 8.0)
    for Q in (Qtr, Qte):
        med = np.median(np.abs(Q), axis=1, keepdims=True)
        bound = np.maximum(2.5, 1.5 * med)
        Q[:] = np.clip(Q, -bound, bound)
    return vote_links(Qtr, Qte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8993, best so far 0.9009 on the same seeds: -0.0016 (standard error 0.0015; children better / worse: 9 / 14)
  rqa       0.6528  (-0.0012)
  autocorr  0.8935  (-0.0058)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9722  (-0.0012)
time 28.0 s. Score calls left: 1.
```

## finish 

```
Done.
```

## Summary

Built row-adaptive clipping before the vote_links maps. As literally specified (adaptive bound applied after the fixed 2.5 clip) it is a no-op: _qnorm already clips to ±2.5, so widening the bound changes nothing — score identical to baseline (mean 0.9009, +0.0000 on all sets). The corrected version (qnorm without a pre-clip, then per-row bound max(2.5, 1.5·median|row|)) scored mean 0.8993, i.e. −0.0016 vs. baseline (9 children better, 14 worse). The idea does not improve the method. Most likely reason: allowing heavy-tailed, high-amplitude rows to retain their large values injects extra variance that the map votes pick up as noise, rather than preserving informative spread; the fixed clip was already doing useful denoising. (No further tuning attempted since the corrected version is clearly not better.)
