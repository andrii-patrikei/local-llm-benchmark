# Rank features by cluster separation weight

After vote_links produces gtr (training groups), compute for each of the 27 features the between-group variance divided by within-group variance (F-ratio) using gtr. Rank features by this ratio. Then retrain the 30-map ensemble using only the top-20 features. Keep quantile normalization and clip=2.5, size=8, passes=100.

Why: The five feature sets vary in discriminative quality (rqa is weak, tsfresh strong), and within a single run some of the 27 features are uninformative or noisy for the actual task structure. Selectively dropping the weakest 7 should sharpen each map's winner assignment without losing real signal.

## run_python Inspect vote_links signature and source

```python
import movement_lab as ml
import inspect
print(inspect.signature(ml.vote_links))
print(inspect.getsource(ml.vote_links))
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
(Ztr, Zte, seed, maps=10, size=5, passes=200)
def vote_links(Ztr, Zte, seed, maps=10, size=5, passes=200):
    """Several short robust maps vote: two segments are alike if the maps put them into the
    same node or into linked nodes. Then spectral clustering of the segments."""
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)      # test rows, same space
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


```

## read_file best.py

```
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
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

## run_python Test two-pass feature-selected vote_links runtime on autocorr

```python
import numpy as np, time
import movement_lab as ml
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

import math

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

def _fratio(Z, g):
    K = g.max() + 1
    N, d = Z.shape
    cnt = np.bincount(g, minlength=K).astype(float)
    tot = Z.sum(0)
    grand = tot / N
    sq = (Z**2).sum(0)
    # within-group sum of squares
    ssb = 0.0
    ssw = np.zeros(d)
    gm_sum = np.zeros((K, d))
    for k in range(K):
        m = g == k
        if cnt[k] == 0: continue
        mk = Z[m]
        ssw += ((mk - mk.mean(0))**2).sum(0)
        ssb += cnt[k] * ((mk.mean(0) - grand)**2)
    with np.errstate(divide='ignore', invalid='ignore'):
        F = ssb / (K - 1) / (ssw / (N - K))
    return np.nan_to_num(F, nan=0.0)

def cluster(Ztr, Zte, seed, topk=20):
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    gtr, _ = vote_links(Qtr, Qte, seed, maps=30, size=8, passes=100)
    F = _fratio(Qtr, gtr)
    idx = np.argsort(F)[::-1][:topk]
    return vote_links(Qtr[:, idx], Qte[:, idx], seed, maps=30, size=8, passes=100)

X, y, ch = ml.load("autocorr")
Ztr, Zte = ml.standardize(X, y[:0] if False else None) if False else (None, None)
# simpler: use folds
folds = ml.folds(ch, 1, k=9)
tr = folds[0]; te = folds[1]
A = X[tr]; B = X[te]
Ztr, Zte = ml.standardize(A, B)
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time()-t0, "groups", np.unique(gtr), np.unique(gte))
t0 = time.time()
_, _ = cluster(Ztr, Zte, 2)
print("second time", time.time()-t0)
```

```
script: scripts/step02.py
exit code: 0   time: 1.18 s
--- stdout ---
time 0.5042557716369629 groups [0 1 2 3 4 5 6] [0 1 2 3 4 5 6]
second time 0.5644645690917969

```

## run_python Compare baseline vs feature-selected version on two sets, seeds 1-3

```python
import numpy as np, time, math
import movement_lab as ml
from movement_lab import vote_links

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def _fratio(Z, g):
    K = g.max() + 1; N, d = Z.shape
    cnt = np.bincount(g, minlength=K).astype(float)
    grand = Z.mean(0)
    ssw = np.zeros(d); ssb = 0.0
    for k in range(K):
        m = g == k
        if cnt[k] == 0: continue
        mk = Z[m]
        ssw += ((mk - mk.mean(0))**2).sum(0)
        ssb += cnt[k] * ((mk.mean(0) - grand)**2)
    with np.errstate(divide='ignore', invalid='ignore'):
        F = ssb / max(K - 1, 1) / (ssw / max(N - K, 1))
    return np.nan_to_num(F, nan=0.0)

def base(Ztr, Zte, seed):
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Qtr, Qte, seed, maps=30, size=8, passes=100)

def sel(Ztr, Zte, seed, topk=20):
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    gtr, _ = vote_links(Qtr, Qte, seed, maps=30, size=8, passes=100)
    F = _fratio(Qtr, gtr)
    idx = np.argsort(F)[::-1][:topk]
    return vote_links(Qtr[:, idx], Qte[:, idx], seed, maps=30, size=8, passes=100)

for s in ("autocorr", "tsfresh"):
    a = ml.score(base, sets=(s,), seeds=(1,2,3))
    b = ml.score(sel, sets=(s,), seeds=(1,2,3))
    print(s, "base", {k: round(v,4) for k,v in a.items()}, "sel", {k: round(v,4) for k,v in b.items()})
```

```
script: scripts/step03.py
exit code: None   time: 120.05 s
--- stdout ---
autocorr base {'autocorr': 0.8997, 'mean': 0.8997} sel {'autocorr': 0.8519, 'mean': 0.8519}

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python Check selected-feature version on tsfresh, one seed

```python
import numpy as np, time, math
import movement_lab as ml
from movement_lab import vote_links
exec(open("best.py").read())

def _fratio(Z, g):
    K = g.max() + 1; N, d = Z.shape
    cnt = np.bincount(g, minlength=K).astype(float)
    grand = Z.mean(0)
    ssw = np.zeros(d); ssb = 0.0
    for k in range(K):
        m = g == k
        if cnt[k] == 0: continue
        mk = Z[m]
        ssw += ((mk - mk.mean(0))**2).sum(0)
        ssb += cnt[k] * ((mk.mean(0) - grand)**2)
    with np.errstate(divide='ignore', invalid='ignore'):
        F = ssb / max(K - 1, 1) / (ssw / max(N - K, 1))
    return np.nan_to_num(F, nan=0.0)

def sel(Ztr, Zte, seed, topk=20):
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    gtr, _ = vote_links(Qtr, Qte, seed, maps=30, size=8, passes=100)
    F = _fratio(Qtr, gtr)
    idx = np.argsort(F)[::-1][:topk]
    return vote_links(Qtr[:, idx], Qte[:, idx], seed, maps=30, size=8, passes=100)

t0=time.time()
r = ml.score(sel, sets=("tsfresh",), seeds=(1,))
print("tsfresh sel 1 seed:", round(r["tsfresh"],4), "time", time.time()-t0)
```

```
script: scripts/step04.py
exit code: 0   time: 17.62 s
--- stdout ---
tsfresh sel 1 seed: 0.8681 time 17.529804944992065

```

## run_python Baseline on tsfresh, one seed, for comparison

```python
import numpy as np, time
import movement_lab as ml
exec(open("best.py").read())
t0=time.time()
r = ml.score(cluster, sets=("tsfresh",), seeds=(1,))
print("tsfresh base 1 seed:", round(r["tsfresh"],4), "time", time.time()-t0)
```

```
script: scripts/step05.py
exit code: 0   time: 10.48 s
--- stdout ---
tsfresh base 1 seed: 0.9769 time 10.401863813400269

```

## finish 

```
Done.
```

## Summary

Built: quantile-normalized (clip 2.5) vote_links (30 maps, size 8, passes 100) run once to get training groups, then per-feature F-ratio (between/within group variance over the 7 unsupervised groups), keep top-20 features, retrain the same ensemble on the reduced feature matrix. Result: clearly worse than the baseline on both sets tested — autocorr (3 seeds) 0.852 vs 0.900 baseline, tsfresh (1 seed) 0.868 vs 0.977. Differences are ~10x the seed noise, so the idea was not scored further. Most likely reason (guess, not tested): ranking features by how well they separate the *unsupervised map groups* is self-confirming — it keeps whatever reproduces the first clustering and discards features that carry genuine task signal but are only weakly expressed in that clustering; additionally, dropping 7 of 27 columns changes the distance geometry the robust maps rely on, degrading both passes. Feature selection by unsupervised cluster separation is the wrong criterion here.
