# Larger map grid with fewer maps

Change from 30 maps of size 8×8 (64 nodes) to 15 maps of size 10×10 (100 nodes) with passes=150. Keep quantile normalization and clip=2.5. Total training work: 15×150=2250 passes (25% less than current). The larger grid allows finer feature resolution per map, compensating for fewer ensemble members.

Why: The 8×8 grid with 432 segments gives ~6.75 segments per node; a 10×10 grid gives ~4.3, but with only 15 maps the consensus averaging still has enough diversity. Finer spatial resolution lets each map discriminate more task boundaries, potentially yielding cleaner co-association links.

## run_python look at vote_links signature/source

```python
import inspect, movement_lab
print(inspect.signature(movement_lab.vote_links))
print(inspect.getsource(movement_lab.vote_links))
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

## run_python list module names

```python
import movement_lab, inspect
print([n for n in dir(movement_lab) if not n.startswith('_')])
```

```
script: scripts/step02.py
exit code: 0   time: 0.07 s
--- stdout ---
['GROUPS', 'HERE', 'METHODS', 'RRandom', 'SETS', 'TASKS', 'classical_map', 'dist', 'folds', 'hits', 'kmeans', 'kmeans_7', 'lattice', 'links', 'load', 'multiprocessing', 'name_groups', 'np', 'os', 'pam', 'read_links', 'read_prototypes', 'robust_links', 'robust_map', 'score', 'som_core', 'spectral_7', 'standardize', 'top_vectors', 'train_map', 'unit_rows', 'vote_links']

```

## run_python test 15 maps of 10x10, passes=150 timing and one-fold accuracy

```python
import time, math, numpy as np, movement_lab

# quantile normalization (same as best.py)
def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr); Qte = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:,j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:,j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:,j]), 0, N-1)
        Qte[:,j] = tab[pos]
    return np.clip(Qtr,-clip,clip), np.clip(Qte,-clip,clip)

X, y, child = movement_lab.load("autocorr")
folds = movement_lab.folds(child, 1, k=9)
tr, te = folds[0], folds[1]
Ztr = X[tr]; Zte = X[te]
Ztr, Zte = movement_lab.standardize(Ztr, Zte)
Ztr, Zte = _qnorm(Ztr, Zte, 2.5)

t0 = time.time()
gtr, gte = movement_lab.vote_links(Ztr, Zte, 1, maps=15, size=10, passes=150)
t1 = time.time()
print("new variant time %.1fs" % (t1-t0), "groups:", len(np.unique(gtr)), len(np.unique(gte)))
acc = movement_lab.hits(gtr, gte, y[tr], y[te])
print("acc on fold:", acc, "n test:", len(te))
```

```
script: scripts/step03.py
exit code: 0   time: 0.39 s
--- stdout ---
new variant time 0.3s groups: 7 7
acc on fold: [ True  True  True False  True False  True  True  True  True  True False
  True False  True False  True  True  True False False  True  True  True
 False  True  True False  True False  True  True False  True  True False
 False False  True  True  True  True  True False  True False  True  True] n test: 48

```

## run_python head-to-head on one fold: current best vs new variant

```python
import time, math, numpy as np, movement_lab

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r+0.5)/N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr); Qte = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:,j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:,j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:,j]), 0, N-1)
        Qte[:,j] = tab[pos]
    return np.clip(Qtr,-clip,clip), np.clip(Qte,-clip,clip)

X, y, child = movement_lab.load("autocorr")
folds = movement_lab.folds(child, 1, k=9)
tr, te = folds[0], folds[1]
Z0 = X[tr]; Z1 = X[te]
Z0, Z1 = movement_lab.standardize(Z0, Z1)
Ztr, Zte = _qnorm(Z0, Z1, 2.5)

for maps, size, passes in [(30, 8, 100), (15, 10, 150)]:
    t0 = time.time()
    gtr, gte = movement_lab.vote_links(Ztr, Zte, 1, maps=maps, size=size, passes=passes)
    print(maps, size, passes, "%.1fs" % (time.time()-t0),
          "acc", movement_lab.hits(gtr, gte, y[tr], y[te]))
```

```
script: scripts/step04.py
exit code: 0   time: 0.64 s
--- stdout ---
30 8 100 0.3s acc [ True  True  True False  True  True  True  True  True  True False False
  True  True  True False  True  True  True False False  True  True  True
  True  True  True False  True False  True  True  True  True  True False
 False  True  True  True  True  True  True False  True  True  True  True]
15 10 150 0.3s acc [ True  True  True False  True False  True  True  True  True  True False
  True False  True False  True  True  True False False  True  True  True
 False  True  True False  True False  True  True False  True  True False
 False False  True  True  True  True  True False  True False  True  True]

```

## score 15 maps of 10x10 grid, passes=150 (vs 30 maps of 8x8, passes=100)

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
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=15, size=10, passes=150)
```

```
mean 0.8993, best so far 0.9009 on the same seeds: -0.0016 (standard error 0.0019; children better / worse: 13 / 19)
  rqa       0.6481  (-0.0058)
  autocorr  0.8935  (-0.0058)
  spectr    0.9884  (-0.0012)
  mix       0.9919  (+0.0035)
  tsfresh   0.9745  (+0.0012)
time 28.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: quantile-normalized (clip 2.5) vote_links ensemble changed from 30 maps of 8×8 (64 nodes, 100 passes) to 15 maps of 10×10 (100 nodes, 150 passes), same quantile normalization and everything else untouched. Ran fine (~0.3 s per call locally, 28.8 s for full scoring, 7 groups).

Score: mean 0.8993 vs current best 0.9009 on the same seeds, difference -0.0016 (SE 0.0019) — no significant change, slightly negative; better on 13 children, worse on 19. Per-set deltas are mixed (mix +0.0035, tsfresh +0.0012, spectr -0.0012, rqa -0.0058, autocorr -0.0058).

Conclusion: the idea does not improve the method. Most likely reason: halving the number of maps (30→15) reduces the diversity/averaging of the co-association voting, and the 10×10 grid (100 nodes over 432 segments, ~4.3 rows per node) makes the per-map link matrices noisier; the finer spatial resolution does not compensate. The gain from denser maps is offset by weaker ensemble consensus. I did not test whether an intermediate setting (e.g. 20 maps of 10×10) would be neutral, and no rescue tuning was done, as the change stayed inside noise rather than clearly better.
