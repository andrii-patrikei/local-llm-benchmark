# Trimmed-mean co-association across ensemble

After building all 30 co-association matrices, for each entry (i,j) sort the 30 values and discard the lowest 5 and the highest 5, then compute the mean of the remaining 20 values. Normalize the resulting C by row sums (degree normalization) and proceed with the standard top_vectors and k-means reading.

Why: The median already failed because it throws away magnitude information. A trimmed mean keeps the bulk of the distribution while removing both extreme low values (maps that happen to separate i,j by chance) and extreme high values (maps where i,j are artificially close), producing a more robust consensus than plain mean or median.

## run_python Read vote_links source

```python
import movement_lab, inspect
src = inspect.getsource(movement_lab.vote_links)
print(src)
```

```
script: scripts/step01.py
exit code: 0   time: 0.07 s
--- stdout ---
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

## run_python List module functions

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

## run_python Check score signature and GROUPS

```python
import movement_lab, inspect
print(inspect.signature(movement_lab.score))
print(movement_lab.GROUPS)
import best, time
print('best exists')
```

```
script: scripts/step03.py
exit code: 0   time: 0.07 s
--- stdout ---
(cluster, sets=('rqa', 'autocorr', 'spectr', 'mix', 'tsfresh'), seeds=range(0, 3), k=9, jobs=None)
7
best exists

```

## run_python Test trimmed-mean vote_links on autocorr seed 1

```python
import numpy as np, time, math
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, score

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

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)
    nW = size * size
    Sstack = np.empty((maps, nW, nW))
    Tstack = np.empty((maps, m, nW))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=nW))
        Sstack[i] = C[np.ix_(a, a)]
        Tstack[i] = C[np.ix_(b, a)]
    Ssort = np.sort(Sstack, axis=0)
    Str = Ssort[5:maps - 5].mean(0)
    Tsort = np.sort(Tstack, axis=0)
    Ttr = Tsort[5:maps - 5].mean(0)
    d = np.sqrt(np.maximum(Str.sum(1), 1e-12))
    S = Str / d[:, None] / d
    w, U, dw = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(Ttr / np.sqrt(np.maximum(Ttr.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
r = score(cluster, sets=("autocorr",), seeds=(1,))
print('trimmed', r, 'time', round(time.time()-t0,1))
import best
t0 = time.time()
r2 = score(best.cluster, sets=("autocorr",), seeds=(1,))
print('best   ', r2, 'time', round(time.time()-t0,1))
```

```
script: scripts/step04.py
exit code: 1   time: 0.43 s
--- stdout ---

--- stderr ---
multiprocessing.pool.RemoteTraceback: 
"""
Traceback (most recent call last):
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 125, in worker
    result = (True, func(*args, **kwds))
                    ~~~~^^^^^^^^^^^^^^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 48, in mapstar
    return list(map(*args))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_653/movement_lab.py", line 326, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_653/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
                 ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_653/scripts/step04.py", line 40, in cluster
    Sstack[i] = C[np.ix_(a, a)]
    ~~~~~~^^^
ValueError: could not broadcast input array from shape (384,384) into shape (64,64)
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_653/scripts/step04.py", line 54, in <module>
    r = score(cluster, sets=("autocorr",), seeds=(1,))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_653/movement_lab.py", line 314, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
ValueError: could not broadcast input array from shape (384,384) into shape (64,64)

```

## run_python Check links and top_vectors shapes

```python
import movement_lab, inspect
print(inspect.getsource(movement_lab.links))
print(inspect.getsource(movement_lab.top_vectors))
```

```
script: scripts/step05.py
exit code: 0   time: 0.07 s
--- stdout ---
def links(Z, W, manhattan=True):
    """How many samples have nodes i and j as their best and second-best node (either order).
    The 'connectivity matrix' of Tasdemir & Merenyi (2009): which nodes belong together
    according to the data, not according to the distance between prototypes."""
    two = np.argsort(dist(Z, W, manhattan), axis=1)[:, :2]
    C = np.zeros((len(W), len(W)))
    np.add.at(C, (two[:, 0], two[:, 1]), 1)
    return C + C.T

def top_vectors(A, k):
    """The k leading eigenvectors of a similarity matrix scaled by its row sums."""
    d = np.sqrt(np.maximum(A.sum(1), 1e-12))
    w, v = np.linalg.eigh(A / d[:, None] / d)
    return w[-k:], v[:, -k:], d


```

## run_python Test trimmed-mean version, fixed shapes

```python
import numpy as np, time, math
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, score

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

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)
    nW = size * size
    Sstack = np.empty((maps, n, n))
    Tstack = np.empty((maps, m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=nW))
        Sstack[i] = C[np.ix_(a, a)]
        Tstack[i] = C[np.ix_(b, a)]
    Ssort = np.sort(Sstack, axis=0)
    Str = Ssort[5:maps - 5].mean(0)
    Tsort = np.sort(Tstack, axis=0)
    Ttr = Tsort[5:maps - 5].mean(0)
    d = np.sqrt(np.maximum(Str.sum(1), 1e-12))
    S = Str / d[:, None] / d
    w, U, dw = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(Ttr / np.sqrt(np.maximum(Ttr.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
r = score(cluster, sets=("autocorr",), seeds=(1,))
print('trimmed', r, 'time', round(time.time()-t0,1))
import best
t0 = time.time()
r2 = score(best.cluster, sets=("autocorr",), seeds=(1,))
print('best   ', r2, 'time', round(time.time()-t0,1))
```

```
script: scripts/step06.py
exit code: 0   time: 19.93 s
--- stdout ---
trimmed {'autocorr': 0.9050925925925926, 'mean': 0.9050925925925926} time 9.8
best    {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629} time 10.0

```

## run_python Compare trimmed vs best on rqa+spectr, seeds 1-2

```python
import numpy as np, time, math
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, score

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

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)
    nW = size * size
    Sstack = np.empty((maps, n, n))
    Tstack = np.empty((maps, m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=nW))
        Sstack[i] = C[np.ix_(a, a)]
        Tstack[i] = C[np.ix_(b, a)]
    Ssort = np.sort(Sstack, axis=0)
    Str = Ssort[5:maps - 5].mean(0)
    Tsort = np.sort(Tstack, axis=0)
    Ttr = Tsort[5:maps - 5].mean(0)
    d = np.sqrt(np.maximum(Str.sum(1), 1e-12))
    S = Str / d[:, None] / d
    w, U, dw = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(Ttr / np.sqrt(np.maximum(Ttr.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

import best
t0 = time.time()
r1 = score(cluster, sets=("rqa", "spectr"), seeds=(1, 2))
print('trimmed', r1, 'time', round(time.time()-t0,1))
t0 = time.time()
r2 = score(best.cluster, sets=("rqa", "spectr"), seeds=(1, 2))
print('best   ', r2, 'time', round(time.time()-t0,1))
```

```
script: scripts/step07.py
exit code: 0   time: 77.49 s
--- stdout ---
trimmed {'rqa': 0.65625, 'spectr': 0.9895833333333334, 'mean': 0.8229166666666667} time 38.3
best    {'rqa': 0.6504629629629629, 'spectr': 0.9895833333333334, 'mean': 0.8200231481481481} time 39.1

```

## score Trimmed-mean (drop 5 low, 5 high of 30) co-association across 30 maps, then degree-normalize, spectral read

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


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
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)
    nW = size * size
    Sstack = np.empty((maps, n, n))
    Tstack = np.empty((maps, m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=nW))
        Sstack[i] = C[np.ix_(a, a)]
        Tstack[i] = C[np.ix_(b, a)]
    Ssort = np.sort(Sstack, axis=0)
    Str = Ssort[5:maps - 5].mean(0)
    Tsort = np.sort(Tstack, axis=0)
    Ttr = Tsort[5:maps - 5].mean(0)
    d = np.sqrt(np.maximum(Str.sum(1), 1e-12))
    S = Str / d[:, None] / d
    w, U, dw = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(Ttr / np.sqrt(np.maximum(Ttr.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9021, best so far 0.9009 on the same seeds: +0.0012 (standard error 0.0015; children better / worse: 9 / 7)
  rqa       0.6597  (+0.0058)
  autocorr  0.8993  (+0.0000)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 28.2 s. Score calls left: 2.
```

## run_python Compare trim levels on rqa, seeds 1-3

```python
import numpy as np, time, math
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, score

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

def make(trim, norm_first=False):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
        maps, size, passes = 30, 8, 100
        n, m = len(Ztr), len(Zte)
        nW = size * size
        Sstack = np.empty((maps, n, n)); Tstack = np.empty((maps, m, n))
        for i in range(maps):
            W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=nW))
            if norm_first:
                dd = np.sqrt(np.maximum(C.sum(1), 1e-12))
                C = C / dd[:, None] / dd
            Sstack[i] = C[np.ix_(a, a)]
            Tstack[i] = C[np.ix_(b, a)]
        Ssort = np.sort(Sstack, axis=0)
        Str = Ssort[trim:maps - trim].mean(0)
        Tsort = np.sort(Tstack, axis=0)
        Ttr = Tsort[trim:maps - trim].mean(0)
        d = np.sqrt(np.maximum(Str.sum(1), 1e-12))
        S = Str / d[:, None] / d
        w, U, dw = top_vectors(S, GROUPS)
        lab, centres = kmeans(unit_rows(U), GROUPS, seed)
        V = unit_rows(Ttr / np.sqrt(np.maximum(Ttr.sum(1), 1e-12))[:, None] / d @ U / w)
        return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return cluster

t0 = time.time()
print('trim5 ', score(make(5), sets=("rqa",), seeds=(1,2,3)))
print('trim10', score(make(10), sets=("rqa",), seeds=(1,2,3)))
print('trim0 ', score(make(0), sets=("rqa",), seeds=(1,2,3)))
print('time', round(time.time()-t0,1))
```

```
script: scripts/step08.py
exit code: 0   time: 84.16 s
--- stdout ---
trim5  {'rqa': 0.6612654320987654, 'mean': 0.6612654320987654}
trim10 {'rqa': 0.6589506172839507, 'mean': 0.6589506172839507}
trim0  {'rqa': 0.6520061728395061, 'mean': 0.6520061728395061}
time 84.1

```

## finish 

```
Done.
```

## Summary

Built the trimmed-mean co-association ensemble: 30 robust maps (size 8, 100 passes) on qnorm-clipped features, each map's row-row co-association C (links + 2x node-count diagonal boost, restricted to occupied-node rows) stacked into a 30-matrix array; for every entry the 30 values are sorted, the lowest 5 and highest 5 discarded, and the mean of the remaining 20 taken (same trimming applied to the test-row blocks). The trimmed S is degree-normalized, read with top_vectors + k-means, and test rows mapped through the trimmed T block.

Scores (fixed scorer, all five sets): mean 0.9021 vs best 0.9009, i.e. +0.0012 — below the 0.005 noise threshold, so not significant. Only rqa changed (+0.0058, 0.6597); autocorr/spectr/mix/tsfresh identical to before. Local check on rqa (seeds 1-3) confirms the direction is consistent: trim5 0.6613 > trim10 0.6590 > plain mean 0.6520.

Verdict: the idea works as specified but the effect is small. Likely reason: the plain mean over 30 maps is already an average, and the co-association entries are counts (not heavy-tailed per-entry), so trimming the extremes removes only a few chance links; the consensus was already robust enough that only the weak rqa set, where individual maps disagree most, benefits. The gain is real in direction on rqa but too small to move the five-set mean beyond seed noise.
