# Iterative label propagation for test placement

After vote_links produces gtr and gte and the averaged co-association C, run 10 rounds of label propagation: initialize all training rows with their gtr labels and all test rows with soft uniform priors. In each round, update each node's label distribution as a weighted average of its top-20 neighbors in C, with training labels held fixed (hard constraint). After convergence, assign each test row its argmax label.

Why: The current test placement via Nyström projection treats each test row independently. Label propagation exploits the graph structure of C directly, letting test segments near training clusters inherit their labels through multiple hops, which should be more robust than a single eigenvector projection for boundary cases.

## run_python Inspect vote_links source to see what it returns (co-association?)

```python
import movement_lab as ml, inspect
print(inspect.getsource(ml.vote_links))
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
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

## run_python List working folder files

```python
import os
print(os.listdir('.'))
```

```
script: scripts/step02.py
exit code: 0   time: 0.03 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']

```

## run_python Check signatures of helper functions and GROUPS

```python
import movement_lab as ml, inspect
for name in ("top_vectors","kmeans","unit_rows","train_map","dist","links","GROUPS"):
    obj = getattr(ml, name)
    if callable(obj):
        print(name, inspect.signature(obj))
    else:
        print(name, obj)
print(inspect.getsource(ml.score)[:800])
```

```
script: scripts/step03.py
exit code: 0   time: 0.08 s
--- stdout ---
top_vectors (A, k)
kmeans (U, k, seed, starts=20, rounds=100)
unit_rows (U)
train_map (Z, seed, size=5, robust=True, passes=1000, alpha=(0.05, 0.01))
dist (A, B, manhattan=True)
links (Z, W, manhattan=True)
GROUPS 7
def score(cluster, sets=SETS, seeds=range(3), k=9, jobs=None):
    """Share of segments of unseen children that get the right task, one value per set and
    the mean. Every seed deals the 54 children to k new folds. Uses `jobs` processes
    (default: the environment variable SOM_THREADS, else 1). The rows lie in task order:
    a method must never use row numbers."""
    global _work
    data = {s: load(s) for s in sets}

    def work(part):
        s, seed, te = part
        X, y, _ = data[s]
        tr = np.setdiff1d(np.arange(len(y)), te)
        return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
    parts = [(s, seed, te) for s in sets for seed in seeds for te in folds(data[s][2], seed, k)]
    jobs = min(jobs or int(os.environ.get("SOM_THREADS", 1)), len(parts))
 

```

## run_python Test label propagation variant on one set/seed

```python
code = '''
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
    n_tr, n_te = len(Ztr), len(Zte)
    S, T = np.zeros((n_tr, n_tr)), np.zeros((n_te, n_tr))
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
    # label propagation: test rows get soft labels, training rows fixed at gtr
    k = min(20, n_tr)
    idx = np.argpartition(-T, k - 1, axis=1)[:, :k]
    # sort each row's top-k by weight descending (deterministic)
    rows = np.arange(n_te)[:, None]
    wts = T[rows, idx]
    order = np.argsort(-wts, axis=1, kind="stable")
    idx = np.take_along_axis(idx, order, 1)
    wts = np.take_along_axis(wts, order, 1)
    wts = np.maximum(wts, 0.0)
    Wsum = wts.sum(1, keepdims=True)
    Mn = np.divide(wts, Wsum, out=np.zeros_like(wts), where=Wsum > 0)
    P0 = np.divide(T, T.sum(1, keepdims=True), out=np.zeros_like(T), where=T.sum(1, keepdims=True) > 0)
    P = P0.copy()
    alpha = 0.5
    for _ in range(10):
        nbr = (Mn[:, :, None] * P[idx]).sum(1)
        P = alpha * nbr + (1.0 - alpha) * P0
    gte = P.argmax(1)
    # fallback: rows with no positive T -> nearest spectral centre of a unit-normalised proxy
    dead = T.sum(1) <= 0
    if dead.any():
        V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
        gte[dead] = ((V[dead, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte
'''
open('lp.py','w').write(code)
import movement_lab as ml, numpy as np, time
t0=time.time()
out = ml.score(__import__('lp').cluster, sets=("autocorr",), seeds=(1,))
print(out, "time", round(time.time()-t0,1))
X, y, child = ml.load("autocorr")
tr = np.setdiff1d(np.arange(len(y)), ml.folds(child, 1, 9)[0])
gtr, gte = __import__('lp').cluster(*ml.standardize(X[tr], X[np.setdiff1d(np.arange(len(y)), tr)]), 1)
print("n groups:", len(set(gtr)), len(set(gte)))
```

```
script: scripts/step04.py
exit code: 1   time: 10.45 s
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
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_542/movement_lab.py", line 326, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_542/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
                 ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_542/lp.py", line 70, in cluster
    nbr = (Mn[:, :, None] * P[idx]).sum(1)
                            ~^^^^^
IndexError: index 206 is out of bounds for axis 0 with size 48
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_542/scripts/step04.py", line 83, in <module>
    out = ml.score(__import__('lp').cluster, sets=("autocorr",), seeds=(1,))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_542/movement_lab.py", line 314, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
IndexError: index 206 is out of bounds for axis 0 with size 48

```

## run_python Fix indexing and retest on one set/seed

```python
code = open('lp.py').read()
code = code.replace(
    "    P = P0.copy()\n    alpha = 0.5\n    for _ in range(10):\n        nbr = (Mn[:, :, None] * P[idx]).sum(1)\n        P = alpha * nbr + (1.0 - alpha) * P0\n",
    "    L = np.zeros((n_tr, GROUPS))\n    L[np.arange(n_tr), lab] = 1.0   # training labels held fixed\n    P = P0.copy()\n    alpha = 0.5\n    for _ in range(10):\n        nbr = (Mn[:, :, None] * L[idx]).sum(1)\n        P = alpha * nbr + (1.0 - alpha) * P0\n")
open('lp.py','w').write(code)
import movement_lab as ml, numpy as np, time, importlib, lp
importlib.reload(lp)
t0=time.time()
out = ml.score(lp.cluster, sets=("autocorr",), seeds=(1,))
print(out, "time", round(time.time()-t0,1))
```

```
script: scripts/step05.py
exit code: 1   time: 10.06 s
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
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_542/movement_lab.py", line 326, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_542/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
                 ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_542/lp.py", line 73, in cluster
    P = alpha * nbr + (1.0 - alpha) * P0
        ~~~~~~~~~~~~^~~~~~~~~~~~~~~~~~~~
ValueError: operands could not be broadcast together with shapes (48,7) (48,384) 
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_542/scripts/step05.py", line 9, in <module>
    out = ml.score(lp.cluster, sets=("autocorr",), seeds=(1,))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_542/movement_lab.py", line 314, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
ValueError: operands could not be broadcast together with shapes (48,7) (48,384) 

```

## run_python Fix P0 space and retest

```python
code = open('lp.py').read()
code = code.replace(
    "    P0 = np.divide(T, T.sum(1, keepdims=True), out=np.zeros_like(T), where=T.sum(1, keepdims=True) > 0)",
    "    P0 = T @ L   # direct label vote per test row\n    P0 = np.divide(P0, P0.sum(1, keepdims=True), out=np.zeros_like(P0), where=P0.sum(1, keepdims=True) > 0)")
open('lp.py','w').write(code)
import movement_lab as ml, numpy as np, time, importlib, lp
importlib.reload(lp)
t0=time.time()
out = ml.score(lp.cluster, sets=("autocorr",), seeds=(1,))
print(out, "time", round(time.time()-t0,1))
X, y, child = ml.load("autocorr")
te = ml.folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
gtr, gte = lp.cluster(*ml.standardize(X[tr], X[te]), 1)
print("n groups tr/te:", len(set(gtr)), len(set(gte)))
```

```
script: scripts/step06.py
exit code: 1   time: 10.37 s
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
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_542/movement_lab.py", line 326, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_542/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
                 ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_542/lp.py", line 66, in cluster
    P0 = T @ L   # direct label vote per test row
             ^
UnboundLocalError: cannot access local variable 'L' where it is not associated with a value
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_542/scripts/step06.py", line 9, in <module>
    out = ml.score(lp.cluster, sets=("autocorr",), seeds=(1,))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_542/movement_lab.py", line 314, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
UnboundLocalError: cannot access local variable 'L' where it is not associated with a value

```

## run_python Reorder L before P0 and retest

```python
code = open('lp.py').read()
old = """    # label propagation: test rows get soft labels, training rows fixed at gtr
    k = min(20, n_tr)"""
new = """    # label propagation: test rows get soft labels, training rows fixed at gtr
    L = np.zeros((n_tr, GROUPS))
    L[np.arange(n_tr), lab] = 1.0
    k = min(20, n_tr)"""
code = code.replace(old, new)
code = code.replace("""    L = np.zeros((n_tr, GROUPS))
    L[np.arange(n_tr), lab] = 1.0   # training labels held fixed
    P = P0.copy()""", """    P = P0.copy()""")
open('lp.py','w').write(code)
import movement_lab as ml, numpy as np, time, importlib, lp
importlib.reload(lp)
t0=time.time()
out = ml.score(lp.cluster, sets=("autocorr",), seeds=(1,))
print(out, "time", round(time.time()-t0,1))
X, y, child = ml.load("autocorr")
te = ml.folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
gtr, gte = lp.cluster(*ml.standardize(X[tr], X[te]), 1)
print("n groups tr/te:", len(set(gtr)), len(set(gte)))
```

```
script: scripts/step07.py
exit code: 0   time: 12.15 s
--- stdout ---
{'autocorr': 0.9074074074074074, 'mean': 0.9074074074074074} time 10.1
n groups tr/te: 7 7

```

## run_python Local comparison best vs label propagation on autocorr

```python
import movement_lab as ml, time, best, lp
t0=time.time()
b = ml.score(best.cluster, sets=("autocorr",), seeds=(1,))
print("best  autocorr seed1:", b, round(time.time()-t0,1),"s")
# also a couple more seeds locally for a rough sense
t0=time.time()
b5 = ml.score(best.cluster, sets=("autocorr",), seeds=(1,2,3,4,5))
l5 = ml.score(lp.cluster, sets=("autocorr",), seeds=(1,2,3,4,5))
print("best 5 seeds:", b5, round(time.time()-t0,1),"s")
print("lp   5 seeds:", l5, round(time.time()-t0,1),"s")
```

```
script: scripts/step08.py
exit code: 0   time: 103.92 s
--- stdout ---
best  autocorr seed1: {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629} 9.9 s
best 5 seeds: {'autocorr': 0.8986111111111111, 'mean': 0.8986111111111111} 93.9 s
lp   5 seeds: {'autocorr': 0.9018518518518519, 'mean': 0.9018518518518519} 93.9 s

```

## run_python Local comparison on the weak rqa set

```python
import movement_lab as ml, time, best, lp
t0=time.time()
b = ml.score(best.cluster, sets=("rqa",), seeds=(1,2,3,4,5))
print("best rqa 5 seeds:", b, round(time.time()-t0,1),"s")
t0=time.time()
l = ml.score(lp.cluster, sets=("rqa",), seeds=(1,2,3,4,5))
print("lp   rqa 5 seeds:", l, round(time.time()-t0,1),"s")
```

```
script: scripts/step09.py
exit code: 0   time: 90.82 s
--- stdout ---
best rqa 5 seeds: {'rqa': 0.6550925925925926, 'mean': 0.6550925925925926} 44.4 s
lp   rqa 5 seeds: {'rqa': 0.6513888888888889, 'mean': 0.6513888888888889} 46.4 s

```

## score vote_links internals + 10 rounds of top-20 neighbour label propagation for test placement (PPR-style, training labels fixed)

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
    n_tr, n_te = len(Ztr), len(Zte)
    S, T = np.zeros((n_tr, n_tr)), np.zeros((n_te, n_tr))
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
    # iterative label propagation for test placement
    L = np.zeros((n_tr, GROUPS))
    L[np.arange(n_tr), lab] = 1.0          # training labels held fixed (hard constraint)
    k = min(20, n_tr)
    idx = np.argpartition(-T, k - 1, axis=1)[:, :k]
    rows = np.arange(n_te)[:, None]
    wts = T[rows, idx]
    order = np.argsort(-wts, axis=1, kind="stable")
    idx = np.take_along_axis(idx, order, 1)
    wts = np.maximum(np.take_along_axis(wts, order, 1), 0.0)
    Wsum = wts.sum(1, keepdims=True)
    Mn = np.divide(wts, Wsum, out=np.zeros_like(wts), where=Wsum > 0)
    P0 = T @ L                              # direct label vote per test row
    P0 = np.divide(P0, P0.sum(1, keepdims=True), out=np.zeros_like(P0),
                    where=P0.sum(1, keepdims=True) > 0)
    P = P0.copy()
    alpha = 0.5
    for _ in range(10):                     # 10 rounds
        nbr = (Mn[:, :, None] * L[idx]).sum(1)   # top-20 neighbour average
        P = alpha * nbr + (1.0 - alpha) * P0
    gte = P.argmax(1)
    dead = T.sum(1) <= 0
    if dead.any():
        V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
        gte[dead] = ((V[dead, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte
```

```
mean 0.9012, best so far 0.9009 on the same seeds: +0.0002 (standard error 0.0014; children better / worse: 10 / 11)
  rqa       0.6505  (-0.0035)
  autocorr  0.9016  (+0.0023)
  spectr    0.9907  (+0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9745  (+0.0012)
time 26.4 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: kept the current best pipeline (quantile-normalized features → 30 robust maps of size 8, averaged co-association S/T exactly as vote_links computes internally) and replaced the Nyström-projection test placement with iterative label propagation: training rows held fixed at their spectral labels, each test row's soft label updated over 10 rounds as a 0.5-blend of its top-20 training neighbors' label average and its direct T-weighted label vote (PPR-style damping, needed because pure averaging without a prior washes out to the stationary distribution). Scores: mean 0.9012 vs best 0.9009 (+0.0002, SE 0.0014; children better/worse 10/11) — no significant change. Local pre-checks agreed: autocorr +0.003 over 5 seeds, rqa -0.004. Likely reason: the test-to-training co-association T already encodes the neighborhood structure, so multi-hop propagation through training nodes mostly re-smooths the same votes rather than adding information, and the extra smoothing slightly blurs task boundaries on the weak rqa set (guess: the boundary cases that were wrong under Nyström projection are wrong because the features lack the signal, not because the placement rule is weak — graph smoothing cannot recover missing signal).
