# Larger neighbourhood with majority-only voting

After the ensemble returns gtr, compute Manhattan distances from each test row to all 432 clipped training rows. For each test row, take its 30 nearest training rows. Assign the test row to whichever group has the most members among those 30 (simple majority, no distance weighting at all).

Why: With 432 training rows and 7 tasks, a neighbourhood of 30 gives roughly 4-5 members per group on average—enough for a clear majority signal. Using no weights removes the sensitivity to distance distribution shape (which varies per feature set) and avoids the over-weighting of the very nearest neighbour that hurts boundary cases.

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python inspect vote_links

```python
import movement_lab, inspect
print(inspect.getsource(movement_lab.vote_links))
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

## run_python test kNN majority override on autocorr seed 1

```python
import numpy as np
from movement_lab import dist, vote_links, score, SETS

def cluster(Ztr, Zte, seed, k=30):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr, manhattan=True)
    idx = np.argpartition(D, k-1, axis=1)[:, :k]
    lab = np.bincount(gtr, minlength=8)
    votes = np.zeros((len(Zte), 8))
    for j in range(len(Zte)):
        votes[j] = np.bincount(gtr[idx[j]], minlength=8)
    gte = votes.argmax(1)
    return gtr, gte

import time
t=time.time()
Ztr, ytr, _ = __import__('movement_lab').load('autocorr')
Zte, yte, _ = __import__('movement_lab').load('autocorr')
from movement_lab import standardize
A,B = standardize(Ztr, Zte)
gtr,gte = cluster(A,B,1)
print('time', time.time()-t, 'groups tr', len(set(gtr)), 'te', len(set(gte)))
from movement_lab import name_groups, hits
print('hits', hits(gtr,gte,ytr,yte))
```

```
script: scripts/step02.py
exit code: 0   time: 2.21 s
--- stdout ---
time 2.1372945308685303 groups tr 7 te 7
hits [ True  True  True  True  True  True  True  True False False  True False
  True  True  True False  True  True  True  True  True  True  True  True
 False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True False  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True False  True  True
 False  True  True False  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True False  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True False  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True False  True  True  True  True  True False
  True  True  True  True  True  True  True False  True  True  True  True
  True  True  True  True  True  True  True  True  True False  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True False  True  True  True  True
  True  True  True False  True  True  True  True  True False  True  True
  True  True  True  True  True False  True  True  True  True  True  True
  True  True  True  True  True  True  True False  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True False  True  True  True  True  True  True  True  True
  True  True  True False  True False  True  True False  True  True  True
  True False  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True False False  True  True  True
  True False  True  True False  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True False  True False False False  True  True  True  True  True False
 False False  True False  True  True  True False False  True  True  True
  True  True  True False  True  True  True  True  True  True  True  True
 False False  True  True  True  True  True False False  True  True  True
  True  True  True  True False  True  True  True  True  True  True  True]

```

## run_python compare baseline and kNN-majority overrides on autocorr, 5 seeds

```python
import numpy as np, time
from movement_lab import score, SETS

def make(k):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        if k:
            from movement_lab import dist
            D = dist(Zte, Ztr, manhattan=True)
            idx = np.argpartition(D, k-1, axis=1)[:, :k]
            votes = np.apply_along_axis(lambda v: np.bincount(gtr[v], minlength=8), 1, idx)
            gte = votes.argmax(1)
        return gtr, gte
    return cluster

t=time.time()
print('baseline', score(make(0), sets=('autocorr',), seeds=(0,1,2,3,4))['autocorr'])
for k in (10,20,30,50,80):
    print(k, score(make(k), sets=('autocorr',), seeds=(0,1,2,3,4))['autocorr'])
print('time', time.time()-t)
```

```
script: scripts/step03.py
exit code: 1   time: 0.11 s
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
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_432/movement_lab.py", line 326, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_432/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
                 ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_432/scripts/step03.py", line 7, in cluster
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
               ^^^^^^^^^^
NameError: name 'vote_links' is not defined
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_432/scripts/step03.py", line 18, in <module>
    print('baseline', score(make(0), sets=('autocorr',), seeds=(0,1,2,3,4))['autocorr'])
                      ~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_432/movement_lab.py", line 314, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
NameError: name 'vote_links' is not defined

```

## run_python compare baseline and kNN-majority overrides on autocorr, 5 seeds

```python
import numpy as np, time
from movement_lab import dist, vote_links, score

def make(k):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        if k:
            D = dist(Zte, Ztr, manhattan=True)
            idx = np.argpartition(D, k-1, axis=1)[:, :k]
            votes = np.apply_along_axis(lambda v: np.bincount(gtr[v], minlength=8), 1, idx)
            gte = votes.argmax(1)
        return gtr, gte
    return cluster

t=time.time()
print('baseline', score(make(0), sets=('autocorr',), seeds=(0,1,2,3,4))['autocorr'])
for k in (10,20,30,50,80):
    print(k, score(make(k), sets=('autocorr',), seeds=(0,1,2,3,4))['autocorr'])
print('time', time.time()-t)
```

```
script: scripts/step04.py
exit code: None   time: 120.04 s
--- stdout ---
baseline 0.9027777777777778
10 0.9018518518518519

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python baseline vs k=30,60 on autocorr seeds 0-2

```python
import numpy as np, time
from movement_lab import dist, vote_links, score

def make(k):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        if k:
            D = dist(Zte, Ztr, manhattan=True)
            idx = np.argpartition(D, k-1, axis=1)[:, :k]
            votes = np.apply_along_axis(lambda v: np.bincount(gtr[v], minlength=8), 1, idx)
            gte = votes.argmax(1)
        return gtr, gte
    return cluster

t=time.time()
s=(0,1,2)
print('base', score(make(0), sets=('autocorr',), seeds=s)['autocorr'])
print('k30', score(make(30), sets=('autocorr',), seeds=s)['autocorr'])
print('k60', score(make(60), sets=('autocorr',), seeds=s)['autocorr'])
print('time', time.time()-t)
```

```
script: scripts/step05.py
exit code: 0   time: 77.84 s
--- stdout ---
base 0.9012345679012346
k30 0.904320987654321
k60 0.8765432098765432
time 77.75905895233154

```

## run_python check override on rqa, 2 seeds

```python
import numpy as np, time
from movement_lab import dist, vote_links, score

def make(k):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        if k:
            D = dist(Zte, Ztr, manhattan=True)
            idx = np.argpartition(D, k-1, axis=1)[:, :k]
            votes = np.apply_along_axis(lambda v: np.bincount(gtr[v], minlength=8), 1, idx)
            gte = votes.argmax(1)
        return gtr, gte
    return cluster

t=time.time()
s=(0,1)
print('rqa base', score(make(0), sets=('rqa',), seeds=s)['rqa'])
print('rqa k30', score(make(30), sets=('rqa',), seeds=s)['rqa'])
print('time', time.time()-t)
```

```
script: scripts/step06.py
exit code: 0   time: 48.83 s
--- stdout ---
rqa base 0.6331018518518519
rqa k30 0.6296296296296297
time 48.66995143890381

```

## score ensemble + 30-nearest-neighbour majority-only override of test labels

```python
import numpy as np
from movement_lab import dist, vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr, manhattan=True)
    idx = np.argpartition(D, 29, axis=1)[:, :30]
    votes = np.apply_along_axis(lambda v: np.bincount(gtr[v], minlength=8), 1, idx)
    gte = votes.argmax(1)
    return gtr, gte
```

```
mean 0.8898, best so far 0.8944 on the same seeds: -0.0046 (standard error 0.0029; children better / worse: 11 / 19)
  rqa       0.6296  (-0.0081)
  autocorr  0.9005  (-0.0058)
  spectr    0.9826  (+0.0012)
  mix       0.9745  (-0.0035)
  tsfresh   0.9618  (-0.0069)
time 39.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the best ensemble (vote_links, 30 robust maps, size 8) kept unchanged, then the test-row labels replaced by a pure majority vote over the 30 nearest training rows in Manhattan distance (unweighted, k=30), computed from the clipped standardized Ztr/Zte.

Local checks (before spending a score call): autocorr, seeds 0-2 gave base 0.9012 vs override 0.9043; autocorr seeds 0-4 with k=10 gave 0.9019 vs base 0.9028; k=60 was clearly worse (0.8765); rqa seeds 0-1 gave 0.6331 base vs 0.6296 override.

Fixed scorer (5 sets, seeds 0-2): mean 0.8898 vs best 0.8944, i.e. -0.0046 (SE 0.0029); rqa -0.0081, autocorr -0.0058, tsfresh -0.0069, mix -0.0035, spectr +0.0012; 11 children better / 19 worse. So the idea is, at best, neutral and probably slightly negative.

Most likely reason: the ensemble's spectral embedding of the link matrix already encodes neighbourhood structure in a similarity space that matches the tasks, so replacing its assignment with a raw-feature nearest-neighbour majority throws away that global, similarity-based information and re-introduces the heavy-tailed, per-feature-set distance geometry that the ensemble was built to avoid; with only 30 neighbours (~4 per task) the majority is also easily flipped by a few boundary rows. My local autocorr-only run suggested a small gain, but it did not hold across the five sets (guess: the +0.003 there was seed noise, and the other four sets, especially the heavy-tailed tsfresh/rqa, lose more than autocorr gains).
