# Rank-based distance for map training

Replace the raw Manhattan distance in each map's winner computation with rank-transformed features: for each of the 27 columns, replace every value by its rank among all 432+test rows (0 to 1, or integer rank). Then compute Manhattan distance on these ranks. This makes the map topology fully invariant to feature marginal distributions while preserving relative ordering. Keep everything else (size=8, 30 maps, passes=100, clipped pull) unchanged.

Why: The features are heavy-tailed with values up to 16 sd; even after ±3 clipping, the rank transformation removes all distributional shape effects, letting the map focus purely on ordinal relationships between samples, which are more stable across feature sets.

## read_file movement_lab.py

```
"""movement_lab: the real problem behind this project, small enough for agents.

81 children did 7 movement tasks with a motion sensor on the back (crawling twice): 648
segments. Patrikei et al. (2026), Acta Gymnica 56, e2026.004, described every segment by
27 features, in five versions (feature sets), trained a 5x5 self-organizing map on them
WITHOUT the task labels and cut the map into 7 groups. The better the groups match the
tasks for children the map has never seen, the better the method.

A method is a function that never sees a label:

    cluster(Ztr, Zte, seed) -> (group of each training row, group of each test row)

with at most 7 different groups (whole numbers from 0). score() names each group after its
most frequent task among the TRAINING children and counts the hits on the test children.

Only 54 children are in data/movement_dev.npz. The other 27 are kept apart for a final
test. train_map() draws its random numbers like R, so a seed gives the same map as the R
code of github.com/andrii-patrikei/movement_classification_v2026.

    from movement_lab import score, robust_map
    print(score(robust_map, seeds=range(3)))
"""
import multiprocessing
import os

import numpy as np

import som_core

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = ("rqa", "autocorr", "spectr", "mix", "tsfresh")
TASKS = {1: "shuttle run", 2: "crawling", 3: "cone shuffle run", 4: "ring collection run",
         5: "position change drill", 6: "hoops passing", 7: "bench jumping"}
GROUPS = 7


# data ---------------------------------------------------------------------------------

... [9929 characters cut] ...
e).argmin(1)]


METHODS = {f.__name__: f for f in (classical_map, robust_map, robust_links, vote_links, kmeans_7, spectral_7)}


# scoring ------------------------------------------------------------------------------
def name_groups(groups, y):
    """The most frequent task of every group (ties: the lower number)."""
    T = np.zeros((int(max(groups)) + 1, 8), int)
    np.add.at(T, (groups, y), 1)
    return T[:, 1:].argmax(1) + 1


def hits(gtr, gte, ytr, yte):
    """True for every test row whose group carries its task's name."""
    gtr, gte = np.asarray(gtr).astype(int), np.asarray(gte).astype(int)
    if len(gtr) != len(ytr) or len(gte) != len(yte):
        raise ValueError("cluster() must return one group for every row")
    if len(set(gtr) | set(gte)) > GROUPS or min(gtr.min(), gte.min()) < 0:
        raise ValueError(f"at most {GROUPS} groups, numbered from 0")
    name = np.append(name_groups(gtr, ytr), np.zeros(GROUPS, int))     # a group without training rows is wrong
    return name[np.minimum(gte, len(name) - 1)] == yte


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
    if jobs > 1 and hasattr(os, "fork"):
        _work = work                                 # a forked process finds it without pickling
        with multiprocessing.get_context("fork").Pool(jobs) as pool:
            ok = pool.map(_run_part, parts, chunksize=1)
    else:
        ok = [work(p) for p in parts]
    out = {s: float(np.concatenate([h for h, p in zip(ok, parts) if p[0] == s]).mean()) for s in sets}
    out["mean"] = float(np.mean([out[s] for s in sets]))
    return out


_work = None


def _run_part(part):
    return _work(part)

```

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python Check rank-transformed vote_links runs, timing, group count, and one fold's accuracy

```python
import time, numpy as np
import movement_lab as ml

def rank_features(Ztr, Zte):
    n, p = Ztr.shape
    A = np.empty_like(Ztr, dtype=float); B = np.empty_like(Zte, dtype=float)
    for j in range(p):
        col = np.sort(Ztr[:, j])
        lo = np.searchsorted(col, Ztr[:, j], 'left'); hi = np.searchsorted(col, Ztr[:, j], 'right')
        A[:, j] = (lo + hi) * 0.5 / max(n - 1, 1)
        lo = np.searchsorted(col, Zte[:, j], 'left'); hi = np.searchsorted(col, Zte[:, j], 'right')
        B[:, j] = (lo + hi) * 0.5 / max(n - 1, 1)
    return A, B

def cluster_rank(Ztr, Zte, seed):
    A, B = rank_features(np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3))
    return ml.vote_links(A, B, seed, maps=30, size=8, passes=100)

def cluster_best(Ztr, Zte, seed):
    return ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1, 9)
te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
t0 = time.time(); g = cluster_best(Ztr, Zte, 1); t1 = time.time()
print("best time", round(t1-t0,1), "groups", len(set(g[0])|set(g[1])))
t0 = time.time(); g2 = cluster_rank(Ztr, Zte, 1); t1 = time.time()
print("rank time", round(t1-t0,1), "groups", len(set(g2[0])|set(g2[1])))
print("hits best", ml.hits(*g, y[tr], y[te]), "hits rank", ml.hits(*g2, y[tr], y[te]))
print("rank sd per col mean", rank_features(Ztr,Zte)[0].std())

```

```
script: scripts/step01.py
exit code: 0   time: 6.61 s
--- stdout ---
best time 2.9 groups 7
rank time 3.6 groups 7
hits best [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False] hits rank [ True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False]
rank sd per col mean 0.2894278741636798

```

## run_python Compare rank-distance vs best on three feature sets, two seeds

```python
import numpy as np, movement_lab as ml, time

def rank_features(Ztr, Zte):
    n, p = Ztr.shape
    A = np.empty_like(Ztr, dtype=float); B = np.empty_like(Zte, dtype=float)
    for j in range(p):
        col = np.sort(Ztr[:, j])
        lo = np.searchsorted(col, Ztr[:, j], 'left'); hi = np.searchsorted(col, Ztr[:, j], 'right')
        A[:, j] = (lo + hi) * 0.5 / max(n - 1, 1)
        lo = np.searchsorted(col, Zte[:, j], 'left'); hi = np.searchsorted(col, Zte[:, j], 'right')
        B[:, j] = (lo + hi) * 0.5 / max(n - 1, 1)
    return A, B

def cluster_rank(Ztr, Zte, seed):
    A, B = rank_features(np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3))
    return ml.vote_links(A, B, seed, maps=30, size=8, passes=100)

def cluster_best(Ztr, Zte, seed):
    return ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

import os
os.environ["SOM_THREADS"] = "8"
t0=time.time()
print("rank ", ml.score(cluster_rank, sets=("rqa","autocorr","tsfresh"), seeds=(1,2), jobs=8))
print("best ", ml.score(cluster_best, sets=("rqa","autocorr","tsfresh"), seeds=(1,2), jobs=8))
print("time", round(time.time()-t0,1))

```

```
script: scripts/step02.py
exit code: 0   time: 49.57 s
--- stdout ---
rank  {'rqa': 0.6516203703703703, 'autocorr': 0.8807870370370371, 'tsfresh': 0.9675925925925926, 'mean': 0.8333333333333334}
best  {'rqa': 0.6400462962962963, 'autocorr': 0.9016203703703703, 'tsfresh': 0.9699074074074074, 'mean': 0.8371913580246914}
time 49.4

```

## run_python Five-set, two-seed local comparison of rank distance vs current best

```python
import numpy as np, movement_lab as ml, time, os

def rank_features(Ztr, Zte):
    n, p = Ztr.shape
    A = np.empty_like(Ztr, dtype=float); B = np.empty_like(Zte, dtype=float)
    for j in range(p):
        col = np.sort(Ztr[:, j])
        lo = np.searchsorted(col, Ztr[:, j], 'left'); hi = np.searchsorted(col, Ztr[:, j], 'right')
        A[:, j] = (lo + hi) * 0.5 / max(n - 1, 1)
        lo = np.searchsorted(col, Zte[:, j], 'left'); hi = np.searchsorted(col, Zte[:, j], 'right')
        B[:, j] = (lo + hi) * 0.5 / max(n - 1, 1)
    return A, B

def cluster_rank(Ztr, Zte, seed):
    A, B = rank_features(np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3))
    return ml.vote_links(A, B, seed, maps=30, size=8, passes=100)

def cluster_best(Ztr, Zte, seed):
    return ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

os.environ["SOM_THREADS"]="8"
t0=time.time()
r = ml.score(cluster_rank, sets=ml.SETS, seeds=(1,2), jobs=8)
b = ml.score(cluster_best, sets=ml.SETS, seeds=(1,2), jobs=8)
print("rank", {k: round(v,4) for k,v in r.items()})
print("best", {k: round(v,4) for k,v in b.items()})
print("time", round(time.time()-t0,1))

```

```
script: scripts/step03.py
exit code: 0   time: 68.09 s
--- stdout ---
rank {'rqa': 0.6516, 'autocorr': 0.8808, 'spectr': 0.9815, 'mix': 0.9688, 'tsfresh': 0.9676, 'mean': 0.89}
best {'rqa': 0.64, 'autocorr': 0.9016, 'spectr': 0.9815, 'mix': 0.978, 'tsfresh': 0.9699, 'mean': 0.8942}
time 68.0

```

## score Rank-transformed features (training CDF for test rows) fed to the same 30-map vote_links

```python
import numpy as np
from movement_lab import vote_links


def _ranks(Ztr, Zte):
    """Rank of every value among the TRAINING values (average ranks, 0..1).
    Test rows are mapped with the training empirical CDF, so a test row's group
    never depends on the other test rows."""
    n, p = Ztr.shape
    A = np.empty((n, p)), B = np.empty((len(Zte), p))
    for j in range(p):
        col = np.sort(Ztr[:, j])
        lo = np.searchsorted(col, Ztr[:, j], "left")
        hi = np.searchsorted(col, Ztr[:, j], "right")
        A[:, j] = (lo + hi) * 0.5 / (n - 1)
        lo = np.searchsorted(col, Zte[:, j], "left")
        hi = np.searchsorted(col, Zte[:, j], "right")
        B[:, j] = (lo + hi) * 0.5 / (n - 1)
    return A, B


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    A, B = _ranks(Ztr, Zte)          # Manhattan distance now works on ranks
    return vote_links(A, B, seed, maps=30, size=8, passes=100)

```

```
It failed after 0.0 s:
SyntaxError: invalid syntax. Maybe you meant '==' or ':=' instead of '='? (<unknown>, line 10)
Score calls left: 2.
```

## score Same rank idea, rewritten without tuple assignment

```python
import numpy as np
from movement_lab import vote_links


def _ranks(Ztr, Zte):
    n = Ztr.shape[0]
    p = Ztr.shape[1]
    A = np.empty((n, p))
    B = np.empty((Zte.shape[0], p))
    for j in range(p):
        col = np.sort(Ztr[:, j])
        lo = np.searchsorted(col, Ztr[:, j], "left")
        hi = np.searchsorted(col, Ztr[:, j], "right")
        A[:, j] = (lo + hi) * 0.5 / (n - 1)
        lo = np.searchsorted(col, Zte[:, j], "left")
        hi = np.searchsorted(col, Zte[:, j], "right")
        B[:, j] = (lo + hi) * 0.5 / (n - 1)
    return A, B


def cluster(Ztr, Zte, seed):
    Ztr = np.clip(Ztr, -3, 3)
    Zte = np.clip(Zte, -3, 3)
    A, B = _ranks(Ztr, Zte)
    return vote_links(A, B, seed, maps=30, size=8, passes=100)

```

```
mean 0.8919, best so far 0.8944 on the same seeds: -0.0025 (standard error 0.0037; children better / worse: 21 / 19)
  rqa       0.6470  (+0.0093)
  autocorr  0.8912  (-0.0150)
  spectr    0.9861  (+0.0046)
  mix       0.9688  (-0.0093)
  tsfresh   0.9664  (-0.0023)
time 32.7 s. Score calls left: 1.
```

## finish 

```
Done.
```

## Summary

Built: rank-based distance for the map. Every feature column is replaced by its average rank (0..1) among the 432 training values; test rows are mapped through the training empirical CDF (searchsorted on the sorted training column), so a test row's group depends only on Ztr and on itself, never on the other test rows. The rank-space features are fed unchanged into the current best pipeline (clip ±3, 30 robust 8x8 maps, passes=100, clipped pull, link voting, spectral reading), so the only change is that all Manhattan winners/pulls/distances now work on ranks. Runs fine (7 groups, ~4 s per fold).

Scored (all five sets, scorer's seeds): mean 0.8919 vs best 0.8944 → −0.0025 (SE 0.0037; 21 children better / 19 worse). Per set: rqa +0.0093, spectr +0.0046, tsfresh −0.0023, mix −0.0093, autocorr −0.0150. A local 5-set/2-seed run before the score call agreed (0.8900 vs 0.8942). So the idea is neutral, not an improvement; I did not rescue it.

Most likely reason: the heavy tails were already tamed by the ±3 clipping plus the one-sd clipped pull (which is scale-adaptive, so ranks change nothing about the pull size); the rank transform therefore only throws away the magnitude of differences between samples, which hurts the sets where a few features carry strong amplitude signals (autocorr, mix), while the small gain on rqa comes from removing distributional noise in an already weak set. A second contributing factor (guess, not tested): test values outside the training range saturate at rank 0 or 1, so the most extreme segments lose their ordering information.
