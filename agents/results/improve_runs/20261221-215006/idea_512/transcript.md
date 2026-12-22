# Bootstrap 80% of rows per map

For each of the 30 maps, instead of training on all 432 rows, sample a random subset of 346 rows (80% of 432) without replacement. Use a seed offset of seed*100+m to make each map's sample reproducible. Train the 8×8 map on this subset, compute its co-association matrix only on the sampled rows (filling unsampled rows with zeros), then average all 30 matrices as usual before spectral reading.

Why: Row subsampling adds diversity across maps beyond what random initialization provides, reducing variance in the ensemble consensus and potentially sharpening the co-association structure, similar to random forest bagging but on individual segments.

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

## run_python check SOM speed and data shapes

```python
import time
import numpy as np
import som_core
print("som_core lib:", som_core.lib() is not None)

from movement_lab import load, standardize, folds, train_map, links, dist

X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
print("shapes", Ztr.shape, Zte.shape)

t0 = time.time()
W = train_map(Ztr, 1234, 8, passes=100)
print("one map:", time.time() - t0, "s")

```

```
script: scripts/step01.py
exit code: 0   time: 0.15 s
--- stdout ---
som_core lib: True
shapes (384, 27) (48, 27)
one map: 0.05690741539001465 s

```

## run_python compare bootstrap vote_links vs best on autocorr, seed 1

```python
import math, time
import numpy as np
from movement_lab import (load, standardize, folds, score, train_map, links, dist,
                          top_vectors, unit_rows, kmeans, GROUPS, vote_links)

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

def boot_cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, frac=0.8):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, Tn = len(Ztr), len(Zte)
    m = int(round(frac * N))
    S = np.zeros((N, N))
    T = np.zeros((Tn, N))
    for i in range(maps):
        s = seed * 100 + i
        idx = np.sort(np.random.default_rng(s).choice(N, size=m, replace=False))
        W = train_map(Ztr[idx], s, size, passes=passes)
        a = dist(Ztr[idx], W).argmin(1)
        C = links(Ztr[idx], W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S[np.ix_(idx, idx)] += Q / maps
        b = dist(Zte, W).argmin(1)
        T[:, idx] += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte

import best
def best_cluster(Ztr, Zte, seed):
    Ztr, Zte = best._qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

t0 = time.time()
r_boot = score(boot_cluster, sets=("autocorr",), seeds=(1,))
print("boot autocorr seed1:", r_boot, "%.1fs" % (time.time()-t0))
t0 = time.time()
r_best = score(best_cluster, sets=("autocorr",), seeds=(1,))
print("best autocorr seed1:", r_best, "%.1fs" % (time.time()-t0))

```

```
script: scripts/step02.py
exit code: 1   time: 0.39 s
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
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_512/movement_lab.py", line 326, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_512/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
                 ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_512/scripts/step02.py", line 50, in boot_cluster
    S[np.ix_(idx, idx)] += Q / maps
ValueError: operands could not be broadcast together with shapes (307,307) (64,64) (307,307) 
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_512/scripts/step02.py", line 65, in <module>
    r_boot = score(boot_cluster, sets=("autocorr",), seeds=(1,))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_512/movement_lab.py", line 314, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
ValueError: operands could not be broadcast together with shapes (307,307) (64,64) (307,307) 

```

## run_python fixed bootstrap vs best on autocorr, seed 1

```python
import math, time
import numpy as np
from movement_lab import (load, standardize, folds, score, train_map, links, dist,
                          top_vectors, unit_rows, kmeans, GROUPS, vote_links)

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

def boot_cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, frac=0.8):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, Tn = len(Ztr), len(Zte)
    m = int(round(frac * N))
    S = np.zeros((N, N))
    T = np.zeros((Tn, N))
    for i in range(maps):
        s = seed * 100 + i
        idx = np.sort(np.random.default_rng(s).choice(N, size=m, replace=False))
        W = train_map(Ztr[idx], s, size, passes=passes)
        a = dist(Ztr[idx], W).argmin(1)
        C = links(Ztr[idx], W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S[np.ix_(idx, idx)] += Q[np.ix_(a, a)] / maps
        b = dist(Zte, W).argmin(1)
        T[:, idx] += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte

def best_cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

t0 = time.time()
r_boot = score(boot_cluster, sets=("autocorr",), seeds=(1,))
print("boot autocorr seed1:", r_boot, "%.1fs" % (time.time()-t0))
t0 = time.time()
r_best = score(best_cluster, sets=("autocorr",), seeds=(1,))
print("best autocorr seed1:", r_best, "%.1fs" % (time.time()-t0))

```

```
script: scripts/step03.py
exit code: 0   time: 18.39 s
--- stdout ---
boot autocorr seed1: {'autocorr': 0.9050925925925926, 'mean': 0.9050925925925926} 8.1s
best autocorr seed1: {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629} 10.2s

```

## score Bootstrap 80% row subsample per map in the 30-map vote_links ensemble; co-association scattered from sampled rows only.

```python
import math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS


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


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, frac=0.8):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, Tn = len(Ztr), len(Zte)
    m = int(round(frac * N))
    S = np.zeros((N, N))
    T = np.zeros((Tn, N))
    for i in range(maps):
        s = seed * 100 + i
        idx = np.sort(np.random.default_rng(s).choice(N, size=m, replace=False))
        W = train_map(Ztr[idx], s, size, passes=passes)
        a = dist(Ztr[idx], W).argmin(1)
        C = links(Ztr[idx], W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S[np.ix_(idx, idx)] += Q[np.ix_(a, a)] / maps
        b = dist(Zte, W).argmin(1)
        T[:, idx] += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte

```

```
mean 0.8991, best so far 0.9009 on the same seeds: -0.0019 (standard error 0.0016; children better / worse: 11 / 16)
  rqa       0.6528  (-0.0012)
  autocorr  0.8993  (+0.0000)
  spectr    0.9873  (-0.0023)
  mix       0.9873  (-0.0012)
  tsfresh   0.9688  (-0.0046)
time 22.6 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built a bootstrap variant of the current best method (30-map vote_links ensemble on quantile-normalized features, 8x8 hex maps, spectral co-association read): each map trains on a random 80% subset (346 of 432 rows, reproducible via seed*100+i), its link matrix is computed on the sampled rows only and scattered into the full co-association matrices (unsampled rows get zero contribution per map), then the usual spectral reading and test projection. Verified it runs deterministically (~8 s per set/seed) and gave +0.005 on one seed (noise). Full scorer: mean 0.8991 vs best 0.9009, difference -0.0019 (SE 0.0016) — no gain on any of the five feature sets (rqa -0.001, autocorr 0.000, spectr -0.002, mix -0.001, tsfresh -0.005). Most likely reason: each map sees 20% fewer rows, so per-map link estimates are noisier, and the zero-filled rows add variance to the consensus that the random-initialization diversity already covers; bagging diversity does not compensate for the lost data. Not rescued further; the idea does not improve the method.
