# Per-row rank normalization before maps

Replace the current column-wise quantile normalization with per-row quantile normalization. For each row of Ztr (and separately Zte), sort the 27 feature values within that row, map ranks to Gaussian quantiles using the same _quantile_table(27), then clip to [-2.5, 2.5]. This makes each row's profile comparable regardless of which features are naturally large or small. Everything else stays the same: 30 maps, size=8, passes=100.

Why: Column-wise qnorm equalizes each feature across rows but leaves rows with very different value ranges, which inflates Manhattan distances for some rows. Per-row normalization makes each row's pattern orientation-invariant, which should help the map winner find more consistent node assignments across tasks.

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

## run_python Test per-row qnorm on autocorr, seed 1, one fold

```python
import math, time
import numpy as np
from movement_lab import load, standardize, folds, score
import importlib, sys
sys.path.insert(0, '.')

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

def _row_qnorm(Ztr, Zte, clip):
    d = Ztr.shape[1]
    tab = _quantile_table(d)
    def norm(A):
        order = np.argsort(A, axis=1, kind="stable")
        ranks = np.empty_like(order)
        np.put_along_axis(ranks, order, np.arange(d)[None, :], axis=1)
        return np.clip(tab[ranks], -clip, clip)
    return norm(Ztr), norm(Zte)

from movement_lab import vote_links

def cluster_rowq(Ztr, Zte, seed):
    Ztr, Zte = _row_qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, child = load("autocorr")
tr, te = folds(child, 1, 9)
te = np.setdiff1d(np.arange(len(y)), te)
tr = np.setdiff1d(np.arange(len(y)), te)
A, B = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster_rowq(A, B, 1)
print("time:", round(time.time()-t0, 1), "groups:", len(set(gtr)), len(set(gte)))

# quick accuracy on this one fold
from movement_lab import hits
print("acc:", hits(gtr, gte, y[tr], y[te]).mean())

# compare column-wise version on the same fold
best = importlib.import_module('best')
t0 = time.time()
gtr2, gte2 = best.cluster(A, B, 1)
print("colq time:", round(time.time()-t0,1), "acc:", hits(gtr2, gte2, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 1   time: 0.11 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_687/scripts/step01.py", line 39, in <module>
    tr, te = folds(child, 1, 9)
    ^^^^^^
ValueError: too many values to unpack (expected 2, got 9)

```

## run_python Test per-row qnorm vs column qnorm on one fold, autocorr seed 1

```python
import math, time
import numpy as np
from movement_lab import load, standardize, folds, hits, vote_links
import importlib, sys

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

def _row_qnorm(Ztr, Zte, clip):
    d = Ztr.shape[1]
    tab = _quantile_table(d)
    def norm(A):
        order = np.argsort(A, axis=1, kind="stable")
        ranks = np.empty_like(order)
        np.put_along_axis(ranks, order, np.arange(d)[None, :], axis=1)
        return np.clip(tab[ranks], -clip, clip)
    return norm(Ztr), norm(Zte)

def cluster_rowq(Ztr, Zte, seed):
    Ztr, Zte = _row_qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, child = load("autocorr")
fold_lists = folds(child, 1, 9)
te_idx = np.concatenate(fold_lists[8]) if False else None
# pick one fold as test, rest as train
te = np.array(fold_lists[0])
tr = np.setdiff1d(np.arange(len(y)), te)
A, B = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster_rowq(A, B, 1)
print("rowq time:", round(time.time()-t0,1), "groups:", len(set(gtr)), "acc:", hits(gtr, gte, y[tr], y[te]).mean())

best = importlib.import_module('best')
t0 = time.time()
gtr2, gte2 = best.cluster(A, B, 1)
print("colq time:", round(time.time()-t0,1), "acc:", hits(gtr2, gte2, y[tr], y[te]).mean())
```

```
script: scripts/step02.py
exit code: 0   time: 3.89 s
--- stdout ---
rowq time: 1.9 groups: 7 acc: 0.9791666666666666
colq time: 1.9 acc: 0.9375

```

## run_python Compare row vs column qnorm over folds on two sets

```python
import math, time
import numpy as np
from movement_lab import load, standardize, folds, hits, vote_links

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

def _row_qnorm(Ztr, Zte, clip):
    d = Ztr.shape[1]
    tab = _quantile_table(d)
    def norm(A):
        order = np.argsort(A, axis=1, kind="stable")
        ranks = np.empty_like(order)
        np.put_along_axis(ranks, order, np.arange(d)[None, :], axis=1)
        return np.clip(tab[ranks], -clip, clip)
    return norm(Ztr), norm(Zte)

def cluster_rowq(Ztr, Zte, seed):
    Ztr, Zte = _row_qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

import importlib
best = importlib.import_module('best')

for s in ("autocorr", "rqa"):
    X, y, child = load(s)
    for seed in (1, 2):
        a1 = a2 = 0; n = 0
        for te in folds(child, seed, 9):
            tr = np.setdiff1d(np.arange(len(y)), te)
            A, B = standardize(X[tr], X[te])
            g1, t1 = cluster_rowq(A, B, seed)
            g2, t2 = best.cluster(A, B, seed)
            a1 += hits(g1, t1, y[tr], y[te]).sum(); a2 += hits(g2, t2, y[tr], y[te]).sum(); n += len(te)
        print(s, seed, "rowq:", round(a1/n,4), "colq:", round(a2/n,4))
```

```
script: scripts/step03.py
exit code: None   time: 120.02 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## score Per-row rank normalization replaces column-wise qnorm before the 30-map vote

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


def _row_qnorm(Ztr, Zte, clip):
    d = Ztr.shape[1]
    tab = _quantile_table(d)

    def norm(A):
        order = np.argsort(A, axis=1, kind="stable")
        ranks = np.empty_like(order)
        np.put_along_axis(ranks, order, np.arange(d)[None, :], axis=1)
        return np.clip(tab[ranks], -clip, clip)

    return norm(Ztr), norm(Zte)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _row_qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8685, best so far 0.9009 on the same seeds: -0.0324 (standard error 0.0071; children better / worse: 9 / 43)
  rqa       0.6782  (+0.0243)
  autocorr  0.9062  (+0.0069)
  spectr    0.9792  (-0.0104)
  mix       0.8530  (-0.1354)
  tsfresh   0.9259  (-0.0475)
time 24.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built per-row rank normalization: for each row of Ztr/Zte, sort the 27 feature values, map within-row ranks to Gaussian quantiles via the same _quantile_table(27), clip to [-2.5, 2.5], then run the unchanged 30-map vote (size=8, passes=100). Scored mean accuracy 0.8685 vs the current best 0.9009 — clearly worse (−0.0324, 43 children worse vs 9 better). It helped only on rqa (+0.024) and marginally on autocorr (+0.007), but badly hurt spectr (−0.010), tsfresh (−0.048) and especially mix (−0.135). Most likely reason: per-row normalization discards each feature's absolute magnitude, which the maps and link-based voting rely on to separate tasks that differ in overall feature level; making rows' value profiles orientation-invariant collapses distinctions the column-wise normalization preserved. (The rqa gain is likely because rqa features are weak and heavy-tailed, so per-row rescaling removes outlier-driven distortion there — untested guess.) The idea is rejected; the column-wise qnorm + vote_links method stays the best.
