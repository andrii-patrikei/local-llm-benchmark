# Trimmed-mean centroid test placement

After vote_links gives gtr, for each test row j compute Manhattan distance (on qnorm features) to all 432 training rows. For each of the 7 groups, take the 10 training rows closest to j in that group and use their median feature vector as the group representative. Assign j to the group with the smallest Manhattan distance to this trimmed median. This replaces vote_links' global centroid projection with a locally adaptive centroid.

Why: Heavy tails and cluster irregularity make a global centroid misleading; a local trimmed median adapts to each test point's neighbourhood while ignoring outliers.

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

## run_python Check the trimmed-median placement runs, timing, group count, one fold of autocorr seed 1

```python
import math, time
import numpy as np
from movement_lab import load, folds, standardize, hits, vote_links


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


def local_assign(Ztr, Zte, gtr, k=10):
    gtr = np.asarray(gtr)
    labels = np.unique(gtr)
    idx_by_g = [np.where(gtr == g)[0] for g in labels]
    D = np.abs(Zte[:, None, :] - Ztr[None, :, :]).sum(2)
    gte = np.empty(Zte.shape[0], dtype=int)
    for j in range(Zte.shape[0]):
        best_g, best_d = None, None
        for g, idx in zip(labels, idx_by_g):
            d = D[j, idx]
            m = min(k, idx.size)
            nearest = idx[np.argpartition(d, m - 1)[:m]]
            med = np.median(Ztr[nearest], axis=0)
            dd = np.abs(Zte[j] - med).sum()
            if best_d is None or dd < best_d:
                best_d, best_g = dd, g
        gte[j] = best_g
    return gte


def old_cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)


def new_cluster(Ztr, Zte, seed, k=10):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    return gtr, local_assign(Ztr, Zte, gtr, k)


X, y, child = load("autocorr")
names = list(dict.fromkeys(child))
fold = {names[c]: i % 9 for i, c in enumerate(child)}  # quick single fold
# time one call
t0 = time.time()
f = folds(child, 1)
te = f[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
gtr_o, gte_o = old_cluster(Ztr, Zte, 1)
t1 = time.time()
gtr_n, gte_n = new_cluster(Ztr, Zte, 1, k=10)
t2 = time.time()
print("times: old %.1fs, local %.1fs" % (t1 - t0, t2 - t1))
print("groups old gtr:", len(set(gtr_o.tolist())), "gte:", len(set(gte_o.tolist())))
print("groups new gtr:", len(set(gtr_n.tolist())), "gte:", len(set(gte_n.tolist())))
print("acc old:", hits(gtr_o, gte_o, y[tr], y[te]))
print("acc new k=10:", hits(gtr_n, gte_n, y[tr], y[te]))
```

```
script: scripts/step01.py
exit code: 1   time: 0.08 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_699/scripts/step01.py", line 71, in <module>
    fold = {names[c]: i % 9 for i, c in enumerate(child)}  # quick single fold
            ~~~~~^^^
TypeError: list indices must be integers or slices, not numpy.str_

```

## run_python Check the trimmed-median placement runs, timing, group count, one fold of autocorr seed 1

```python
import math, time
import numpy as np
from movement_lab import load, folds, standardize, hits, vote_links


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


def local_assign(Ztr, Zte, gtr, k=10):
    gtr = np.asarray(gtr)
    labels = np.unique(gtr)
    idx_by_g = [np.where(gtr == g)[0] for g in labels]
    D = np.abs(Zte[:, None, :] - Ztr[None, :, :]).sum(2)
    gte = np.empty(Zte.shape[0], dtype=int)
    for j in range(Zte.shape[0]):
        best_g, best_d = None, None
        for g, idx in zip(labels, idx_by_g):
            d = D[j, idx]
            m = min(k, idx.size)
            nearest = idx[np.argpartition(d, m - 1)[:m]]
            med = np.median(Ztr[nearest], axis=0)
            dd = np.abs(Zte[j] - med).sum()
            if best_d is None or dd < best_d:
                best_d, best_g = dd, g
        gte[j] = best_g
    return gte


def old_cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)


def new_cluster(Ztr, Zte, seed, k=10):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    return gtr, local_assign(Ztr, Zte, gtr, k)


X, y, child = load("autocorr")
f = folds(child, 1)
te = f[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr_o, gte_o = old_cluster(Ztr, Zte, 1)
t1 = time.time()
gtr_n, gte_n = new_cluster(Ztr, Zte, 1, k=10)
t2 = time.time()
print("times: old %.1fs, local %.1fs" % (t1 - t0, t2 - t1))
print("groups old gtr:", len(set(gtr_o.tolist())), "gte:", len(set(gte_o.tolist())))
print("groups new gtr:", len(set(gtr_n.tolist())), "gte:", len(set(gte_n.tolist())))
print("acc old:", hits(gtr_o, gte_o, y[tr], y[te]))
print("acc new k=10:", hits(gtr_n, gte_n, y[tr], y[te]))
```

```
script: scripts/step02.py
exit code: 0   time: 4.24 s
--- stdout ---
times: old 2.1s, local 2.0s
groups old gtr: 7 gte: 7
groups new gtr: 7 gte: 7
acc old: [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False]
acc new k=10: [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True False  True  True  True  True  True  True  True  True False]

```

## run_python Compare old centroid placement vs trimmed-median k=5/10/15 on 6 folds of autocorr

```python
import math, time
import numpy as np
from movement_lab import load, folds, standardize, hits, vote_links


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


def local_assign(Ztr, Zte, gtr, k=10):
    gtr = np.asarray(gtr)
    labels = np.unique(gtr)
    idx_by_g = [np.where(gtr == g)[0] for g in labels]
    D = np.abs(Zte[:, None, :] - Ztr[None, :, :]).sum(2)
    gte = np.empty(Zte.shape[0], dtype=int)
    for j in range(Zte.shape[0]):
        best_g, best_d = None, None
        for g, idx in zip(labels, idx_by_g):
            d = D[j, idx]
            m = min(k, idx.size)
            nearest = idx[np.argpartition(d, m - 1)[:m]]
            med = np.median(Ztr[nearest], axis=0)
            dd = np.abs(Zte[j] - med).sum()
            if best_d is None or dd < best_d:
                best_d, best_g = dd, g
        gte[j] = best_g
    return gte


X, y, child = load("autocorr")
res = {kk: [] for kk in ("old", "k5", "k10", "k15")}
t0 = time.time()
for seed in (1, 2):
    for te in folds(child, seed)[:3]:
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        Zq, Ztq = _qnorm(Ztr, Zte, 2.5)
        gtr, gte_o = vote_links(Zq, Ztq, seed, maps=30, size=8, passes=100)
        res["old"].append(hits(gtr, gte_o, y[tr], y[te]).mean())
        for k in (5, 10, 15):
            gte = local_assign(Zq, Ztq, gtr, k)
            res["k%d" % k].append(hits(gtr, gte, y[tr], y[te]).mean())
print("time %.1fs" % (time.time() - t0))
for kk, v in res.items():
    print(kk, ["%.3f" % a for a in v], "mean %.3f" % np.mean(v))
```

```
script: scripts/step03.py
exit code: 0   time: 12.08 s
--- stdout ---
time 12.0s
old ['0.938', '0.938', '0.979', '0.979', '0.771', '0.896'] mean 0.917
k5 ['0.917', '0.917', '0.938', '0.979', '0.792', '0.875'] mean 0.903
k10 ['0.917', '0.938', '0.958', '0.958', '0.792', '0.896'] mean 0.910
k15 ['0.917', '0.938', '0.958', '0.979', '0.771', '0.917'] mean 0.913

```

## score Trimmed-mean (k=10 nearest per group, median) test placement replacing vote_links centroid projection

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


def _local_assign(Ztr, Zte, gtr, k=10):
    """Place each test row by the median of its k nearest training rows per group."""
    gtr = np.asarray(gtr)
    labels = np.unique(gtr)
    idx_by_g = [np.where(gtr == g)[0] for g in labels]
    D = np.abs(Zte[:, None, :] - Ztr[None, :, :]).sum(2)
    gte = np.empty(Zte.shape[0], dtype=int)
    for j in range(Zte.shape[0]):
        best_g, best_d = None, None
        for g, idx in zip(labels, idx_by_g):
            d = D[j, idx]
            m = min(k, idx.size)
            nearest = idx[np.argpartition(d, m - 1)[:m]]
            med = np.median(Ztr[nearest], axis=0)
            dd = np.abs(Zte[j] - med).sum()
            if best_d is None or dd < best_d:
                best_d, best_g = dd, g
        gte[j] = best_g
    return gte


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    return gtr, _local_assign(Ztr, Zte, gtr, k=10)
```

```
mean 0.8931, best so far 0.9009 on the same seeds: -0.0079 (standard error 0.0022; children better / worse: 5 / 22)
  rqa       0.6319  (-0.0220)
  autocorr  0.8924  (-0.0069)
  spectr    0.9861  (-0.0035)
  mix       0.9815  (-0.0069)
  tsfresh   0.9734  (+0.0000)
time 26.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: kept the best method's qnorm + vote_links (30 maps, size 8) training grouping, and replaced only the test placement. Each test row is assigned to the group whose 10 nearest training rows (Manhattan distance on qnorm features) have the smallest Manhattan distance to their per-feature median (trimmed-mean centroid). Verified it runs (~2 s per fold, 7 groups, deterministic, per-row placement).

Scores (all five sets, same seeds as the best): mean 0.8931 vs best 0.9009, difference -0.0079 (SE 0.0022; 5 children better / 22 worse). Worse on rqa (-0.022), autocorr (-0.007), mix (-0.007); flat on tsfresh; spectr only -0.004. The local trimmed median is clearly worse overall, so I did not try to rescue it.

Most likely reason: vote_links places test rows through the link matrix T, i.e. through the maps' node co-assignment structure — a global, topology-aware projection that carries the clustering information learned by the 30 maps. The trimmed median throws that structure away and becomes a small-neighbourhood rule on the rank-transformed features: with heavy-tailed, irregular groups the 10 nearest training rows of a group often come from one child or from overlapping tasks, so the local median is noisy and biased toward whichever task dominates the neighbourhood. (The exact mechanism — neighbour sampling vs. lost map topology — is a guess; I only measured the aggregate drop.)
