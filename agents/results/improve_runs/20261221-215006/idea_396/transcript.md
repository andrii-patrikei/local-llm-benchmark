# Multi-start spectral k-means

In the final reading of the averaged co-association matrix, run kmeans with 20 different seeds for k=7 and select the labeling with the lowest sum of squared distances to its centres. Leave map training, voting, and test placement unchanged.

Why: The current single seeded k-means can choose different local optima on the noisy spectral embedding. Multiple restarts reduce that reading variance while preserving the established spectral method.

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

## run_python Run multi-start spectral k-means on autocorr, seed 1: timing, group count

```python
import time, numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, hits

def cluster(Ztr, Zte, seed, restarts=20):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr, 1000*seed+i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    w, U, d = top_vectors(S, GROUPS)
    Un = unit_rows(U)
    best = (np.inf, None, None)
    costs = []
    for r in range(restarts):
        lab, centres = kmeans(Un, GROUPS, seed + r)
        c = ((Un - centres[lab]) ** 2).sum()
        costs.append(c)
        if c < best[0]:
            best = (c, lab, centres)
    lab, centres = best[1], best[2]
    print("costs across restarts: min %.4f max %.4f" % (min(costs), max(costs)))
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
te = folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time %.1fs, train groups %s, test groups %s" % (time.time()-t0, sorted(set(gtr)), sorted(set(gte))))
print("accuracy", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 2.22 s
--- stdout ---
costs across restarts: min 21.4594 max 21.4594
time 2.1s, train groups [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)], test groups [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)]
accuracy 0.9375

```

## run_python Check k-means cost spread across 20 seeds on all five feature sets

```python
import numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS

def embedding(X, y, child, te, seed):
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(np.clip(X[tr], -3, 3), np.clip(X[te], -3, 3))
    S = np.zeros((len(Ztr), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr, 1000*seed+i, 8, passes=100)
        a = dist(Ztr, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
    w, U, d = top_vectors(S, GROUPS)
    return unit_rows(U)

for s in ("rqa", "autocorr", "spectr", "mix", "tsfresh"):
    X, y, child = load(s)
    te = folds(child, 1)[0]
    Un = embedding(X, y, child, te, 1)
    costs = [((Un - kmeans(Un, GROUPS, r)[1][kmeans(Un, GROUPS, r)[0]]) ** 2).sum() for r in range(20)]
    print(s, "cost spread: min %.4f max %.4f diff %.2e" % (min(costs), max(costs), max(costs)-min(costs)))
```

```
script: scripts/step02.py
exit code: 0   time: 11.88 s
--- stdout ---
rqa cost spread: min 64.6064 max 65.7702 diff 1.16e+00
autocorr cost spread: min 20.9125 max 20.9125 diff 0.00e+00
spectr cost spread: min 6.2396 max 6.2396 diff 0.00e+00
mix cost spread: min 8.1425 max 8.1425 diff 0.00e+00
tsfresh cost spread: min 7.9096 max 7.9096 diff 0.00e+00

```

## score vote_links(30 maps, size 8) unchanged, but final spectral reading uses best of 20 k-means seeds (400 starts total) instead of one

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, restarts=20):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    Un = unit_rows(U)
    best = (np.inf, None, None)
    for r in range(restarts):
        lab, centres = kmeans(Un, GROUPS, seed + r)
        cost = ((Un - centres[lab]) ** 2).sum()
        if cost < best[0]:
            best = (cost, lab, centres)
    lab, centres = best[1], best[2]
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8942, best so far 0.8944 on the same seeds: -0.0002 (standard error 0.0005; children better / worse: 2 / 3)
  rqa       0.6366  (-0.0012)
  autocorr  0.9062  (+0.0000)
  spectr    0.9815  (+0.0000)
  mix       0.9780  (+0.0000)
  tsfresh   0.9688  (+0.0000)
time 28.7 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built multi-start spectral k-means: the 30-map vote and co-association embedding of vote_links(30 maps, size 8, 100 passes) unchanged, but the final reading runs kmeans on the unit-normalized spectral embedding with 20 different seeds (400 k-means++ starts total) and keeps the labeling with the lowest sum of squared distances to its centres; test placement unchanged. Scored 0.8942 mean vs 0.8944 for the current best (-0.0002, SE 0.0005): a wash. Per-set: autocorr, spectr, mix, tsfresh all exactly +0.0000; rqa -0.0012. Local checks explain why: on 4 of 5 feature sets all 20 restarts converge to the identical k-means cost (the single seeded call already does 20 internal starts and reliably finds the same optimum), so multi-start can only change anything on rqa — and there, the lower-cost solutions found by extra seeds did not produce better task grouping (lower k-means cost ≠ better alignment with tasks). The idea is a no-op because the spectral reading was already stable; the variance the idea hoped to remove is not in the k-means initialization. Not rescued further, per instructions.
