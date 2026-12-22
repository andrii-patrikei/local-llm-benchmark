# Weighted voting by map confidence

For each of the 30 maps, after computing its co-association matrix C_m, compute the mean within-map silhouette-like score: for each row, compute the ratio of its average link weight to its top-7 nodes versus all other nodes. Average this score across rows to get a confidence scalar for that map. When building the final averaged co-association matrix C, weight each map's C_m by its confidence score raised to power 2 (so confident maps contribute more). Keep everything else identical.

Why: Not all 30 maps are equally informative — some maps converge to degenerate prototype configurations where many nodes are empty or links are near-random. Down-weighting low-confidence maps should sharpen the co-association structure without needing more maps.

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

## run_python test weighted voting on autocorr seed 1 fold 0

```python
import time
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS

def _conf(C, k=7):
    s = np.sort(C, axis=1)
    top = s[:, -k:].mean(1)
    allm = C.mean(1)
    return float(np.mean(top / np.maximum(allm, 1e-12)))

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    Qs, Ts, confs = [], [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        confs.append(_conf(C))
        Qs.append(Q[np.ix_(a, a)])
        Ts.append(Q[np.ix_(b, a)])
    confs = np.array(confs)
    w = confs ** 2
    w = w / w.sum()
    for m in range(maps):
        S += w[m] * Qs[m]
        T += w[m] * Ts[m]
    ww, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / ww)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

import movement_lab as ml
X, y, child = ml.load("autocorr")
Ztr0, Zte0 = ml.standardize(X, X)  # placeholder
folds = ml.folds(child, 1, k=9)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time()-t0)
print("acc", ml.hits(gtr, gte, y[tr], y[te]).mean(), "groups", len(set(gtr)|set(gte)))

# also unweighted baseline for same split
def base(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    ww, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / ww)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
t0=time.time()
gtr2, gte2 = base(Ztr, Zte, 1)
print("base acc", ml.hits(gtr2, gte2, y[tr], y[te]).mean(), "time", time.time()-t0)
```

```
script: scripts/step01.py
exit code: 0   time: 3.82 s
--- stdout ---
time 1.9126238822937012
acc 0.9375 groups 7
base acc 0.9375 time 1.8148751258850098

```

## run_python check confidence spread across maps

```python
import numpy as np, math
import movement_lab as ml
from movement_lab import train_map, dist, links

def _conf(C, k=7):
    s = np.sort(C, axis=1)
    top = s[:, -k:].mean(1)
    return float(np.mean(top / np.maximum(C.mean(1), 1e-12)))

X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1, k=9)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
confs=[]
for i in range(30):
    W = train_map(Ztr, 1000*1+i, 8, passes=100)
    a = dist(Ztr, W).argmin(1)
    C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
    confs.append(_conf(C))
confs=np.array(confs)
print("conf mean %.3f sd %.3f min %.3f max %.3f" % (confs.mean(), confs.std(), confs.min(), confs.max()))
print("weights^2 share max %.3f" % ((confs**2/ (confs**2).sum()).max()))
```

```
script: scripts/step02.py
exit code: 0   time: 2.06 s
--- stdout ---
conf mean 9.122 sd 0.025 min 9.000 max 9.143
weights^2 share max 0.033

```

## score weighted vote_links: co-association per map weighted by confidence^2 (30 maps, size 8)

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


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


def _confidence(C, k=7):
    """Mean over rows: average weight to the k strongest nodes vs the average of all nodes."""
    s = np.sort(C, axis=1)
    top = s[:, -k:].mean(1)
    return float(np.mean(top / np.maximum(C.mean(1), 1e-12)))


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes = 30, 8, 100
    Qs, Ts, confs = [], [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        confs.append(_confidence(C))
        Qs.append(Q[np.ix_(a, a)])
        Ts.append(Q[np.ix_(b, a)])
    w = np.array(confs) ** 2
    w = w / w.sum()
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for m in range(maps):
        S += w[m] * Qs[m]
        T += w[m] * Ts[m]
    ww, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / ww)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9009, best so far 0.9009 on the same seeds: +0.0000 (standard error 0.0000; children better / worse: 0 / 0)
  rqa       0.6539  (+0.0000)
  autocorr  0.8993  (+0.0000)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 27.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the 30-map vote_links ensemble (quantile-normalized features, size-8 maps) with each map's co-association matrix weighted by a confidence scalar (mean top-7 link weight / mean weight over all nodes, averaged across rows) raised to power 2, instead of uniform 1/30 weights. Scored on the same seeds as the best: mean accuracy 0.9009, identical to the baseline (+0.0000 on all five feature sets, 0 children better, 0 worse). Reason: the confidence metric is nearly constant across maps (measured mean 9.12, sd 0.025; after squaring, the largest weight is within 0.1% of uniform), so the weighted average is indistinguishable from the unweighted one. The idea cannot sharpen the co-association structure because this confidence measure does not discriminate good from degenerate maps in this ensemble.
