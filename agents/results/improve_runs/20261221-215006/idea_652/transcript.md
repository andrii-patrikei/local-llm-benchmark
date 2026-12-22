# Feature-subset diversity across ensemble members

For each of the 30 maps, randomly select 18 of the 27 features (without replacement, using a seeded RNG derived from the map index and input seed). Train that map on only those 18 features. For co-association, evaluate all rows (including test rows) using the same 18-feature subspaces as the map was trained on. Build each map's co-association matrix from its own feature subspace, normalize by row sums, average all 30 into C, then do the standard spectral reading.

Why: Feature subsampling is a classic ensemble diversity technique; with 27 heavy-tailed features some are likely noisy or redundant. Random subsets force each map to emphasize different feature combinations, producing a richer and less correlated co-association signal than 30 identical-feature maps.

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

## run_python test feature-subset ensemble on one fold

```python
import math, time, numpy as np
from movement_lab import load, standardize, train_map, links, top_vectors, kmeans, unit_rows, GROUPS, dist, score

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

def cluster_fs(Ztr, Zte, seed, maps=30, size=8, passes=100, sub=18):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    n, d = Ztr.shape
    S = np.zeros((n, n))
    T = np.zeros((len(Zte), n))
    for i in range(maps):
        rng = np.random.RandomState(1000 * seed + i)
        feat = np.sort(rng.choice(d, sub, replace=False))
        Zs = Ztr[:, feat]
        Ts = Zte[:, feat]
        W = train_map(np.ascontiguousarray(Zs), 1000 * seed + i, size, passes=passes)
        a, b = dist(Zs, W).argmin(1), dist(Ts, W).argmin(1)
        C = links(Zs, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d_ = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d_[:, None] / d_
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d_ = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d_ @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

# test one set, one seed
X, y, child = load("autocorr")
te = np.where(child == child[0])[0]
tr = np.setdiff1d(np.arange(len(y)), te)
t0 = time.time()
gtr, gte = cluster_fs(*standardize(X[tr], X[te]), seed=1)
print("time", time.time()-t0, "groups", len(set(gtr)|set(gte)))
from movement_lab import hits
print("acc", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 1.65 s
--- stdout ---
time 1.5604228973388672 groups 7
acc 1.0

```

## run_python placeholder

```python
import time, numpy as np
import scripts.step01 as _  # can't import; re-implement quickly via exec
```

```
script: scripts/step02.py
exit code: 0   time: 1.68 s
--- stdout ---
time 1.5959060192108154 groups 7
acc 1.0

```

## run_python compare feature-subset ensemble vs best on 2 sets, 2 seeds

```python
import math, time, numpy as np
from movement_lab import load, standardize, train_map, links, top_vectors, kmeans, unit_rows, GROUPS, dist, folds, hits

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster_fs(Ztr, Zte, seed, maps=30, size=8, passes=100, sub=18):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    n, d = Ztr.shape
    S = np.zeros((n, n)); T = np.zeros((len(Zte), n))
    for i in range(maps):
        rng = np.random.RandomState(1000 * seed + i)
        feat = np.sort(rng.choice(d, sub, replace=False))
        Zs, Ts = np.ascontiguousarray(Ztr[:, feat]), np.ascontiguousarray(Zte[:, feat])
        W = train_map(Zs, 1000 * seed + i, size, passes=passes)
        a, b = dist(Zs, W).argmin(1), dist(Ts, W).argmin(1)
        C = links(Zs, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d_ = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d_[:, None] / d_
        S += Q[np.ix_(a, a)] / maps; T += Q[np.ix_(b, a)] / maps
    w, U, d_ = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d_ @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

from movement_lab import vote_links

def eval_method(fn, sets, seeds):
    out = {}
    for s in sets:
        X, y, child = load(s)
        accs = []
        for seed in seeds:
            for te in folds(child, seed, 9)[:4]:
                tr = np.setdiff1d(np.arange(len(y)), te)
                gtr, gte = fn(*standardize(X[tr], X[te]), seed)
                accs.append(hits(gtr, gte, y[tr], y[te]).mean())
        out[s] = np.mean(accs)
    out["mean"] = np.mean([out[s] for s in sets])
    return out

seeds = (1, 2)
sets = ("autocorr", "tsfresh")
t0 = time.time()
print("best  :", eval_method(lambda a,b,s: vote_links(_qnorm(a,b,2.5)[0], _qnorm(a,b,2.5)[1], s, maps=30, size=8, passes=100), sets, seeds))
print("fs18  :", eval_method(cluster_fs, sets, seeds))
print("time", time.time()-t0)
```

```
script: scripts/step03.py
exit code: 0   time: 53.11 s
--- stdout ---
best  : {'autocorr': np.float64(0.9192708333333333), 'tsfresh': np.float64(0.9739583333333333), 'mean': np.float64(0.9466145833333333)}
fs18  : {'autocorr': np.float64(0.921875), 'tsfresh': np.float64(0.9401041666666667), 'mean': np.float64(0.9309895833333334)}
time 53.02867007255554

```

## score feature-subset diversity: 30 maps each on a random 18-of-27 feature subspace

```python
import math
import numpy as np
from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, GROUPS, dist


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
    n, d = Ztr.shape
    maps, size, passes, sub = 30, 8, 100, 18
    S = np.zeros((n, n))
    T = np.zeros((len(Zte), n))
    for i in range(maps):
        rng = np.random.RandomState(1000 * seed + i)
        feat = np.sort(rng.choice(d, sub, replace=False))
        Zs = np.ascontiguousarray(Ztr[:, feat])
        Ts = np.ascontiguousarray(Zte[:, feat])
        W = train_map(Zs, 1000 * seed + i, size, passes=passes)
        a, b = dist(Zs, W).argmin(1), dist(Ts, W).argmin(1)
        C = links(Zs, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dd[:, None] / dd
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8926, best so far 0.9009 on the same seeds: -0.0083 (standard error 0.0024; children better / worse: 8 / 29)
  rqa       0.6238  (-0.0301)
  autocorr  0.9016  (+0.0023)
  spectr    0.9850  (-0.0046)
  mix       0.9838  (-0.0046)
  tsfresh   0.9688  (-0.0046)
time 18.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the feature-subset-diversity ensemble: 30 robust SOM maps (8x8, 100 passes) each trained on a random 18-of-27 feature subspace (seeded per map), with per-subspace co-association matrices normalized, averaged, and read by the standard spectral clustering, keeping the qnorm(2.5) preprocessing of the current best. Scorer result: mean 0.8926 vs 0.9009 best (-0.0083, SE 0.0024; 29/37 children worse), driven mainly by the weakest feature set rqa (-0.0301); the other four sets were roughly neutral. Most likely reason: with only 27 standardized features (many redundant/noisy), dropping 9 per map removes task-relevant signal faster than ensemble diversity adds it — on the weak rqa set almost every feature matters, so subsampling mostly injects noise into the co-association. The idea is clearly worse; not rescued.
