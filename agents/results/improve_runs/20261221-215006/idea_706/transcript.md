# Subsample training rows for map diversity

For each of the 30 maps in vote_links, before training, randomly subsample 80% of the training rows (without replacement) to form a bootstrap-like subset. Train the map only on this subset. When building the co-association matrix for that map, use ALL 432 training rows: for rows not in the training subset, find their best node by distance to the trained prototypes and build their links normally. This gives each map a slightly different prototype configuration due to the different training subset, increasing diversity across the 30 maps. Keep all other parameters (size=8, passes=100, alpha default, qnorm clip=2.5) identical.

Why: The 30 maps currently differ only by random weight initialization, which may produce correlated prototypes in 27-d space. Subsampling 80% of rows forces genuinely different data distributions per map, decorrelating the co-association matrices and giving the spectral reader a richer, less biased signal.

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

## run_python test subsampled vote_links on autocorr, one fold, timing

```python
import time, math
import numpy as np
from movement_lab import (load, standardize, train_map, dist, links, top_vectors,
                          unit_rows, kmeans, GROUPS)

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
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
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr,-clip,clip), np.clip(Qte,-clip,clip)

def vote_links_sub(Ztr, Zte, seed, maps=30, size=8, passes=100, frac=0.8):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    n = len(Ztr)
    rng = np.random.default_rng(1000*seed + 4242)
    for i in range(maps):
        sub = rng.choice(n, size=int(round(frac*n)), replace=False)
        W = train_map(Ztr[sub], 1000*seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1),1e-12))[:,None] / d @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links_sub(Ztr, Zte, seed)

# quick single-fold check
import movement_lab as ml
X, y, child = load("autocorr")
folds = ml.folds(child, 1, 9)
te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time %.1fs" % (time.time()-t0), "groups:", sorted(set(gtr.tolist()))[:8], len(set(gtr.tolist())))
print("acc:", ml.hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 1.71 s
--- stdout ---
time 1.6s groups: [0, 1, 2, 3, 4, 5, 6] 7
acc: 0.9375

```

## run_python compare new vs best on autocorr, 5 seeds

```python
import numpy as np, time
import movement_lab as ml

exec(open("scripts/step01.py").read().split("# quick single-fold")[0])

# best method (from best.py)
exec(open("best.py").read())

t0=time.time()
r_new = ml.score(cluster, sets=("autocorr",), seeds=range(5))
print("new autocorr:", r_new, "%.0fs"%(time.time()-t0))

def cluster_best(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

r_best = ml.score(cluster_best, sets=("autocorr",), seeds=range(5))
print("best autocorr:", r_best)
```

```
script: scripts/step02.py
exit code: 0   time: 90.89 s
--- stdout ---
new autocorr: {'autocorr': 0.8986111111111111, 'mean': 0.8986111111111111} 44s
best autocorr: {'autocorr': 0.8986111111111111, 'mean': 0.8986111111111111}

```

## run_python proper comparison: new vs best on autocorr, 5 seeds

```python
import numpy as np, time
import movement_lab as ml

src = open("scripts/step01.py").read().split("# quick single-fold")[0]
ns = {}
exec(src, ns)
cluster_new = ns["cluster"]  # subsampled version
cluster_best = ns["best_cluster"] if "best_cluster" in ns else None

# define best explicitly
def cluster_best(Ztr, Zte, seed):
    Ztr, Zte = ns["_qnorm"](Ztr, Zte, 2.5)
    return ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

t0=time.time()
r_new = ml.score(cluster_new, sets=("autocorr",), seeds=range(5))
print("new autocorr:", r_new, "%.0fs"%(time.time()-t0))
r_best = ml.score(cluster_best, sets=("autocorr",), seeds=range(5))
print("best autocorr:", r_best)
```

```
script: scripts/step03.py
exit code: 0   time: 82.4 s
--- stdout ---
new autocorr: {'autocorr': 0.9050925925925926, 'mean': 0.9050925925925926} 37s
best autocorr: {'autocorr': 0.8986111111111111, 'mean': 0.8986111111111111}

```

## score Subsample 80% of training rows per map for prototype diversity; links from all rows. Full 5-set score.

```python
import math
import numpy as np
from movement_lab import (train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS)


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


def _vote_links_sub(Ztr, Zte, seed, maps=30, size=8, passes=100, frac=0.8):
    """30 robust maps; each trains on an 80% random subset of the training rows,
    but the co-association matrix is built from ALL training rows."""
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    n = len(Ztr)
    rng = np.random.default_rng(1000 * seed + 4242)
    for i in range(maps):
        sub = rng.choice(n, size=int(round(frac * n)), replace=False)
        W = train_map(Ztr[sub], 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return _vote_links_sub(Ztr, Zte, seed)
```

```
mean 0.8995, best so far 0.9009 on the same seeds: -0.0014 (standard error 0.0017; children better / worse: 12 / 16)
  rqa       0.6539  (+0.0000)
  autocorr  0.8970  (-0.0023)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9699  (-0.0035)
time 22.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the current best method (qnorm clip 2.5 + 30 short robust 8x8 maps, links reader, spectral clustering) with the ONE change of the idea — each map trains on a random 80% subset of the 432 training rows, while the co-association matrix is built from all rows (best/second-best nodes found by distance to the trained prototypes). All other parameters identical (size=8, passes=100, maps=30).

Scores: my own 5-seed autocorr check showed +0.0065, but the fixed scorer on all five sets gave mean 0.8995 vs best 0.9009 (diff -0.0014, SE 0.0017): neutral, slightly negative, not significant. Per set: rqa/mix unchanged, autocorr -0.0023, spectr -0.0012, tsfresh -0.0035.

Most likely reason: the maps were already diverse enough — train_map draws its training sequence randomly (passes x n draws with a per-map seed), so each map already sees a different effective sample order and gets different prototypes; additionally the reader averages over 30 maps and spectral clustering of the co-association matrix is robust to small per-map perturbations. Removing 20% of rows per map slightly weakens each individual map's link statistics (fewer counts per node pair, noisier Q normalization) without adding real diversity, so the net effect is a wash. The subsampling idea does not improve the method.
