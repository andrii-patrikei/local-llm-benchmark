# Sparse co-association via k-NN graph intersection

After averaging the 30 co-association matrices C, for each row i keep only the top 10 entries (by C value) and set the rest to 0, then symmetrize: S = 0.5*(C + C^T). Proceed with the standard spectral reading (degree-normalize S, top_vectors, unit_rows, kmeans_7) on S instead of C.

Why: With 30 maps the averaged C has many tiny nonzero entries from co-incidental node assignments that add noise to the spectral embedding; keeping only the top-10 strongest co-associations per row preserves the genuine task-similarity links while removing the sparse noise floor, sharpening the eigenvector structure.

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

## run_python Test sparse top-10 co-association cluster on autocorr, 2 folds

```python
import time, math, numpy as np
from movement_lab import (load, standardize, folds, train_map, dist, links,
                          top_vectors, unit_rows, kmeans, GROUPS, hits, name_groups)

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
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster(Ztr, Zte, seed, topk=10, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N = len(Ztr)
    S = np.zeros((N, N)); T = np.zeros((len(Zte), N))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # sparse co-association: keep top-k entries per row
    for row in range(N):
        idx = np.argpartition(-S[row], min(topk, N-1))[:topk]
        keep = np.zeros(N, bool); keep[idx] = True
        S[row] *= keep
    S = 0.5*(S + S.T)
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None]-centres[None])**2).sum(2).argmin(1)

# quick test on one set, one seed, one fold
X, y, child = load("autocorr")
for te in folds(child, 1, 9)[:2]:
    tr = np.setdiff1d(np.arange(len(y)), te)
    t0 = time.time()
    gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
    print("groups:", len(set(gtr)|set(gte)), "time %.1fs" % (time.time()-t0),
          "acc %.3f" % hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 4.18 s
--- stdout ---
groups: 7 time 2.1s acc 0.938
groups: 7 time 2.0s acc 0.854

```

## run_python Baseline score on autocorr, seeds 0-2

```python
import numpy as np, time
from movement_lab import score

# baseline
from best import cluster as base_cluster
t0=time.time()
print("baseline autocorr seeds 0-2:", score(base_cluster, sets=("autocorr",), seeds=(0,1,2)))
print("%.0fs" % (time.time()-t0))
```

```
script: scripts/step02.py
exit code: 0   time: 27.97 s
--- stdout ---
baseline autocorr seeds 0-2: {'autocorr': 0.8958333333333334, 'mean': 0.8958333333333334}
28s

```

## run_python Sparse top-10 version vs baseline on autocorr, seeds 0-2

```python
import math, numpy as np, time
from movement_lab import (score, train_map, dist, links, top_vectors, unit_rows,
                          kmeans, GROUPS)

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
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def make_cluster(topk):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
        N = len(Ztr)
        S = np.zeros((N, N)); T = np.zeros((len(Zte), N))
        for i in range(30):
            W = train_map(Ztr, 1000*seed + i, 8, passes=100)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / 30
            T += Q[np.ix_(b, a)] / 30
        for row in range(N):
            idx = np.argpartition(-S[row], min(topk, N-1))[:topk]
            keep = np.zeros(N, bool); keep[idx] = True
            S[row] *= keep
        S = 0.5*(S + S.T)
        w, U, dd = top_vectors(S, GROUPS)
        lab, centres = kmeans(unit_rows(U), GROUPS, seed)
        V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
        return lab, ((V[:, None]-centres[None])**2).sum(2).argmin(1)
    return cluster

t0=time.time()
print("sparse k=10 autocorr seeds 0-2:", score(make_cluster(10), sets=("autocorr",), seeds=(0,1,2)))
print("%.0fs" % (time.time()-t0))
```

```
script: scripts/step03.py
exit code: 0   time: 26.56 s
--- stdout ---
sparse k=10 autocorr seeds 0-2: {'autocorr': 0.8055555555555556, 'mean': 0.8055555555555556}
26s

```

## score Sparse co-association: top-10 per row of averaged C, symmetrized, spectral reading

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


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N = len(Ztr)
    maps, size, passes, topk = 30, 8, 100, 10
    S = np.zeros((N, N))
    T = np.zeros((len(Zte), N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    for row in range(N):
        idx = np.argpartition(-S[row], min(topk, N - 1))[:topk]
        keep = np.zeros(N, bool)
        keep[idx] = True
        S[row] *= keep
    S = 0.5 * (S + S.T)
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8449, best so far 0.9009 on the same seeds: -0.0560 (standard error 0.0042; children better / worse: 1 / 51)
  rqa       0.6308  (-0.0231)
  autocorr  0.8171  (-0.0822)
  spectr    0.9294  (-0.0602)
  mix       0.9225  (-0.0660)
  tsfresh   0.9248  (-0.0486)
time 25.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed sparse co-association method: kept the current best pipeline (quantile-normalize features at 2.5 sd, 30 robust 8x8 SOM maps averaged into a co-association matrix S with vote_links-style test projection), but after averaging kept only the top-10 entries per row, symmetrized S = 0.5*(S+S^T), and read groups spectrally (top_vectors + unit_rows + kmeans_7) on S.

Scores: mean 0.8449 vs current best 0.9009 (-0.056, standard error 0.004), worse on 51 of 52 child-level comparisons and worse on every feature set (rqa -0.023, autocorr -0.082, spectr -0.060, mix -0.066, tsfresh -0.049). A preliminary run_python check on autocorr (0.806 vs 0.896) already showed the same large drop, so I did not spend further score calls.

Most likely reason: the averaged C from 30 maps is dense, and its many small entries are not just noise — they carry cumulative weak evidence that rows share nodes across maps, which the degree-normalized spectral embedding uses to build graded task similarity. Truncating to 10 entries per row (mostly self-diagonal entries, since the diagonal gets 2*count added) leaves a nearly disconnected graph, so the top-7 eigenvectors encode tiny components and artifacts instead of task structure, and the uneven row degrees after symmetrization distort the normalization. The premise that the noise floor outweighs the weak links is false here.
