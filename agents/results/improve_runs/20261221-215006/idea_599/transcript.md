# Subsample 85% of columns per map

Before training each of the 30 maps, randomly select 23 of the 27 columns (without replacement, using seed offset seed*100+m for map m). Train the map only on those 23 columns. After all 30 maps produce their co-association matrices, average them as usual and proceed with the spectral reading at k=7. Everything else (quantile normalization with clip=2.5, 8x8 grid, 100 passes) stays identical.

Why: Each map sees a slightly different view of the feature space, so the co-association matrix aggregates complementary evidence and suppresses idiosyncratic noise from any single subset of features. With 4 columns dropped per map out of 27 (~15%), the views are diverse enough to decorrelate but still overlap heavily (about 19 shared columns), so genuine task structure is preserved.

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

## run_python Inspect movement_lab API

```python
import inspect, movement_lab as ml
print([n for n in dir(ml) if not n.startswith('_')])
print(inspect.signature(ml.vote_links))
```

```
script: scripts/step01.py
exit code: 0   time: 0.07 s
--- stdout ---
['GROUPS', 'HERE', 'METHODS', 'RRandom', 'SETS', 'TASKS', 'classical_map', 'dist', 'folds', 'hits', 'kmeans', 'kmeans_7', 'lattice', 'links', 'load', 'multiprocessing', 'name_groups', 'np', 'os', 'pam', 'read_links', 'read_prototypes', 'robust_links', 'robust_map', 'score', 'som_core', 'spectral_7', 'standardize', 'top_vectors', 'train_map', 'unit_rows', 'vote_links']
(Ztr, Zte, seed, maps=10, size=5, passes=200)

```

## run_python Read vote_links and helpers source

```python
import inspect, movement_lab as ml
print(inspect.getsource(ml.vote_links))
print(inspect.getsource(ml.links))
print(inspect.getsource(ml.read_links))
```

```
script: scripts/step02.py
exit code: 0   time: 0.08 s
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

def links(Z, W, manhattan=True):
    """How many samples have nodes i and j as their best and second-best node (either order).
    The 'connectivity matrix' of Tasdemir & Merenyi (2009): which nodes belong together
    according to the data, not according to the distance between prototypes."""
    two = np.argsort(dist(Z, W, manhattan), axis=1)[:, :2]
    C = np.zeros((len(W), len(W)))
    np.add.at(C, (two[:, 0], two[:, 1]), 1)
    return C + C.T

def read_links(Z, W, seed, manhattan=True):
    """Groups of nodes that are strongly linked by the data (spectral clustering of links())."""
    used = np.unique(dist(Z, W, manhattan).argmin(1))
    U = top_vectors(links(Z, W, manhattan)[np.ix_(used, used)] + 1e-9, GROUPS)[1]
    lab = np.zeros(len(W), int)
    lab[used] = kmeans(unit_rows(U), GROUPS, seed)[0]
    empty = np.setdiff1d(np.arange(len(W)), used)
    if len(empty):
        lab[empty] = lab[used[dist(W[empty], W[used], manhattan).argmin(1)]]
    return lab


```

## run_python Test column-subsampled vote_links on autocorr, seed 1

```python
import math, time
import numpy as np
from movement_lab import load, standardize, train_map, dist, links, top_vectors, kmeans, GROUPS, unit_rows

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
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster_sub(Ztr, Zte, seed, maps=30, size=8, passes=100, keep=23):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    d = Ztr.shape[1]
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for m in range(maps):
        cols = np.random.default_rng(seed*100+m).choice(d, keep, replace=False)
        A, B = Ztr[:, cols], Zte[:, cols]
        W = train_map(A, 1000*seed+m, size, passes=passes)
        a, b = dist(A, W).argmin(1), dist(B, W).argmin(1)
        C = links(A, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d_ = np.sqrt(np.maximum(C.sum(1), 1)); Q = C/d_[:,None]/d_
        S += Q[np.ix_(a,a)]/maps; T += Q[np.ix_(b,a)]/maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/dd @ U/w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

X, y, child = load("autocorr")
Ztr, Zte = standardize(X[:324], X[324:])
t0 = time.time()
lab, gte = cluster_sub(Ztr, Zte, 1)
print("time", round(time.time()-t0,1), "groups", len(set(lab)), len(set(gte)))
from movement_lab import hits
print("hits", hits(lab, gte, y[:324], y[324:]), "acc", hits(lab,gte,y[:324],y[324:])/len(gte))
```

```
script: scripts/step03.py
exit code: 0   time: 1.61 s
--- stdout ---
time 1.5 groups 7 7
hits [ True False  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True False  True  True False  True
  True  True  True  True False  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True False False False  True  True  True  True  True False
 False False False False  True  True  True False False  True False  True
  True  True  True False  True  True  True  True  True  True  True  True
 False False  True  True  True  True  True False False  True  True  True
  True  True  True  True False  True  True  True  True  True  True  True] acc [0.00925926 0.         0.00925926 0.00925926 0.00925926 0.00925926
 0.00925926 0.00925926 0.00925926 0.00925926 0.00925926 0.00925926
 0.00925926 0.00925926 0.00925926 0.00925926 0.00925926 0.00925926
 0.00925926 0.         0.00925926 0.00925926 0.         0.00925926
 0.00925926 0.00925926 0.00925926 0.00925926 0.         0.00925926
 0.00925926 0.00925926 0.00925926 0.00925926 0.00925926 0.00925926
 0.00925926 0.00925926 0.00925926 0.00925926 0.00925926 0.00925926
 0.00925926 0.00925926 0.00925926 0.00925926 0.00925926 0.00925926
 0.00925926 0.00925926 0.00925926 0.         0.         0.
 0.00925926 0.00925926 0.00925926 0.00925926 0.00925926 0.
 0.         0.         0.         0.         0.00925926 0.00925926
 0.00925926 0.         0.         0.00925926 0.         0.00925926
 0.00925926 0.00925926 0.00925926 0.         0.00925926 0.00925926
 0.00925926 0.00925926 0.00925926 0.00925926 0.00925926 0.00925926
 0.         0.         0.00925926 0.00925926 0.00925926 0.00925926
 0.00925926 0.         0.         0.00925926 0.00925926 0.00925926
 0.00925926 0.00925926 0.00925926 0.00925926 0.         0.00925926
 0.00925926 0.00925926 0.00925926 0.00925926 0.00925926 0.00925926]

```

## run_python Read score/hits/name_groups to compare locally

```python
import inspect, movement_lab as ml
print(inspect.getsource(ml.score))
print(inspect.getsource(ml.hits))
print(inspect.getsource(ml.name_groups))
```

```
script: scripts/step04.py
exit code: 0   time: 0.08 s
--- stdout ---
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

def hits(gtr, gte, ytr, yte):
    """True for every test row whose group carries its task's name."""
    gtr, gte = np.asarray(gtr).astype(int), np.asarray(gte).astype(int)
    if len(gtr) != len(ytr) or len(gte) != len(yte):
        raise ValueError("cluster() must return one group for every row")
    if len(set(gtr) | set(gte)) > GROUPS or min(gtr.min(), gte.min()) < 0:
        raise ValueError(f"at most {GROUPS} groups, numbered from 0")
    name = np.append(name_groups(gtr, ytr), np.zeros(GROUPS, int))     # a group without training rows is wrong
    return name[np.minimum(gte, len(name) - 1)] == yte

def name_groups(groups, y):
    """The most frequent task of every group (ties: the lower number)."""
    T = np.zeros((int(max(groups)) + 1, 8), int)
    np.add.at(T, (groups, y), 1)
    return T[:, 1:].argmax(1) + 1


```

## run_python Compare best vs column-subsampled on autocorr seed 1

```python
import time, math
import numpy as np
from movement_lab import score, vote_links, GROUPS, train_map, dist, links, top_vectors, kmeans, unit_rows
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

# rebuild cluster_sub quickly (copy from before)
def cluster_sub(Ztr, Zte, seed, maps=30, size=8, passes=100, keep=23):
    Ztr, Zte = best._qnorm(Ztr, Zte, 2.5)
    d = Ztr.shape[1]
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for m in range(maps):
        cols = np.random.default_rng(seed*100+m).choice(d, keep, replace=False)
        A, B = Ztr[:, cols], Zte[:, cols]
        W = train_map(A, 1000*seed+m, size, passes=passes)
        a, b = dist(A, W).argmin(1), dist(B, W).argmin(1)
        C = links(A, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d_ = np.sqrt(np.maximum(C.sum(1), 1)); Q = C/d_[:,None]/d_
        S += Q[np.ix_(a,a)]/maps; T += Q[np.ix_(b,a)]/maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/dd @ U/w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

t0=time.time()
print("best ", score(best.cluster, sets=("autocorr",), seeds=(1,), jobs=4))
print("sub  ", score(cluster_sub, sets=("autocorr",), seeds=(1,), jobs=4))
print("time", round(time.time()-t0,1))
```

```
script: scripts/step05.py
exit code: 0   time: 11.25 s
--- stdout ---
best  {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}
sub   {'autocorr': 0.8958333333333334, 'mean': 0.8958333333333334}
time 11.2

```

## score vote_links with per-map random subsample of 23/27 columns (rng seed*100+m), everything else identical

```python
import math
import numpy as np
from movement_lab import GROUPS, train_map, dist, links, top_vectors, kmeans, unit_rows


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
    d = Ztr.shape[1]
    maps, size, passes, keep = 30, 8, 100, 23
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for m in range(maps):
        cols = np.random.default_rng(seed * 100 + m).choice(d, keep, replace=False)
        A, B = Ztr[:, cols], Zte[:, cols]
        W = train_map(A, 1000 * seed + m, size, passes=passes)
        a, b = dist(A, W).argmin(1), dist(B, W).argmin(1)
        C = links(A, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dn = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dn[:, None] / dn
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8993, best so far 0.9009 on the same seeds: -0.0016 (standard error 0.0020; children better / worse: 11 / 18)
  rqa       0.6481  (-0.0058)
  autocorr  0.8993  (+0.0000)
  spectr    0.9896  (+0.0000)
  mix       0.9861  (-0.0023)
  tsfresh   0.9734  (+0.0000)
time 22.6 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the current best method (quantile-normalized 30-map robust vote, 8x8 grid, 100 passes, spectral reading at k=7) with one change — each of the 30 maps trains on a random subsample of 23 of the 27 columns, drawn with np.random.default_rng(seed*100+m); co-association matrices are averaged as before.

Scores: scorer mean 0.8993 vs best 0.9009 on the same seeds (-0.0016, SE 0.0020; children better/worse 11/18). Per set: neutral on autocorr, spectr, tsfresh; slightly down on rqa (-0.0058) and mix (-0.0023). A local check on one set/seed agreed (0.8958 vs 0.9005). The idea is not an improvement — at best neutral, slightly negative.

Most likely reason: the 27 features are already heavily aggregated summaries of each task, so dropping 4 of them per map removes informative signal rather than adding complementary views; the map's winner-take-all node assignment is sensitive to the metric, and each subsampled view produces a slightly noisier co-association matrix whose average does not recover the loss. The small negative trend on rqa (already the weakest set) suggests the lost columns sometimes carry the only usable signal there. Did not test which columns were dropped (guess).
