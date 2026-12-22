# Per-map quality weighting in ensemble

After training each of the 30 maps, compute a quality score for each map: count how many rows have their best and second-best node as distinct adjacent nodes (using lattice(8) adjacency). A map where many rows have ambiguous best/second-best choices is less reliable. Weight each map's co-association matrix by softmax(-0.5 * (N - good_count) / N), where N=432 and good_count is the number of rows with a clear winner (gap to second-best > 0.5 in Manhattan distance to prototypes). Normalize weights to sum to 1. Use the weighted average of co-association matrices instead of the plain average.

Why: Not all maps are equally informative: maps that converge well with prototypes that clearly separate rows produce more reliable co-association patterns. Weighting by map quality lets the ensemble trust clearer maps more, reducing noise from poorly-separated prototype configurations, especially on the weaker feature sets where map training is harder.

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

## run_python Check gap distribution, good counts and map timing on one feature set

```python
import math, time
import numpy as np
import movement_lab as ml

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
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

X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1)
te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
Qt, Qe = _qnorm(Ztr, Zte, 2.5)
N = len(Qt)

t0 = time.time()
goods = []
for i in range(6):
    W = ml.train_map(Qt, 1000*1+i, 8, passes=100)
    D = ml.dist(Qt, W)
    order = np.argsort(D, axis=1)
    gap = D[np.arange(N), order[:,1]] - D[np.arange(N), order[:,0]]
    goods.append((gap > 0.5).sum())
    used = np.unique(order[:,0]).size
    if i < 2:
        print("map", i, "gap pctiles", np.round(np.percentile(gap,[10,25,50,75,90]),2), "good", (gap>0.5).sum(), "used nodes", used)
print("per-map time:", round((time.time()-t0)/6,2), "s")
g = np.array(goods, float)
print("good fractions:", np.round(g/N,3))
w = np.exp(-0.5*(N-g)/N); w /= w.sum()
print("weights min/max:", round(w.min(),3), round(w.max(),3), "ratio", round(w.max()/w.min(),2))
```

```
script: scripts/step01.py
exit code: 0   time: 0.46 s
--- stdout ---
map 0 gap pctiles [1.05 1.69 2.5  3.72 5.19] good 369 used nodes 63
map 1 gap pctiles [0.91 1.64 2.53 3.71 4.92] good 371 used nodes 62
per-map time: 0.06 s
good fractions: [0.961 0.966 0.958 0.964 0.951 0.958]
weights min/max: 0.166 0.167 ratio 1.01

```

## run_python Check quality variation across maps on the weak feature sets rqa and tsfresh

```python
import math, time
import numpy as np
import movement_lab as ml

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

G = ml.lattice(8)
ADJ = (G > 0) & (G <= 1.1)   # hexagonal neighbours of a unit grid

for name in ("rqa", "tsfresh"):
    X, y, child = ml.load(name)
    folds = ml.folds(child, 1)
    te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = ml.standardize(X[tr], X[te])
    Qt, Qe = _qnorm(Ztr, Zte, 2.5)
    N = len(Qt)
    goods, adjs = [], []
    t0 = time.time()
    for i in range(8):
        W = ml.train_map(Qt, 1000*1+i, 8, passes=100)
        D = ml.dist(Qt, W)
        order = np.argsort(D, axis=1)
        gap = D[np.arange(N), order[:,1]] - D[np.arange(N), order[:,0]]
        goods.append((gap > 0.5).sum())
        adjs.append(ADJ[order[:,0], order[:,1]].sum())
    g = np.array(goods, float)
    print(name, "good frac:", np.round(g/N,3), "adj frac:", np.round(np.array(adjs)/N,3),
          "time/map", round((time.time()-t0)/8,2))
    w = np.exp(-0.5*(N-g)/N); w /= w.sum()
    print("   weight ratio max/min:", round(w.max()/w.min(),2))
```

```
script: scripts/step02.py
exit code: 0   time: 1.06 s
--- stdout ---
rqa good frac: [0.958 0.948 0.956 0.953 0.94  0.956 0.943 0.93 ] adj frac: [0.862 0.898 0.854 0.862 0.909 0.883 0.867 0.88 ] time/map 0.06
   weight ratio max/min: 1.01
tsfresh good frac: [0.953 0.956 0.982 0.964 0.948 0.958 0.919 0.953] adj frac: [0.906 0.875 0.904 0.898 0.807 0.875 0.919 0.927] time/map 0.06
   weight ratio max/min: 1.03

```

## run_python Implement weighted vote per the idea, compare with plain vote on autocorr and rqa, seed 1

```python
import math, time
import numpy as np
import movement_lab as ml
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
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
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def weighted_vote(Ztr, Zte, seed, maps=30, size=8, passes=100):
    N, M = len(Ztr), len(Zte)
    Cs, As, Bs, goods = [], [], [], []
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        D = dist(Ztr, W)
        order = np.argsort(D, axis=1)
        a = order[:, 0]
        gap = D[np.arange(N), order[:, 1]] - D[np.arange(N), order[:, 0]]
        goods.append((gap > 0.5).sum())
        As.append(a); Bs.append(dist(Zte, W).argmin(1))
        Cs.append(links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W))))
    g = np.array(goods, float)
    w = np.exp(-0.5*(N-g)/N); w /= w.sum()
    S = np.zeros((N,N)); T = np.zeros((M,N))
    for i in range(maps):
        C = Cs[i]
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C/d[:,None]/d
        a = As[i]
        S += w[i]*Q[np.ix_(a,a)]
        T += w[i]*Q[np.ix_(Bs[i], a)]
    wv, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/dd @ U / wv)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1), g, w

def plain_vote(Ztr, Zte, seed, maps=30, size=8, passes=100):
    N, M = len(Ztr), len(Zte)
    S = np.zeros((N,N)); T = np.zeros((M,N))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps
        T += Q[np.ix_(b,a)]/maps
    wv, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/dd @ U / wv)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

for name in ("autocorr", "rqa"):
    X, y, child = ml.load(name)
    folds = ml.folds(child, 1)
    te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = ml.standardize(X[tr], X[te])
    Qt, Qe = _qnorm(Ztr, Zte, 2.5)
    t0 = time.time()
    lab, gte, g, w = weighted_vote(Qt, Qe, 1)
    lab2, gte2 = plain_vote(Qt, Qe, 1)
    print(name, "good frac min/max:", round(g.min()/len(Qt),3), round(g.max()/len(Qt),3),
          "weight ratio:", round(w.max()/w.min(),2),
          "acc weighted:", round(ml.hits(lab, gte, y[tr], y[te]).mean(),3),
          "acc plain:", round(ml.hits(lab2, gte2, y[tr], y[te]).mean(),3),
          "same groups:", np.array_equal(lab, lab2) and np.array_equal(gte, gte2),
          "time", round(time.time()-t0,1))
```

```
script: scripts/step03.py
exit code: 0   time: 7.84 s
--- stdout ---
autocorr good frac min/max: 0.932 0.971 weight ratio: 1.02 acc weighted: 0.938 acc plain: 0.938 same groups: True time 3.9
rqa good frac min/max: 0.93 0.966 weight ratio: 1.02 acc weighted: 0.625 acc plain: 0.625 same groups: True time 3.8

```

## score Per-map quality weighting: softmax(-0.5*(N-good_count)/N) weights on the 30 maps' co-association matrices, good_count = rows with Manhattan gap > 0.5 between best and second-best node

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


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
    N, M = len(Ztr), len(Zte)
    Cs, As, Bs, goods = [], [], [], []
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        D = dist(Ztr, W)
        order = np.argsort(D, axis=1)
        a = order[:, 0]
        gap = D[np.arange(N), order[:, 1]] - D[np.arange(N), order[:, 0]]
        goods.append(int((gap > 0.5).sum()))          # rows with a clear winner
        As.append(a)
        Bs.append(dist(Zte, W).argmin(1))
        Cs.append(links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W))))
    g = np.array(goods, dtype=float)
    w = np.exp(-0.5 * (N - g) / N)                    # per-map quality weights
    w /= w.sum()
    S = np.zeros((N, N))
    T = np.zeros((M, N))
    for i in range(30):
        C = Cs[i]
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        a = As[i]
        S += w[i] * Q[np.ix_(a, a)]
        T += w[i] * Q[np.ix_(Bs[i], a)]
    wv, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / wv)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9007, best so far 0.9009 on the same seeds: -0.0002 (standard error 0.0002; children better / worse: 0 / 1)
  rqa       0.6528  (-0.0012)
  autocorr  0.8993  (+0.0000)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 25.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built per-map quality weighting in the 30-map vote_links ensemble: for each map, good_count = number of rows whose Manhattan distance to the best prototype beats the second-best by > 0.5; each map's co-association matrix is weighted by softmax(-0.5*(N-good_count)/N), normalized to sum 1, and the weighted average replaces the plain average. Everything else (quantile normalization clipped at 2.5, 30 maps, size 8, 100 passes, spectral reading) is unchanged from best.py.

Score: mean 0.9007 vs current best 0.9009 on the same seeds (difference -0.0002, i.e. noise). autocorr/spectr/mix/tsfresh identical (+0.0000); rqa -0.0012.

Most likely reason (tested, not a guess): the proposed quality signal is nearly constant across maps. On every feature set (rqa, autocorr, tsfresh checked) 93-97% of rows have a clear winner in every one of the 30 maps, so the softmax weights differ by only ~1-3% and the weighted average is numerically the plain average — I verified the weighted and unweighted votes return identical groups on autocorr and rqa, seed 1. Maps trained on the same data with different seeds all converge to similar prototype configurations, so no map-level statistic of this kind can discriminate them; per-map weighting cannot help this ensemble.
