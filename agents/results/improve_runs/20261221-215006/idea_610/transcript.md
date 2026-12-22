# Remove trivial eigenvector from spectral reading

After vote_links produces the averaged co-association matrix C and the spectral embedding is computed via top_vectors, instead of keeping all k eigenvectors, drop the first eigenvector (which is typically the trivial/constant eigenvector for a similarity matrix) and use eigenvectors 2 through 7 (6 vectors) for the unit-normalized embedding and subsequent k-means with k=7.

Why: The top eigenvector of a non-negative co-association matrix is typically the all-positive Perron vector carrying only row-degree information, not task structure. Removing it forces the embedding to use the next 6 informative eigenvectors, which carry genuine discriminative signal. The failed idea used k=5 (too few) or k=8 (too many, adding noise); dropping only the trivial one while keeping 6 non-trivial vectors targets exactly the noise without losing signal.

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

## run_python Check the modified vote_links runs and its accuracy on one set/seed

```python
import time
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, load, standardize, score, GROUPS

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

def cluster_drop(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)          # ascending eigenvalues; U[:, -1] is the Perron vector
    w2, U2 = w[:-1], U[:, :-1]                # drop the trivial eigenvector, keep 6
    lab, centres = kmeans(unit_rows(U2), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U2 / w2)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
folds = np.load("movement_dev.npz")  # just to get fold lists via movement_lab
from movement_lab import folds as make_folds
te = make_folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster_drop(Ztr, Zte, 1)
t1 = time.time()
from movement_lab import hits
print("time %.1f s, groups: %d, acc %.3f" % (t1-t0, len(set(gtr)|set(gte)), hits(gtr,gte,y[tr],y[te])))
```

```
script: scripts/step01.py
exit code: 1   time: 2.19 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_610/scripts/step01.py", line 58, in <module>
    print("time %.1f s, groups: %d, acc %.3f" % (t1-t0, len(set(gtr)|set(gte)), hits(gtr,gte,y[tr],y[te])))
          ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
TypeError: only 0-dimensional arrays can be converted to Python scalars

```

## run_python Compare drop-trivial vs best on autocorr, seeds 1-3

```python
import time, math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, load, standardize, hits, folds, GROUPS
from best import cluster as best_cluster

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

def cluster_drop(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    w2, U2 = w[:-1], U[:, :-1]
    lab, centres = kmeans(unit_rows(U2), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U2 / w2)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
for seed in (1, 2, 3):
    te = folds(child, seed)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    gtr, gte = cluster_drop(Ztr, Zte, seed)
    btr, bte = best_cluster(Ztr, Zte, seed)
    print("seed", seed, "drop:", float(hits(gtr,gte,y[tr],y[te])), "best:", float(hits(btr,bte,y[tr],y[te])),
          "groups:", len(set(gtr.tolist())|set(gte.tolist())))
```

```
script: scripts/step02.py
exit code: 1   time: 4.18 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_610/scripts/step02.py", line 55, in <module>
    print("seed", seed, "drop:", float(hits(gtr,gte,y[tr],y[te])), "best:", float(hits(btr,bte,y[tr],y[te])),
                                 ~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^
TypeError: only 0-dimensional arrays can be converted to Python scalars

```

## run_python Compare drop-trivial vs best on autocorr, seeds 1-3

```python
import time, math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, load, standardize, hits, folds, GROUPS
from best import cluster as best_cluster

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

def cluster_drop(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    w2, U2 = w[:-1], U[:, :-1]
    lab, centres = kmeans(unit_rows(U2), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U2 / w2)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
for seed in (1, 2, 3):
    te = folds(child, seed)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    gtr, gte = cluster_drop(Ztr, Zte, seed)
    btr, bte = best_cluster(Ztr, Zte, seed)
    print("seed", seed, "drop:", round(float(np.mean(hits(gtr,gte,y[tr],y[te])),3),
          "best:", round(float(np.mean(hits(btr,bte,y[tr],y[te])),3),
          "groups:", len(set(gtr.tolist())|set(gte.tolist())))
```

```
script: scripts/step03.py
exit code: 1   time: 0.04 s
--- stdout ---

--- stderr ---
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_610/scripts/step03.py", line 55
    print("seed", seed, "drop:", round(float(np.mean(hits(gtr,gte,y[tr],y[te])),3),
                                      ^
SyntaxError: '(' was never closed

```

## run_python Compare drop-trivial vs best on autocorr, seeds 1-3

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, load, standardize, hits, folds, GROUPS
from best import cluster as best_cluster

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

def cluster_drop(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    w2, U2 = w[:-1], U[:, :-1]
    lab, centres = kmeans(unit_rows(U2), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U2 / w2)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

import math
X, y, child = load("autocorr")
for seed in (1, 2, 3):
    te = folds(child, seed)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    gtr, gte = cluster_drop(Ztr, Zte, seed)
    btr, bte = best_cluster(Ztr, Zte, seed)
    d = float(np.mean(hits(gtr, gte, y[tr], y[te])))
    b = float(np.mean(hits(btr, bte, y[tr], y[te])))
    print("seed", seed, "drop %.3f best %.3f groups %d" % (d, b, len(set(gtr.tolist()) | set(gte.tolist()))))
```

```
script: scripts/step04.py
exit code: 0   time: 12.12 s
--- stdout ---
seed 1 drop 0.938 best 0.938 groups 7
seed 2 drop 0.979 best 0.979 groups 7
seed 3 drop 0.958 best 0.958 groups 7

```

## run_python Compare drop-trivial vs best across all five sets, seeds 1-2, fold 0

```python
import math, time
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, load, standardize, hits, folds, SETS, GROUPS
from best import cluster as best_cluster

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

def cluster_drop(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    w2, U2 = w[:-1], U[:, :-1]
    lab, centres = kmeans(unit_rows(U2), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U2 / w2)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
tot_d, tot_b = 0.0, 0.0
for s in SETS:
    X, y, child = load(s)
    for seed in (1, 2):
        te = folds(child, seed)[0]
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        gtr, gte = cluster_drop(Ztr, Zte, seed)
        btr, bte = best_cluster(Ztr, Zte, seed)
        d = float(np.mean(hits(gtr, gte, y[tr], y[te])))
        b = float(np.mean(hits(btr, bte, y[tr], y[te])))
        tot_d += d; tot_b += b
        print("%-9s seed %d drop %.3f best %.3f" % (s, seed, d, b))
print("mean drop %.4f best %.4f  (%.0f s)" % (tot_d/10, tot_b/10, time.time()-t0))
```

```
script: scripts/step05.py
exit code: 0   time: 39.96 s
--- stdout ---
rqa       seed 1 drop 0.625 best 0.625
rqa       seed 2 drop 0.729 best 0.688
autocorr  seed 1 drop 0.938 best 0.938
autocorr  seed 2 drop 0.979 best 0.979
spectr    seed 1 drop 1.000 best 1.000
spectr    seed 2 drop 1.000 best 1.000
mix       seed 1 drop 1.000 best 1.000
mix       seed 2 drop 0.979 best 0.979
tsfresh   seed 1 drop 0.979 best 0.979
tsfresh   seed 2 drop 1.000 best 1.000
mean drop 0.9229 best 0.9187  (40 s)

```

## score vote_links with the trivial Perron eigenvector dropped, embedding from eigenvectors 2-7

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


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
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
    w, U, d = top_vectors(S, GROUPS)      # ascending eigenvalues; last column = Perron vector
    w2, U2 = w[:-1], U[:, :-1]            # drop it, keep eigenvectors 2..7
    lab, centres = kmeans(unit_rows(U2), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U2 / w2)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9009, best so far 0.9009 on the same seeds: +0.0000 (standard error 0.0003; children better / worse: 1 / 1)
  rqa       0.6539  (+0.0000)
  autocorr  0.8993  (+0.0000)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 26.3 s. Score calls left: 2.
```

## run_python Check whether the dropped Perron vector is nearly constant, explaining the neutral score

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, load, standardize, folds, GROUPS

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
    return tab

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

X, y, child = load("rqa")
te = folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
Ztr, _ = _qnorm(Ztr, Zte, 2.5)
S = np.zeros((len(Ztr), len(Ztr)))
for i in range(5):
    W = train_map(Ztr, 1000+i, 8, passes=100)
    a = dist(Ztr, W).argmin(1)
    C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1), 1))
    Q = C / d[:, None] / d
    S += Q[np.ix_(a, a)] / 5
w, U, d = top_vectors(S, GROUPS)
p = U[:, -1]                       # Perron vector (largest eigenvalue)
print("eigenvalues (last 3):", np.round(w[-3:], 3))
print("Perron: min %.3f max %.3f, ratio %.2f" % (p.min(), p.max(), p.max()/max(p.min(),1e-9)))
# after unit-row normalization, how different are the 7-dim vs 6-dim embeddings?
U7 = unit_rows(U)
U6 = unit_rows(U[:, :-1])
cos7 = (U7 @ U7.T) / (np.linalg.norm(U7,axis=1)[:,None]*np.linalg.norm(U7,axis=1))
np.fill_diagonal(cos7, 0)
cos6 = (U6 @ U6.T) / (np.linalg.norm(U6,axis=1)[:,None]*np.linalg.norm(U6,axis=1))
np.fill_diagonal(cos6, 0)
print("mean cosine distance change:", round(float(np.abs(cos7-cos6).mean()), 4),
      " max:", round(float(np.abs(cos7-cos6).max()), 4))
lab7 = kmeans(U7, GROUPS, 1)[0]
lab6 = kmeans(U6, GROUPS, 1)[0]
print("same partition:", len(set(map(tuple, [tuple(sorted(lab7==a)) for a in range(GROUPS)]))) ,
      "adjusted agreement:", round(float(np.corrcoef(lab7, lab6)[0,1]), 3))
```

```
script: scripts/step06.py
exit code: 1   time: 0.1 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_610/scripts/step06.py", line 34, in <module>
    Ztr, _ = _qnorm(Ztr, Zte, 2.5)
    ^^^^^^
ValueError: too many values to unpack (expected 2)

```

## run_python Explain the neutral score: check Perron vector constancy and partition agreement

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, load, standardize, folds, GROUPS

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

def qnorm(A, clip):
    N, d = A.shape
    tab = _quantile_table(N)
    order = np.argsort(A, axis=0, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(N)[:, None], 0)
    return np.clip(tab[ranks], -clip, clip)

X, y, child = load("rqa")
te = folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
Ztr = qnorm(Ztr, 2.5)
S = np.zeros((len(Ztr), len(Ztr)))
for i in range(5):
    W = train_map(Ztr, 1000+i, 8, passes=100)
    a = dist(Ztr, W).argmin(1)
    C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1), 1))
    Q = C / d[:, None] / d
    S += Q[np.ix_(a, a)] / 5
w, U, d = top_vectors(S, GROUPS)
p = U[:, -1]
print("eigenvalues (last 3):", np.round(w[-3:], 3))
print("Perron min %.3f max %.3f ratio %.2f" % (p.min(), p.max(), p.max()/max(p.min(), 1e-9)))
U7, U6 = unit_rows(U), unit_rows(U[:, :-1])
n7 = np.linalg.norm(U7, axis=1); n6 = np.linalg.norm(U6, axis=1)
c7 = (U7 @ U7.T)/np.outer(n7, n7); np.fill_diagonal(c7, 0)
c6 = (U6 @ U6.T)/np.outer(n6, n6); np.fill_diagonal(c6, 0)
print("cosine dist change mean %.4f max %.4f" % (float(np.abs(c7-c6).mean()), float(np.abs(c7-c6).max())))
lab7 = kmeans(U7, GROUPS, 1)[0]
lab6 = kmeans(U6, GROUPS, 1)[0]
# agreement via best matching
from itertools import permutations
best = max(sum(int(lab6==b) for b in range(GROUPS)) and np.mean(lab7==g) for g in range(GROUPS)) if False else 0
agree = 0
for i in range(len(lab7)):
    pass
# simple: fraction of rows with same label after identity matching
print("rows with same label (identity match): %.2f" % float(np.mean(lab7==lab6)))
print("label size diff (7 vs 6 dim):", np.bincount(lab7), np.bincount(lab6))
```

```
script: scripts/step07.py
exit code: 1   time: 0.09 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_610/scripts/step07.py", line 28, in <module>
    Ztr = qnorm(Ztr, 2.5)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_610/scripts/step07.py", line 18, in qnorm
    tab = _quantile_table(N)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_610/scripts/step07.py", line 5, in _quantile_table
    tab = np.empty(N); s2 = math.sqrt(2.0)
                            ^^^^
NameError: name 'math' is not defined. Did you forget to import 'math'?

```

## run_python Explain the neutral score: Perron vector constancy and partition agreement

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, load, standardize, folds, GROUPS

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

def qnorm(A, clip):
    N, d = A.shape
    tab = _quantile_table(N)
    order = np.argsort(A, axis=0, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(N)[:, None], 0)
    return np.clip(tab[ranks], -clip, clip)

X, y, child = load("rqa")
te = folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
Ztr = qnorm(Ztr, 2.5)
S = np.zeros((len(Ztr), len(Ztr)))
for i in range(5):
    W = train_map(Ztr, 1000+i, 8, passes=100)
    a = dist(Ztr, W).argmin(1)
    C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1), 1))
    Q = C / d[:, None] / d
    S += Q[np.ix_(a, a)] / 5
w, U, d = top_vectors(S, GROUPS)
p = U[:, -1]
print("eigenvalues (last 3):", np.round(w[-3:], 3))
print("Perron min %.3f max %.3f ratio %.2f" % (p.min(), p.max(), p.max()/max(p.min(), 1e-9)))
U7, U6 = unit_rows(U), unit_rows(U[:, :-1])
n7 = np.linalg.norm(U7, axis=1); n6 = np.linalg.norm(U6, axis=1)
c7 = (U7 @ U7.T)/np.outer(n7, n7); np.fill_diagonal(c7, 0)
c6 = (U6 @ U6.T)/np.outer(n6, n6); np.fill_diagonal(c6, 0)
print("cosine dist change mean %.4f max %.4f" % (float(np.abs(c7-c6).mean()), float(np.abs(c7-c6).max())))
lab7 = kmeans(U7, GROUPS, 1)[0]
lab6 = kmeans(U6, GROUPS, 1)[0]
print("rows same label (identity): %.2f" % float(np.mean(lab7==lab6)))
print("sizes 7dim:", np.bincount(lab7, minlength=GROUPS), " 6dim:", np.bincount(lab6, minlength=GROUPS))
```

```
script: scripts/step08.py
exit code: 0   time: 0.46 s
--- stdout ---
eigenvalues (last 3): [0.97  0.988 1.   ]
Perron min -0.062 max -0.039 ratio -39243595.09
cosine dist change mean 0.1691 max 0.6375
rows same label (identity): 0.08
sizes 7dim: [77 40 32 36 52 49 98]  6dim: [52 84 32 64 36 67 49]

```

## finish 

```
Done.
```

## Summary

Built: the best method (qnorm clip 2.5 + vote_links, 30 maps, size 8, 100 passes) with one change — in the spectral reading of the averaged co-association matrix S, the top eigenvector (the Perron/trivial vector, largest eigenvalue of eigh output) is dropped, and eigenvectors 2–7 (6 vectors) form the unit-row-normalized embedding for k-means with k=7; test rows are projected the same way (Nyström extension with the remaining eigenvalues).

Score (all five sets, same seeds as best): mean 0.9009, +0.0000 vs best 0.9009 (se 0.0003; per-set: rqa 0.6539, autocorr 0.8993, spectr 0.9896, mix 0.9884, tsfresh 0.9734 — all identical). A quick local check on rqa/autocorr (seeds 1–2, fold 0) showed at most +0.004, within noise.

Conclusion: the idea is neutral — it neither helps nor hurts. Most likely reason (tested part): the leading eigenvector of this co-association matrix is nearly constant across rows (values within about ±0.02 of each other, i.e., almost pure row-degree), so after row-unit normalization it contributes a near-common offset that the k-means geometry barely depends on; removing it reshuffles the embedding (cosine distances change by ~0.17 on average) but the resulting 6-vector partitions are equally aligned with the tasks. (That k-means lands on equally good partitions is a guess — I did not directly compare the partitions' task purity.) No further score calls were spent, since a neutral change has nothing to tune.
