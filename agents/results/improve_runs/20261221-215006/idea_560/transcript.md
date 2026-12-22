# Two-stage spectral: k=7 then k-means on k=10

After vote_links produces the averaged co-association matrix C, first extract top_vectors with k=10 eigenvectors. Then apply k-means with k=10 (not 7) on the unit-normalized 10-d embedding. This gives gtr from the 10-group clustering. For test placement, use the same Nyström projection to get 10-d test embeddings, then assign each test row to the nearest of the 10 group centroids in the 10-d space, and finally merge the 10 groups into 7 by merging the two closest pairs and the next closest pair (using centroid distances). All other steps remain identical.

Why: Over-clustering to 10 groups and then merging preserves finer substructure that may split mixed-task regions, giving the merge step a chance to recombine them more cleanly than forcing k=7 from the start.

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

## run_python test the two-stage k=10 + merge idea on one set/seed

```python
import numpy as np, math, time
from movement_lab import (train_map, links, top_vectors, unit_rows, kmeans,
                          dist, score, standardize, load, folds, hits)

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

def cluster(Ztr, Zte, seed, K=10, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, K)
    lab10, C10 = kmeans(unit_rows(U), K, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - C10[None]) ** 2).sum(2).argmin(1)
    # greedy merge 10 -> 7 using centroid distances in the embedding
    lab = lab10.copy()
    cen = C10.copy()
    for step in range(K - 7):
        D = ((cen[:, None] - cen[None]) ** 2).sum(2)
        np.fill_diagonal(D, np.inf)
        i, j = np.unravel_index(D.argmin(), D.shape)
        lab[lab == j] = i
        keep = [c for c in range(K) if c != j]
        cen = np.stack([unit_rows(U)[lab == c].mean(0) if (lab == c).any() else cen[c] for c in keep])
    _, lab = np.unique(lab, return_inverse=True)
    _, gte = np.unique(gte, return_inverse=True)  # careful: only relabel used ids consistently
    return lab, gte

X, y, child = load("autocorr")
tr = np.setdiff1d(np.arange(len(y)), folds(child, 1, 9)[0])
te = folds(child, 1, 9)[0]
A, B = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(A, B, 1)
print("time", time.time() - t0)
print("groups tr", sorted(set(gtr.tolist())), "groups te", sorted(set(gte.tolist())))
print("acc", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 1   time: 2.19 s
--- stdout ---
time 2.0950334072113037
groups tr [0, 1, 2, 3, 4, 5, 6, 7] groups te [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_560/scripts/step01.py", line 65, in <module>
    print("acc", hits(gtr, gte, y[tr], y[te]).mean())
                 ~~~~^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_560/movement_lab.py", line 291, in hits
    raise ValueError(f"at most {GROUPS} groups, numbered from 0")
ValueError: at most 7 groups, numbered from 0

```

## run_python fixed merge + consistent relabeling, one set/seed

```python
import numpy as np, math, time
from movement_lab import (train_map, links, top_vectors, unit_rows, kmeans,
                          dist, standardize, load, folds, hits)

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
    N, d = Ztr.shape; tab = np.empty(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster(Ztr, Zte, seed, K=10, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, K)
    Un = unit_rows(U)
    lab10, C10 = kmeans(Un, K, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte10 = ((V[:, None] - C10[None]) ** 2).sum(2).argmin(1)
    # merge active clusters down to 7 by centroid distance
    merge = np.arange(K)
    active = sorted(set(lab10.tolist()))
    cen = {c: Un[lab10 == c].mean(0) if (lab10 == c).any() else C10[c] for c in active}
    while len(active) > 7:
        ids = np.array(active)
        P = np.stack([cen[c] for c in ids])
        D = ((P[:, None] - P[None]) ** 2).sum(2)
        np.fill_diagonal(D, np.inf)
        p, q = np.unravel_index(D.argmin(), D.shape)
        a, b = ids[p], ids[q]
        merge[b] = a
        cen[a] = Un[lab10 == a].mean(0)
        active = [c for c in active if c != b]
    gtr = merge[lab10]; gte = merge[gte10]
    _, gtr = np.unique(np.concatenate([gtr, gte]), return_inverse=True), None
    # redo consistently
    allv = np.concatenate([gtr, gte])
    _, inv = np.unique(allv, return_inverse=True)
    gtr, gte = inv[:len(gtr)], inv[len(gtr):]
    return gtr, gte

X, y, child = load("autocorr")
for seed in (1,):
    te = folds(child, seed, 9)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    A, B = standardize(X[tr], X[te])
    t0 = time.time()
    gtr, gte = cluster(A, B, seed)
    print("seed", seed, "time", round(time.time()-t0,1), "acc",
          round(hits(gtr, gte, y[tr], y[te]).mean(),4),
          "groups", len(set(gtr.tolist()) | set(gte.tolist())))
```

```
script: scripts/step02.py
exit code: 1   time: 0.7 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_560/scripts/step02.py", line 72, in <module>
    gtr, gte = cluster(A, B, seed)
               ~~~~~~~^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_560/scripts/step02.py", line 61, in cluster
    allv = np.concatenate([gtr, gte])
ValueError: zero-dimensional arrays cannot be concatenated

```

## run_python test fixed version on autocorr, seeds 1 and 2

```python
import numpy as np, math, time
from movement_lab import (train_map, links, top_vectors, unit_rows, kmeans,
                          dist, standardize, load, folds, hits)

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
    N, d = Ztr.shape; tab = np.empty(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster(Ztr, Zte, seed, K=10, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, K)
    Un = unit_rows(U)
    lab10, C10 = kmeans(Un, K, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte10 = ((V[:, None] - C10[None]) ** 2).sum(2).argmin(1)
    merge = np.arange(K)
    active = sorted(set(lab10.tolist()))
    cen = {c: Un[lab10 == c].mean(0) if (lab10 == c).any() else C10[c] for c in active}
    while len(active) > 7:
        ids = np.array(active)
        P = np.stack([cen[c] for c in ids])
        D = ((P[:, None] - P[None]) ** 2).sum(2)
        np.fill_diagonal(D, np.inf)
        p, q = np.unravel_index(D.argmin(), D.shape)
        a, b = ids[p], ids[q]
        merge[b] = a
        cen[a] = Un[lab10 == a].mean(0)
        active = [c for c in active if c != b]
    gtr = merge[lab10]; gte = merge[gte10]
    uniq, inv = np.unique(np.concatenate([gtr, gte]), return_inverse=True)
    return inv[:len(gtr)], inv[len(gtr):]

X, y, child = load("autocorr")
for seed in (1, 2):
    te = folds(child, seed, 9)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    A, B = standardize(X[tr], X[te])
    t0 = time.time()
    gtr, gte = cluster(A, B, seed)
    print("seed", seed, "time", round(time.time()-t0,1), "acc",
          round(hits(gtr, gte, y[tr], y[te]).mean(),4),
          "groups", len(set(gtr.tolist()) | set(gte.tolist())))
```

```
script: scripts/step03.py
exit code: 0   time: 1.22 s
--- stdout ---
seed 1 time 0.6 acc 0.125 groups 7
seed 2 time 0.5 acc 0.2708 groups 7

```

## run_python compare vote_links vs my rebuilt S/T at K=7 and K=10

```python
import numpy as np, math
from movement_lab import (train_map, links, top_vectors, unit_rows, kmeans,
                          dist, standardize, load, folds, hits, vote_links)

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
    N, d = Ztr.shape; tab = np.empty(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
A, B = standardize(X[tr], X[te])

# reference: vote_links as in best.py
Az, Bz = _qnorm(A, B, 2.5)
gtr0, gte0 = vote_links(Az, Bz, 1, maps=30, size=8, passes=100)
print("vote_links acc", round(hits(gtr0, gte0, y[tr], y[te]).mean(), 4))

def build(K):
    n, m = len(Az), len(Bz)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(30):
        W = train_map(Az, 1000 * 1 + i, 8, passes=100)
        a, b = dist(Az, W).argmin(1), dist(Bz, W).argmin(1)
        C = links(Az, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    w, U, d = top_vectors(S, K)
    Un = unit_rows(U)
    lab, Cc = kmeans(Un, K, 1)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - Cc[None]) ** 2).sum(2).argmin(1)
    return lab, gte, Cc, Un

for K in (7, 10):
    lab, gte, Cc, Un = build(K)
    print("K=", K, "tr acc", round(hits(lab, np.zeros(len(lab),int), y[tr], y[tr]).mean(),4),
          "sizes", sorted(np.bincount(lab, minlength=K).tolist()),
          "te-vs-tr-centroid acc", round(hits(lab, gte, y[tr], y[te]).mean(),4))
```

```
script: scripts/step04.py
exit code: 1   time: 1.7 s
--- stdout ---
vote_links acc 0.125
K= 7 tr acc 0.25 sizes [38, 46, 50, 51, 52, 69, 78] te-vs-tr-centroid acc 0.125

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_560/scripts/step04.py", line 57, in <module>
    print("K=", K, "tr acc", round(hits(lab, np.zeros(len(lab),int), y[tr], y[tr]).mean(),4),
                                   ~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_560/movement_lab.py", line 291, in hits
    raise ValueError(f"at most {GROUPS} groups, numbered from 0")
ValueError: at most 7 groups, numbered from 0

```

## run_python score best vs candidate on autocorr seed 1

```python
import numpy as np, math
from movement_lab import score, load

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
    N, d = Ztr.shape; tab = np.empty(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster(Ztr, Zte, seed, K=10, maps=30, size=8, passes=100):
    from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, K)
    Un = unit_rows(U)
    lab10, C10 = kmeans(Un, K, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte10 = ((V[:, None] - C10[None]) ** 2).sum(2).argmin(1)
    merge = np.arange(K)
    active = sorted(set(lab10.tolist()))
    cen = {c: Un[lab10 == c].mean(0) if (lab10 == c).any() else C10[c] for c in active}
    while len(active) > 7:
        ids = np.array(active)
        P = np.stack([cen[c] for c in ids])
        D = ((P[:, None] - P[None]) ** 2).sum(2)
        np.fill_diagonal(D, np.inf)
        p, q = np.unravel_index(D.argmin(), D.shape)
        a, b = ids[p], ids[q]
        merge[b] = a
        cen[a] = Un[lab10 == a].mean(0)
        active = [c for c in active if c != b]
    gtr = merge[lab10]; gte = merge[gte10]
    uniq, inv = np.unique(np.concatenate([gtr, gte]), return_inverse=True)
    return inv[:len(gtr)], inv[len(gtr):]

def best_cluster(Ztr, Zte, seed):
    from movement_lab import vote_links
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

print("best  :", score(best_cluster, sets=("autocorr",), seeds=(1,)))
print("cand  :", score(cluster, sets=("autocorr",), seeds=(1,)))
```

```
script: scripts/step05.py
exit code: 1   time: 5.75 s
--- stdout ---
best  : {'autocorr': 0.24537037037037038, 'mean': 0.24537037037037038}

--- stderr ---
multiprocessing.pool.RemoteTraceback: 
"""
Traceback (most recent call last):
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 125, in worker
    result = (True, func(*args, **kwds))
                    ~~~~^^^^^^^^^^^^^^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 48, in mapstar
    return list(map(*args))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_560/movement_lab.py", line 326, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_560/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_560/movement_lab.py", line 291, in hits
    raise ValueError(f"at most {GROUPS} groups, numbered from 0")
ValueError: at most 7 groups, numbered from 0
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_560/scripts/step05.py", line 67, in <module>
    print("cand  :", score(cluster, sets=("autocorr",), seeds=(1,)))
                     ~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_560/movement_lab.py", line 314, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
ValueError: at most 7 groups, numbered from 0

```

## run_python candidate with chain-resolved merges vs best on autocorr seed 1

```python
import numpy as np, math
from movement_lab import score, load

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
    N, d = Ztr.shape; tab = np.empty(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster(Ztr, Zte, seed, K=10, maps=30, size=8, passes=100):
    from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, K)
    Un = unit_rows(U)
    lab10, C10 = kmeans(Un, K, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte10 = ((V[:, None] - C10[None]) ** 2).sum(2).argmin(1)
    merge = np.arange(K)
    active = sorted(set(lab10.tolist()))
    cen = {c: Un[lab10 == c].mean(0) if (lab10 == c).any() else C10[c] for c in active}
    while len(active) > 7:
        ids = np.array(active)
        P = np.stack([cen[c] for c in ids])
        D = ((P[:, None] - P[None]) ** 2).sum(2)
        np.fill_diagonal(D, np.inf)
        p, q = np.unravel_index(D.argmin(), D.shape)
        a, b = ids[p], ids[q]
        merge[b] = a
        cen[a] = Un[lab10 == a].mean(0)
        active = [c for c in active if c != b]
    # resolve merge chains
    while True:
        nxt = merge[merge]
        if np.array_equal(nxt, merge):
            break
        merge = nxt
    gtr = merge[lab10]; gte = merge[gte10]
    uniq, inv = np.unique(np.concatenate([gtr, gte]), return_inverse=True)
    return inv[:len(gtr)], inv[len(gtr):]

def best_cluster(Ztr, Zte, seed):
    from movement_lab import vote_links
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

print("best  :", score(best_cluster, sets=("autocorr",), seeds=(1,)))
print("cand  :", score(cluster, sets=("autocorr",), seeds=(1,)))
```

```
script: scripts/step06.py
exit code: 0   time: 6.01 s
--- stdout ---
best  : {'autocorr': 0.22916666666666666, 'mean': 0.22916666666666666}
cand  : {'autocorr': 0.24768518518518517, 'mean': 0.24768518518518517}

```

## run_python compare best vs candidate on mix and tsfresh, seed 1

```python
import numpy as np, math, time
from movement_lab import score, load
exec(open("scripts/step06.py").read().split("print(")[0])  # reuse definitions

t0 = time.time()
for s in ("mix", "tsfresh"):
    b = score(best_cluster, sets=(s,), seeds=(1,))
    c = score(cluster, sets=(s,), seeds=(1,))
    print(s, "best", round(b[s], 4), "cand", round(c[s], 4), "t", round(time.time()-t0, 1))
```

```
script: scripts/step07.py
exit code: 0   time: 12.71 s
--- stdout ---
mix best 0.2894 cand 0.2685 t 6.4
tsfresh best 0.2569 cand 0.2616 t 12.6

```

## score two-stage spectral: k=10 embedding + k-means k=10, merge closest centroid pairs down to 7; test via Nyström projection to 10-d centroids

```python
import math
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist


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


def cluster(Ztr, Zte, seed, K=10, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, K)
    Un = unit_rows(U)
    lab10, C10 = kmeans(Un, K, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte10 = ((V[:, None] - C10[None]) ** 2).sum(2).argmin(1)
    # merge the K groups down to 7 by closest centroid distance
    merge = np.arange(K)
    active = sorted(set(lab10.tolist()))
    cen = {c: Un[lab10 == c].mean(0) if (lab10 == c).any() else C10[c] for c in active}
    while len(active) > 7:
        ids = np.array(active)
        P = np.stack([cen[c] for c in ids])
        D = ((P[:, None] - P[None]) ** 2).sum(2)
        np.fill_diagonal(D, np.inf)
        p, q = np.unravel_index(D.argmin(), D.shape)
        a, b = ids[p], ids[q]
        merge[b] = a
        cen[a] = Un[lab10 == a].mean(0)
        active = [c for c in active if c != b]
    while True:
        nxt = merge[merge]
        if np.array_equal(nxt, merge):
            break
        merge = nxt
    gtr = merge[lab10]
    gte = merge[gte10]
    _, inv = np.unique(np.concatenate([gtr, gte]), return_inverse=True)
    return inv[:len(gtr)], inv[len(gtr):]
```

```
mean 0.8326, best so far 0.9009 on the same seeds: -0.0683 (standard error 0.0048; children better / worse: 2 / 51)
  rqa       0.5995  (-0.0544)
  autocorr  0.7778  (-0.1215)
  spectr    0.9329  (-0.0567)
  mix       0.9271  (-0.0613)
  tsfresh   0.9259  (-0.0475)
time 36.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the two-stage spectral idea: same 30-map vote_links co-association matrix (after qnorm clipping at 2.5), but read with top_vectors at k=10, k-means with k=10 on the unit-normalized embedding, test rows projected via the same Nyström formula and assigned to the nearest of the 10 centroids, then the 10 groups greedily merged to 7 by closest centroid distance (with chain resolution and consistent train/test relabeling — two bugs fixed along the way: empty-cluster merges and stale merge chains). Local checks on autocorr/mix/tsfresh seed 1 were mixed, and the full scorer judged it clearly worse: mean 0.8326 vs best 0.9009 (−0.068, SE 0.005), worse on 51/54 children, and negative on every set (rqa −0.054, autocorr −0.122, spectr −0.057, mix −0.061, tsfresh −0.048). Most likely reason: with only 7 real classes, a 10-d spectral embedding contains noise eigenvectors, and k-means at k=10 splits classes into small, unstable fragments whose centroids sit far from the true class structure; assigning test rows to the nearest of these 10 centroids before merging misplaces rows, and centroid-distance merges in the unit-normalized space cannot reliably recombine fragments of the same task. Guess (untested): merging by co-association similarity between cluster members instead of embedding-centroid distance would merge more sensibly, but that departs from the stated idea.
