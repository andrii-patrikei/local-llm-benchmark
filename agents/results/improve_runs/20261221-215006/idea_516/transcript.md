# Weight maps by silhouette before averaging C

After training each of the 30 maps, compute that map's quality score: for each map, extract its link-based groups via read_links, then compute the silhouette score of its 7-group partition using Manhattan distance on the clipped features (Ztr). Use these silhouette values as weights w_m (shifted to be non-negative: w_m = max(silhouette_m, 0) + 0.01). When building the averaged co-association matrix C, weight each map's co-association by w_m / sum(w) instead of uniform 1/30.

Why: Maps that produce clearer task-separated clusters carry more reliable co-association information. Weighting by silhouette lets better maps dominate the consensus while poorly converged maps on weak feature sets contribute less noise.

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

## run_python check silhouette-weighted vote runs, timing, group count, one accuracy

```python
import time
import numpy as np
import math
from movement_lab import (train_map, links, top_vectors, unit_rows, kmeans, dist,
                          read_links, GROUPS, standardize, load, score)

# quick check: reuse best.py pieces
import importlib.util
spec = importlib.util.spec_from_file_location("bestmod", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

def _silhouette(g, D):
    """Manhattan silhouette of partition g (row groups) under distances D."""
    k = int(g.max()) + 1
    N = len(g)
    H = (g[:, None] == np.arange(k)[None, :]).astype(float)
    n = H.sum(0)
    sums = H.T @ D @ H
    a = np.zeros(N); b = np.full(N, np.inf)
    for i in range(k):
        rows = np.where(g == i)[0]
        if len(rows) <= 1:
            a[rows] = 0.0
            continue
        ai = (sums[i, i] - n[i]) / (n[i] * (n[i] - 1))
        a[rows] = ai
    for i in range(k):
        rows = np.where(g == i)[0]
        if len(rows) <= 1 or k < 2:
            continue
        for j in range(k):
            if i == j:
                continue
            mj = sums[i, j] / (n[i] * n[j])
            b[rows] = np.minimum(b[rows], mj)
    sil = np.where(np.isfinite(b) & (b > a) | (a > 0), (b - a) / np.maximum(a, b), 0.0)
    sil = np.where(np.isfinite(sil), sil, 0.0)
    return sil.mean()

def weighted_vote(Ztr, Zte, seed, maps=30, size=8, passes=100):
    N, M = len(Ztr), len(Zte)
    D = dist(Ztr, Ztr, True)
    parts = []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1); b = dist(Zte, W).argmin(1)
        lab = read_links(Ztr, W, seed)
        g = lab[a]
        sil = _silhouette(g, D)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        parts.append((sil, Q[np.ix_(a, a)], Q[np.ix_(b, a)]))
    w = np.array([max(s, 0.0) + 0.01 for s, _, _ in parts])
    w /= w.sum()
    S = np.zeros((N, N)); T = np.zeros((M, N))
    for wj, (s, Qa, Qb) in zip(w, parts):
        S += wj * Qa
        T += wj * Qb
    ev, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / ev)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = best._qnorm(Ztr, Zte, 2.5)
    return weighted_vote(Ztr, Zte, seed)

X, y, child = load("mix")
folds = __import__("movement_lab").folds(child, 1, 9)
te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
A, B = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(A, B, 1)
print("time", round(time.time()-t0,1), "groups", len(set(gtr)|set(gte)),
      "acc", round(float((np.array([0]) [0] if False else 0)),0))
from movement_lab import hits, name_groups
print("acc", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 2.31 s
--- stdout ---
time 2.2 groups 7 acc 0.0
acc 1.0

```

## run_python baseline accuracy of current best on same folds for reference

```python
import numpy as np, importlib.util, time
from movement_lab import load, standardize, folds, hits
spec = importlib.util.spec_from_file_location("bestmod", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

X, y, child = load("mix")
fl = folds(child, 1, 9)
for te in fl[:3]:
    tr = np.setdiff1d(np.arange(len(y)), te)
    A, B = standardize(X[tr], X[te])
    g1 = best.cluster(A, B, 1)
    print("best fold acc", round(float(hits(*g1, y[tr], y[te]).mean()), 3))
```

```
script: scripts/step02.py
exit code: 0   time: 6.2 s
--- stdout ---
best fold acc 1.0
best fold acc 0.979
best fold acc 1.0

```

## score silhouette-weighted map averaging in vote_links (maps=30, size=8, passes=100, clip 2.5)

```python
import math
import numpy as np
from movement_lab import (train_map, links, top_vectors, unit_rows, kmeans, dist,
                          read_links, GROUPS)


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


def _silhouette(g, D):
    """Mean Manhattan silhouette of the partition g under distances D."""
    k = int(g.max()) + 1
    if k < 2:
        return 0.0
    H = (g[:, None] == np.arange(k)[None, :]).astype(float)
    n = H.sum(0)
    sums = H.T @ D @ H
    a = np.zeros(len(g))
    b = np.full(len(g), np.inf)
    for i in range(k):
        rows = np.where(g == i)[0]
        if len(rows) <= 1:
            continue
        a[rows] = (sums[i, i] - n[i]) / (n[i] * (n[i] - 1))
        for j in range(k):
            if i == j:
                continue
            b[rows] = np.minimum(b[rows], sums[i, j] / (n[i] * n[j]))
    sil = np.where(np.isfinite(b), (b - a) / np.maximum(a, b), 0.0)
    return float(np.mean(np.where(np.isfinite(sil), sil, 0.0)))


def _weighted_vote(Ztr, Zte, seed, maps=30, size=8, passes=100):
    D = dist(Ztr, Ztr, True)
    parts = []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        g = read_links(Ztr, W, seed)[a]
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        parts.append((_silhouette(g, D), Q[np.ix_(a, a)], Q[np.ix_(b, a)]))
    w = np.array([max(s, 0.0) + 0.01 for s, _, _ in parts])
    w /= w.sum()
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for wj, (_, Qa, Qb) in zip(w, parts):
        S += wj * Qa
        T += wj * Qb
    ev, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / ev)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return _weighted_vote(Ztr, Zte, seed)
```

```
mean 0.9009, best so far 0.9009 on the same seeds: +0.0000 (standard error 0.0003; children better / worse: 1 / 1)
  rqa       0.6539  (+0.0000)
  autocorr  0.8993  (+0.0000)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 28.9 s. Score calls left: 2.
```

## run_python diagnose spread of silhouette weights across the 30 maps

```python
import numpy as np, importlib.util
from movement_lab import load, standardize, folds, dist, train_map, read_links, links, GROUPS
spec = importlib.util.spec_from_file_location("bestmod", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

def _sil(g, D):
    k = int(g.max()) + 1
    if k < 2: return 0.0
    H = (g[:, None] == np.arange(k)[None, :]).astype(float)
    n = H.sum(0); sums = H.T @ D @ H
    a = np.zeros(len(g)); b = np.full(len(g), np.inf)
    for i in range(k):
        rows = np.where(g == i)[0]
        if len(rows) <= 1: continue
        a[rows] = (sums[i, i] - n[i]) / (n[i] * (n[i] - 1))
        for j in range(k):
            if i != j: b[rows] = np.minimum(b[rows], sums[i, j] / (n[i] * n[j]))
    sil = np.where(np.isfinite(b), (b - a) / np.maximum(a, b), 0.0)
    return float(np.mean(np.where(np.isfinite(sil), sil, 0.0)))

for s in ("rqa", "mix"):
    X, y, child = load(s)
    te = folds(child, 1, 9)[0]; tr = np.setdiff1d(np.arange(len(y)), te)
    A, B = standardize(X[tr], X[te]); A, B = best._qnorm(A, B, 2.5)
    D = dist(A, A, True)
    sils = []
    for i in range(30):
        W = train_map(A, 1000 * 1 + i, 8, passes=100)
        g = read_links(A, W, 1)[dist(A, W).argmin(1)]
        sils.append(_sil(g, D))
    sils = np.array(sils)
    w = np.maximum(sils, 0) + 0.01
    print(s, "sil min/med/max:", np.round(sils.min(),3), np.round(np.median(sils),3), np.round(sils.max(),3),
          "| max weight share:", round(float(w.max()/w.sum()),3), "uniform share:", round(1/30,3))
```

```
script: scripts/step03.py
exit code: 0   time: 4.28 s
--- stdout ---
rqa sil min/med/max: 0.203 0.257 0.28 | max weight share: 0.037 uniform share: 0.033
mix sil min/med/max: 0.218 0.268 0.278 | max weight share: 0.035 uniform share: 0.033

```

## finish 

```
Done.
```

## Summary

Built: the best method (qnorm clip 2.5 + vote_links, 30 robust 8x8 maps) with each map's link-based partition scored by Manhattan silhouette on the training rows, and the co-association matrix averaged with normalized weights w = max(sil, 0) + 0.01 instead of uniform.

Score: mean 0.9009 vs best 0.9009 (+0.0000, se 0.0003; per-set differences all +0.0000) — no improvement, no harm.

Most likely reason: silhouette scores of the 30 maps are nearly equal (diagnostic: min 0.20, median 0.26, max 0.28; the best-weighted map gets share 0.037 vs uniform 0.033), so the weights barely deviate from uniform and the consensus is effectively unchanged. The maps' quality is homogeneous enough that silhouette cannot discriminate them — the idea is inactive on this data.
