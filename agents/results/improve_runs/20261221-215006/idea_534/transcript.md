# Sharpen co-association with top-k sparsification before reading

After averaging the 30 maps' co-association matrices into C, for each row i keep only the top-30 highest C values (set all others to zero). Then symmetrize: C[i,j] = max(C[i,j], C[j,i]). Apply this sparsified C to the existing reading pipeline (top_vectors with k=7, k-means, Nyström placement) without any other change.

Why: The 75th-percentile threshold (tried before) removed too many entries globally. A per-row top-30 keeps exactly the strongest 30 connections for every row, which is dense enough to preserve spectral structure but removes the noisy weak links that accumulate across 432 rows. The symmetrization step ensures that mutual strong connections are preserved even if one direction's rank is slightly below 30.

## run_python List working folder contents

```python
import os
print(os.listdir('.'))
```

```
script: scripts/step01.py
exit code: 0   time: 0.03 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']

```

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

## run_python Test sparsified vote_links runs and gives 7 groups on autocorr seed 1

```python
import math, time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, folds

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
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def _sparsify(C, k):
    n = len(C); k = min(k, n)
    idx = np.argsort(-C, axis=1, kind="stable")[:, :k]
    out = np.zeros_like(C)
    rows = np.arange(n)[:, None]
    out[rows, idx] = C[rows, idx]
    return out

def cluster(Ztr, Zte, seed, topk=30, maps=30, size=8, passes=100):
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
    S = _sparsify(S, topk)
    S = np.maximum(S, S.T)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
f = folds(child, 1, 9)
te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
t0 = time.time()
gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
print("time %.1f s" % (time.time()-t0), "groups:", len(set(gtr)|set(gte)), "min", min(gtr.min(), gte.min()))
```

```
script: scripts/step02.py
exit code: 0   time: 2.15 s
--- stdout ---
time 2.1 s groups: 7 min 0

```

## score vote_links 30 maps size 8 + per-row top-30 sparsification + symmetrize before reading

```python
import math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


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


def _sparsify(C, k):
    n = len(C)
    k = min(k, n)
    idx = np.argsort(-C, axis=1, kind="stable")[:, :k]
    out = np.zeros_like(C)
    rows = np.arange(n)[:, None]
    out[rows, idx] = C[rows, idx]
    return out


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes, topk = 30, 8, 100, 30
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
    S = _sparsify(S, topk)
    S = np.maximum(S, S.T)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9000, best so far 0.9009 on the same seeds: -0.0009 (standard error 0.0011; children better / worse: 4 / 9)
  rqa       0.6505  (-0.0035)
  autocorr  0.8981  (-0.0012)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 27.7 s. Score calls left: 2.
```

## run_python Diagnose how much mass top-30 sparsification removes from S on 'mix'

```python
import numpy as np
from movement_lab import train_map, links, dist, GROUPS, load, standardize, folds
import math

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r+0.5)/N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        Qte[:, j] = tab[np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

X, y, child = load("mix")
f = folds(child, 1, 9); te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, _ = _qnorm(*standardize(X[tr], X[None]), 2.5)
S = np.zeros((len(Ztr), len(Ztr)))
for i in range(30):
    W = train_map(Ztr, 1000*1+i, 8, passes=100)
    a = dist(Ztr, W).argmin(1)
    C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C/d[:,None]/d
    S += Q[np.ix_(a,a)]/30
rs = S.sum(1)
idx = np.argsort(-S, axis=1)[:, :30]
rows = np.arange(len(S))[:, None]
kept = S[rows, idx].sum(1) / rs
print("row sums: min %.1f med %.1f max %.1f" % (rs.min(), np.median(rs), rs.max()))
print("mass kept by top-30: min %.3f med %.3f" % (kept.min(), np.median(kept)))
# how many entries per row are nonzero in original S
nz = (S > 0).sum(1)
print("nonzero per row: med %d" % np.median(nz))
```

```
script: scripts/step03.py
exit code: 0   time: 2.13 s
--- stdout ---
row sums: min 2.9 med 7.3 max 10.4
mass kept by top-30: min 0.699 med 0.901
nonzero per row: med 65

```

## finish 

```
Done.
```

## Summary

Built: quantile-normalized features (clip 2.5) -> 30 robust maps of size 8 (100 passes), averaged co-association S as in vote_links, then per-row top-30 sparsification of S (others zeroed), symmetrized via max(C, C.T), fed unchanged into the reading pipeline (top_vectors k=7, k-means, Nyström placement of test rows). Score: mean 0.9000 vs current best 0.9009 on the same seeds (diff -0.0009, SE 0.0011) — no improvement; rqa -0.0035, autocorr -0.0012, other three sets unchanged. Local diagnosis on 'mix': averaged S already has only ~65 nonzero entries per row (of 432), and the top-30 per row carry a median of 90% (min 70%) of each row's mass. Likely reason: the co-association matrix is already fairly sparse and top-30 keeps nearly all of the mass, so sparsification barely perturbs the spectral embedding — the weak links were not the limiting factor for this reading. The idea is a wash, not an improvement, so I stopped rather than tuning k further.
