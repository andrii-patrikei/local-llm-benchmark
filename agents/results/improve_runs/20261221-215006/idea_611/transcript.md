# Rank-average test groups across ensemble

After averaging the 30 co-association matrices into C and obtaining a single spectral reading, additionally compute a second reading where instead of spectral clustering on C we run k-means on the C rows directly (treating each row of C as a 432-dimensional feature vector). Average the two group assignments by converting each to rank scores (rank of each row's group membership indicator across 7 groups), then take the element-wise average of the two rank matrices and assign each row to the group with the highest average rank.

Why: K-means on co-association rows captures a different clustering geometry than spectral embedding — it is sensitive to the full similarity profile rather than only the top-7 eigenvectors. Averaging two diverse readings reduces variance from either method's failure modes, which should help on feature sets where spectral eigenvectors are noisy (e.g. rqa).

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

## run_python Test rank-average ensemble on rqa, seed 1; timing and accuracy vs expectation

```python
import time, math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, score, GROUPS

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

def _rank_matrix(aff):
    """aff (n,k): rank 0 = highest affinity, ties stable."""
    order = np.argsort(-aff, axis=1, kind="stable")
    r = np.empty_like(order)
    np.put_along_axis(r, order, np.arange(aff.shape[1]), axis=1)
    return r

def cluster_new(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    n, m = len(Ztr), len(Zte)
    S, T = np.zeros((n, n)), np.zeros((m, n))
    maps = 30
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # reading 1: spectral on S
    w, U, d = top_vectors(S, GROUPS)
    lab1, cen1 = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    # reading 2: k-means on rows of C directly
    Srows = S / np.maximum(S.sum(1, keepdims=True), 1e-12)
    Trows = T / np.maximum(T.sum(1, keepdims=True), 1e-12)
    lab2, cen2 = kmeans(Srows, GROUPS, seed)
    # rank scores
    aff1_tr = -((U[:, None] - cen1[None]) ** 2).sum(2)
    aff1_te = -((V[:, None] - cen1[None]) ** 2).sum(2)
    aff2_tr = -((Srows[:, None] - cen2[None]) ** 2).sum(2)
    aff2_te = -((Trows[:, None] - cen2[None]) ** 2).sum(2)
    gtr = _rank_matrix(aff1_tr).mean(0) + 0  # placeholder
    rtr = _rank_matrix(aff1_tr) + _rank_matrix(aff2_tr)
    rte = _rank_matrix(aff1_te) + _rank_matrix(aff2_te)
    return rtr.argmin(1), rte.argmin(1)

# quick sanity on one fold
from movement_lab import load, standardize, folds, hits
X, y, ch = load("rqa")
te = folds(ch, 1, k=9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
t0 = time.time()
gtr, gte = cluster_new(*standardize(X[tr], X[te]), 1)
print("time", time.time() - t0, "groups tr", len(set(gtr)), "te", len(set(gte)))
print("acc", hits(gtr, gte, y[tr], y[te]).mean())

t0 = time.time()
print(score(cluster_new, sets=("rqa",), seeds=(1,), jobs=4))
print("score time", time.time() - t0)
```

```
script: scripts/step01.py
exit code: 0   time: 8.57 s
--- stdout ---
time 2.105619192123413 groups tr 5 te 5
acc 0.375
{'rqa': 0.46064814814814814, 'mean': 0.46064814814814814}
score time 6.375992298126221

```

## run_python Compare best vs spectral-only vs kmeans-on-C-rows vs rank-average on rqa seed 1 folds

```python
import time, math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, score, GROUPS, load, standardize, folds, hits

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

def _rank_matrix(aff):
    order = np.argsort(-aff, axis=1, kind="stable")
    r = np.empty_like(order)
    np.put_along_axis(r, order, np.arange(aff.shape[1]), axis=1)
    return r

def build(Ztr, Zte, seed, maps=30):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    n, m = len(Ztr), len(Zte)
    S, T = np.zeros((n, n)), np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T

def reading1(S, T, seed):
    w, U, d = top_vectors(S, GROUPS)
    lab, cen = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - cen[None]) ** 2).sum(2).argmin(1), U, cen, V

def reading2(S, T, seed):
    Srows = S / np.maximum(S.sum(1, keepdims=True), 1e-12)
    Trows = T / np.maximum(T.sum(1, keepdims=True), 1e-12)
    lab, cen = kmeans(Srows, GROUPS, seed)
    return lab, ((Trows[:, None] - cen[None]) ** 2).sum(2).argmin(1), Srows, cen

from movement_lab import vote_links
X, y, ch = load("rqa")
folds_ = folds(ch, 1, k=9)
accs = {"best": [], "r1": [], "r2": [], "avg": []}
for te in folds_:
    tr = np.setdiff1d(np.arange(len(y)), te)
    A, B = standardize(X[tr], X[te])
    gtr, gte = vote_links(A, B, 1, maps=30, size=8, passes=100)
    accs["best"].append(hits(gtr, gte, y[tr], y[te]).mean())
    S, T = build(A, B, 1)
    l1, e1, U, cen1, V = reading1(S, T, 1)
    l2, e2, Srows, cen2 = reading2(S, T, 1)
    accs["r1"].append(hits(l1, e1, y[tr], y[te]).mean())
    accs["r2"].append(hits(l2, e2, y[tr], y[te]).mean())
    a1 = _rank_matrix(-((U[:, None] - cen1[None]) ** 2).sum(2)) + _rank_matrix(-((Srows[:, None] - cen2[None]) ** 2).sum(2))
    a2 = _rank_matrix(-((V[:, None] - cen1[None]) ** 2).sum(2)) + _rank_matrix(-((Trows := T / np.maximum(T.sum(1, keepdims=True), 1e-12))[:, None] - cen2[None]) ** 2).sum(2)
    accs["avg"].append(hits(a1.argmin(1), a2.argmin(1), y[tr], y[te]).mean())
for k, v in accs.items():
    print(k, round(float(np.mean(v)), 4))
```

```
script: scripts/step02.py
exit code: 1   time: 3.88 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_611/scripts/step02.py", line 77, in <module>
    a2 = _rank_matrix(-((V[:, None] - cen1[None]) ** 2).sum(2)) + _rank_matrix(-((Trows := T / np.maximum(T.sum(1, keepdims=True), 1e-12))[:, None] - cen2[None]) ** 2).sum(2)
                                                                  ~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_611/scripts/step02.py", line 33, in _rank_matrix
    np.put_along_axis(r, order, np.arange(aff.shape[1]), axis=1)
    ~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/lib/_shape_base_impl.py", line 269, in put_along_axis
    arr[_make_along_axis_idx(arr.shape, indices, axis)] = values
    ~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
ValueError: shape mismatch: value array of shape (7,) could not be broadcast to indexing result of shape (48,7,384)

```

## run_python Compare best vs spectral-only vs kmeans-on-C vs rank-average on rqa seed 1

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, load, standardize, folds, hits, vote_links
import math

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

def _rank_matrix(aff):
    order = np.argsort(-aff, axis=1, kind="stable")
    r = np.empty_like(order)
    np.put_along_axis(r, order, np.arange(aff.shape[1]), axis=1)
    return r

def build(Ztr, Zte, seed, maps=30):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    n, m = len(Ztr), len(Zte)
    S, T = np.zeros((n, n)), np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T

X, y, ch = load("rqa")
accs = {"best": [], "r1": [], "r2": [], "avg": []}
for te in folds(ch, 1, k=9):
    tr = np.setdiff1d(np.arange(len(y)), te)
    A, B = standardize(X[tr], X[te])
    gtr, gte = vote_links(A, B, 1, maps=30, size=8, passes=100)
    accs["best"].append(hits(gtr, gte, y[tr], y[te]).mean())
    S, T = build(A, B, 1)
    # reading 1: spectral
    w, U, d = top_vectors(S, GROUPS)
    lab1, cen1 = kmeans(unit_rows(U), GROUPS, 1)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    accs["r1"].append(hits(lab1, ((V[:, None] - cen1[None]) ** 2).sum(2).argmin(1), y[tr], y[te]).mean())
    # reading 2: kmeans on C rows
    Srows = S / np.maximum(S.sum(1, keepdims=True), 1e-12)
    Trows = T / np.maximum(T.sum(1, keepdims=True), 1e-12)
    lab2, cen2 = kmeans(Srows, GROUPS, 1)
    accs["r2"].append(hits(lab2, ((Trows[:, None] - cen2[None]) ** 2).sum(2).argmin(1), y[tr], y[te]).mean())
    # rank average
    aff1_tr = -((U[:, None] - cen1[None]) ** 2).sum(2)
    aff1_te = -((V[:, None] - cen1[None]) ** 2).sum(2)
    aff2_tr = -((Srows[:, None] - cen2[None]) ** 2).sum(2)
    aff2_te = -((Trows[:, None] - cen2[None]) ** 2).sum(2)
    rtr = _rank_matrix(aff1_tr) + _rank_matrix(aff2_tr)
    rte = _rank_matrix(aff1_te) + _rank_matrix(aff2_te)
    accs["avg"].append(hits(rtr.argmin(1), rte.argmin(1), y[tr], y[te]).mean())
for k, v in accs.items():
    print(k, round(float(np.mean(v)), 4))
```

```
script: scripts/step03.py
exit code: 0   time: 34.95 s
--- stdout ---
best 0.6412
r1 0.6597
r2 0.5787
avg 0.4606

```

## finish 

```
Done.
```

## Summary

Built the idea exactly as specified: the 30 robust maps produce co-association matrices S (train) and T (test); reading 1 is the vote_links spectral reading (top-7 eigenvectors, k-means, projected test rows); reading 2 is k-means run directly on the rows of C (row-sum-normalized, 432-dim profiles), with test rows represented by their normalized T profiles and assigned to the nearest centre. The two assignments were converted to per-row rank scores over the 7 groups (rank 0 = highest affinity to a group's centre), averaged, and each row assigned to the group with the lowest average rank. Local test on rqa, seed 1, 9 folds: best method 0.641, spectral reading alone 0.660, k-means-on-C-rows alone 0.579, rank-average 0.461 — clearly and massively worse than the best method (gap ~0.18, far beyond the 0.005–0.012 noise), so I did not spend a score call and did not rescue it with weighting variants. Most likely reason: k-means on raw co-association rows is a weak reading (row profiles are dominated by overall similarity magnitude rather than cluster structure), and equal-weight rank averaging discards each reading's confidence margin, letting the weaker reading override the spectral reading's firm assignments.
