# Exponent-weighted co-association matrix

After the 30 maps produce the raw count matrix C (432x432), transform each entry as C_new = C^p where p=2.0 (element-wise power, no normalization needed since C entries are non-negative integers). Then symmetrize as S = 0.5*(C_new + C_new.T) and pass S to spectral reading (top_vectors, k=7, unit-normalize eigenvectors, k-means). The squaring amplifies strong co-association pairs relative to weak ones without discarding any links, unlike thresholding.

Why: The current linear count matrix gives equal weight to pairs that co-occur 30 times and pairs that co-occur once; squaring creates a sharper within-task signal while preserving all edges, which should help spectral clustering find cleaner cluster boundaries without the information loss of thresholding or mutual-kNN approaches that failed.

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

## run_python Test exponent-weighted co-association on autocorr, seed 1

```python
import math, time
import numpy as np
from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, dist, score, GROUPS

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

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, p=2.0):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    n, m = len(Ztr), len(Zte)
    C = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        used = np.unique(a)
        U = top_vectors(links(Ztr, W)[np.ix_(used, used)] + 1e-9, GROUPS)[1]
        node_lab = np.zeros(len(W), int)
        node_lab[used] = kmeans(unit_rows(U), GROUPS, seed)[0]
        empty = np.setdiff1d(np.arange(len(W)), used)
        if len(empty):
            node_lab[empty] = node_lab[used[dist(W[empty], W[used]).argmin(1)]]
        lab_tr = node_lab[a]
        lab_te = node_lab[dist(Zte, W).argmin(1)]
        C += (lab_tr[:, None] == lab_tr[None, :])
        T += (lab_te[:, None] == lab_tr[None, :])
    C = C.astype(float) ** p
    S = 0.5 * (C + C.T)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    Tn = T.astype(float) ** p
    dt = np.sqrt(np.maximum(Tn.sum(1), 1e-12))
    V = unit_rows(Tn / dt[:, None] / d[None, :] @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
res = score(cluster, sets=("autocorr",), seeds=(1,))
print(res, "time %.1f" % (time.time() - t0))
```

```
script: scripts/step01.py
exit code: 0   time: 10.8 s
--- stdout ---
{'autocorr': 0.8958333333333334, 'mean': 0.8958333333333334} time 10.7

```

## run_python Current best on autocorr, seed 1 for comparison

```python
import time, importlib
import movement_lab
best = importlib.import_module("best")
t0 = time.time()
res = movement_lab.score(best.cluster, sets=("autocorr",), seeds=(1,))
print(res, "time %.1f" % (time.time() - t0))
```

```
script: scripts/step02.py
exit code: 0   time: 9.94 s
--- stdout ---
{'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629} time 9.9

```

## run_python Compare p=1 vs p=2 on mix and tsfresh, 3 seeds each

```python
import time
import numpy as np
from movement_lab import score

def make(p):
    def cluster(Ztr, Zte, seed):
        import math
        from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, dist, GROUPS
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
        n, m = len(Ztr), len(Zte)
        C = np.zeros((n, n)); T = np.zeros((m, n))
        for i in range(30):
            W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
            a = dist(Ztr, W).argmin(1)
            used = np.unique(a)
            U = top_vectors(links(Ztr, W)[np.ix_(used, used)] + 1e-9, GROUPS)[1]
            node_lab = np.zeros(len(W), int)
            node_lab[used] = kmeans(unit_rows(U), GROUPS, seed)[0]
            empty = np.setdiff1d(np.arange(len(W)), used)
            if len(empty):
                node_lab[empty] = node_lab[used[dist(W[empty], W[used]).argmin(1)]]
            lab_tr = node_lab[a]
            lab_te = node_lab[dist(Zte, W).argmin(1)]
            C += (lab_tr[:, None] == lab_tr[None, :])
            T += (lab_te[:, None] == lab_tr[None, :])
        C = C.astype(float) ** p
        S = 0.5 * (C + C.T)
        w, U, d = top_vectors(S, GROUPS)
        lab, centres = kmeans(unit_rows(U), GROUPS, seed)
        Tn = T.astype(float) ** p
        dt = np.sqrt(np.maximum(Tn.sum(1), 1e-12))
        V = unit_rows(Tn / dt[:, None] / d[None, :] @ U / w)
        return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return cluster

import math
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

t0 = time.time()
for p in (1.0, 2.0):
    res = score(make(p), sets=("mix", "tsfresh"), seeds=(0, 1, 2), jobs=8)
    print("p=%.1f" % p, {k: round(v, 4) for k, v in res.items()}, "%.0fs" % (time.time() - t0))
```

```
script: scripts/step03.py
exit code: 0   time: 49.01 s
--- stdout ---
p=1.0 {'mix': 0.9861, 'tsfresh': 0.9676, 'mean': 0.9769} 22s
p=2.0 {'mix': 0.9861, 'tsfresh': 0.9668, 'mean': 0.9765} 49s

```

## run_python Current best on mix/tsfresh seeds 0-2 for comparison

```python
import time, importlib
import movement_lab
best = importlib.import_module("best")
t0 = time.time()
res = movement_lab.score(best.cluster, sets=("mix", "tsfresh"), seeds=(0, 1, 2), jobs=8)
print("best:", {k: round(v, 4) for k, v in res.items()}, "%.0fs" % (time.time() - t0))
```

```
script: scripts/step04.py
exit code: 0   time: 15.21 s
--- stdout ---
best: {'mix': 0.9884, 'tsfresh': 0.9707, 'mean': 0.9796} 15s

```

## score Exponent-weighted co-association: 30 maps vote raw same-group counts, C^2, spectral read

```python
import math
import numpy as np
from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, dist, GROUPS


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


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, p=2.0):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    n, m = len(Ztr), len(Zte)
    C = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        used = np.unique(a)
        U = top_vectors(links(Ztr, W)[np.ix_(used, used)] + 1e-9, GROUPS)[1]
        node_lab = np.zeros(len(W), int)
        node_lab[used] = kmeans(unit_rows(U), GROUPS, seed)[0]
        empty = np.setdiff1d(np.arange(len(W)), used)
        if len(empty):
            node_lab[empty] = node_lab[used[dist(W[empty], W[used]).argmin(1)]]
        lab_tr = node_lab[a]
        lab_te = node_lab[dist(Zte, W).argmin(1)]
        C += (lab_tr[:, None] == lab_tr[None, :])
        T += (lab_te[:, None] == lab_tr[None, :])
    C = C.astype(float) ** p
    S = 0.5 * (C + C.T)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    Tn = T.astype(float) ** p
    dt = np.sqrt(np.maximum(Tn.sum(1), 1e-12))
    V = unit_rows(Tn / dt[:, None] / d[None, :] @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8958, best so far 0.9009 on the same seeds: -0.0051 (standard error 0.0017; children better / worse: 8 / 22)
  rqa       0.6400  (-0.0139)
  autocorr  0.8900  (-0.0093)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9722  (-0.0012)
time 29.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the exponent-weighted co-association method: 30 short robust maps (size 8, 100 passes) on quantile-normalized features vote raw same-group counts C (432x432), then C^2, symmetrized, spectral reading via top_vectors + k-means, with test rows embedded in the same eigenspace. Official score: mean 0.8958 vs current best 0.9009 (-0.0051, se 0.0017), losing on 22 of 30 children comparisons, worst on rqa (-0.0139) and autocorr (-0.0093). The exponent itself was inert: on mix/tsfresh with 3 seeds, p=2 (0.9765) and p=1 (0.9769) were identical within noise, so squaring the count matrix changes nothing after the spectral row-sum normalization. Most likely reason: spectral clustering normalizes by row sums anyway, so the relative ordering of co-associations is preserved and the "sharpening" of strong pairs is cancelled; meanwhile the raw-count matrix drops vote_links' occupancy weighting (the diag(2*bincount) term and per-map normalization), which accounts for the small consistent loss. The idea does not improve the method.
