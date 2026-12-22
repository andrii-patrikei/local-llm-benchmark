# Average co-association over 8x8 and 6x6 grids

Split the 30 maps: train 20 maps at size 8x8 (64 nodes, 100 passes) and 10 maps at size 6x6 (36 nodes, 100 passes), both on quantile-normalized features with clip=2.5. Collect all 30 co-association matrices and average them into one C matrix as usual. Then read groups and place test rows via the existing spectral pipeline. Everything else stays the same.

Why: The 6x6 grid (36 nodes, ~12 rows per node) provides a coarser view that may resolve task-level clusters more cleanly than 8x8, adding useful diversity to the ensemble without the noise of 7x7+9x9 mixing (which was tried and failed).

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

## run_python Run mixed-size 8x8+6x6 ensemble on autocorr, seed 1: timing, group count, accuracy

```python
import math, time, numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, score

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

def cluster_mixed(Ztr, Zte, seed, maps=30, sizes=None, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    if sizes is None:
        sizes = [8] * 20 + [6] * 10
    K = 7
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i, size in enumerate(sizes):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)]
        T += Q[np.ix_(b, a)]
    S /= maps; T /= maps
    w, U, d = top_vectors(S, K)
    lab, centres = kmeans(unit_rows(U), K, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

from movement_lab import load, standardize, folds, hits
X, y, ch = load("autocorr")
seed = 1
te = folds(ch, seed, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
t0 = time.time()
gtr, gte = cluster_mixed(standardize(X[tr], X[te]), seed)
dt = time.time() - t0
print("time %.1fs, groups train %d test %d" % (dt, len(set(gtr)), len(set(gte))))
print("acc", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 1   time: 0.09 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_562/scripts/step01.py", line 56, in <module>
    gtr, gte = cluster_mixed(standardize(X[tr], X[te]), seed)
               ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
TypeError: cluster_mixed() missing 1 required positional argument: 'seed'

```

## run_python Compare mixed 8x8+6x6 ensemble vs best (all 8x8) on one fold

```python
import math, time, numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, load, standardize, folds, hits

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

def cluster_mixed(Ztr, Zte, seed, sizes=None, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    if sizes is None:
        sizes = [8] * 20 + [6] * 10
    maps = len(sizes)
    K = 7
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i, size in enumerate(sizes):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)]
        T += Q[np.ix_(b, a)]
    S /= maps; T /= maps
    w, U, d = top_vectors(S, K)
    lab, centres = kmeans(unit_rows(U), K, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, ch = load("autocorr")
seed = 1
te = folds(ch, seed, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
t0 = time.time()
gtr, gte = cluster_mixed(standardize(X[tr], X[te]), seed)
dt = time.time() - t0
print("time %.1fs, groups train %d test %d" % (dt, len(set(gtr)), len(set(gte))))
print("acc", round(float(hits(gtr, gte, y[tr], y[te]).mean()), 3))

# baseline for comparison on same fold
from movement_lab import vote_links
def best_cluster(Ztr, Zte, seed):
    A, B = _qnorm(Ztr, Zte, 2.5)
    return vote_links(A, B, seed, maps=30, size=8, passes=100)
gtr2, gte2 = best_cluster(standardize(X[tr], X[te]), seed)
print("best acc", round(float(hits(gtr2, gte2, y[tr], y[te]).mean()), 3))
```

```
script: scripts/step02.py
exit code: 1   time: 0.1 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_562/scripts/step02.py", line 56, in <module>
    gtr, gte = cluster_mixed(standardize(X[tr], X[te]), seed)
               ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
TypeError: cluster_mixed() missing 1 required positional argument: 'seed'

```

## run_python Compare mixed 8x8+6x6 ensemble vs all-8x8 best on one autocorr fold

```python
import math, time, numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, load, standardize, folds, hits, vote_links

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

def cluster_mixed(Ztr, Zte, seed, sizes=None, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    if sizes is None:
        sizes = [8] * 20 + [6] * 10
    maps = len(sizes)
    K = 7
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i, size in enumerate(sizes):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)]
        T += Q[np.ix_(b, a)]
    S /= maps; T /= maps
    w, U, d = top_vectors(S, K)
    lab, centres = kmeans(unit_rows(U), K, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, ch = load("autocorr")
seed = 1
te = folds(ch, seed, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
A, B = standardize(X[tr], X[te])

t0 = time.time()
gtr, gte = cluster_mixed(A, B, seed)
dt = time.time() - t0
print("mixed time %.1fs, groups train %d test %d, acc %.3f" % (dt, len(set(gtr)), len(set(gte)), hits(gtr, gte, y[tr], y[te]).mean()))

def best_cluster(Ztr, Zte, seed):
    Qa, Qb = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Qa, Qb, seed, maps=30, size=8, passes=100)
gtr2, gte2 = best_cluster(A, B, seed)
print("best acc %.3f" % hits(gtr2, gte2, y[tr], y[te]).mean())
```

```
script: scripts/step03.py
exit code: 0   time: 3.81 s
--- stdout ---
mixed time 1.7s, groups train 7 test 7, acc 0.938
best acc 0.938

```

## score Ensemble of 30 maps split 20x 8x8 + 10x 6x6, averaged co-association, then spectral read (same pipeline as best.py otherwise)

```python
import math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows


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
    sizes = [8] * 20 + [6] * 10
    maps = len(sizes)
    K = 7
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i, size in enumerate(sizes):
        W = train_map(Ztr, 1000 * seed + i, size, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)]
        T += Q[np.ix_(b, a)]
    S /= maps
    T /= maps
    w, U, d = top_vectors(S, K)
    lab, centres = kmeans(unit_rows(U), K, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9007, best so far 0.9009 on the same seeds: -0.0002 (standard error 0.0017; children better / worse: 13 / 12)
  rqa       0.6562  (+0.0023)
  autocorr  0.8935  (-0.0058)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9757  (+0.0023)
time 34.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built an ensemble of 30 short robust SOMs split as 20 maps at 8x8 (64 nodes) plus 10 maps at 6x6 (36 nodes), all on quantile-normalized features (clip 2.5), 100 passes each. The per-map co-association/link matrices (links + 2*node counts, row-normalized) were averaged into one S for training rows and one T for test rows, then read with the unchanged spectral pipeline (top 7 eigenvectors, k-means, nearest-centre assignment for test rows). Verified it runs (7 groups, ~1.7 s per call) on autocorr seed 1, where it tied the baseline (0.938 vs 0.938). Full scorer: mean 0.9007 vs best 0.9009, difference -0.0002 with SE 0.0017, children better/worse 13/12 — statistically indistinguishable, no improvement. Likely reason: the 8x8 maps already give enough node diversity, and 6x6 coarser views contribute redundant link information rather than resolving task boundaries more cleanly; the ensemble average washes out the difference. Per-set pattern (small gains on rqa/tsfresh, loss on autocorr) is consistent with noise. Did not try other split ratios since the idea as specified shows nothing.
