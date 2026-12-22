# Two-resolution ensemble: mix 4x4 and 8x8 maps

Instead of 30 maps all at size 8, train 15 maps at size 4 (16 nodes) and 15 maps at size 8 (64 nodes), both with qnorm clip=2.5 and 100 passes. Build each map's co-association matrix as usual, normalize each by its row sums, then average all 30 matrices into C and proceed with the standard spectral reading. The 4x4 maps capture coarse task-level structure while the 8x8 maps refine boundaries.

Why: The two resolutions produce structurally different co-association patterns; averaging them gives the spectral embedding access to both coarse task separations and fine boundary details, which a single-resolution ensemble cannot provide.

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

## run_python test two-resolution ensemble runs, timing, group count

```python
import time, numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, score
import best

def cluster2(Ztr, Zte, seed):
    Ztr, Zte = best._qnorm(Ztr, Zte, 2.5)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    sizes = [4]*15 + [8]*15
    maps = len(sizes)
    for i, size in enumerate(sizes):
        W = train_map(Ztr, 1000*seed + i, size, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None])**2).sum(2).argmin(1)

# timing on one fold
from movement_lab import load, folds, standardize
X, y, ch = load("autocorr")
te = folds(ch, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
t0 = time.time()
gtr, gte = cluster2(*standardize(X[tr], X[te]), 1)
print("time %.1fs, groups tr %d te %d" % (time.time()-t0, len(set(gtr)), len(set(gte))))
from movement_lab import hits
print("hit:", hits(gtr, gte, y[tr], y[te]).mean())
t0 = time.time()
gb = best.cluster(*standardize(X[tr], X[te]), 1)
print("best time %.1fs" % (time.time()-t0), hits(*gb, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 3.47 s
--- stdout ---
time 1.4s, groups tr 7 te 7
hit: 0.8333333333333334
best time 2.0s 0.9375

```

## run_python compare two-resolution vs best on autocorr, 3 seeds

```python
import numpy as np
from movement_lab import score
import best

def cluster2(Ztr, Zte, seed):
    import math
    Ztr, Zte = best._qnorm(Ztr, Zte, 2.5)
    from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    sizes = [4]*15 + [8]*15
    maps = len(sizes)
    for i, size in enumerate(sizes):
        W = train_map(Ztr, 1000*seed + i, size, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None])**2).sum(2).argmin(1)

print("two-res:", score(cluster2, sets=("autocorr",), seeds=range(3)))
print("best   :", score(best.cluster, sets=("autocorr",), seeds=range(3)))
```

```
script: scripts/step02.py
exit code: 0   time: 47.03 s
--- stdout ---
two-res: {'autocorr': 0.8564814814814815, 'mean': 0.8564814814814815}
best   : {'autocorr': 0.8958333333333334, 'mean': 0.8958333333333334}

```

## score two-resolution ensemble: 15 maps of 4x4 + 15 of 8x8, averaged co-association, spectral read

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
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    sizes = [4] * 15 + [8] * 15
    maps = len(sizes)
    for i, size in enumerate(sizes):
        W = train_map(Ztr, 1000 * seed + i, size, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8808, best so far 0.9009 on the same seeds: -0.0201 (standard error 0.0027; children better / worse: 1 / 38)
  rqa       0.6308  (-0.0231)
  autocorr  0.8553  (-0.0440)
  spectr    0.9803  (-0.0093)
  mix       0.9769  (-0.0116)
  tsfresh   0.9606  (-0.0127)
time 19.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the two-resolution ensemble: 15 robust SOMs at size 4 (16 nodes) plus 15 at size 8 (64 nodes), each map's link-based co-association matrix normalized by row sums and averaged into S (and T for test rows), then spectral embedding + k-means as in vote_links, all on qnorm-clipped features (clip 2.5, 100 passes).

Score: mean 0.8808 vs the current best 0.9009 (-0.0201, standard error 0.0027; worse on 38 of 39 children). Worse on every set: autocorr -0.044, rqa -0.023, spectr -0.009, mix -0.012, tsfresh -0.013. Clearly worse, so no rescue attempted.

Most likely reason: a 4x4 map has only 16 nodes for 432 segments, far too coarse — distinct tasks share nodes, so its "same node" votes assert that different tasks are alike. Averaging these misleading similarities with equal weight (15/30) dilutes the informative 8x8 signal and corrupts the spectral embedding; the coarse maps add noise rather than complementary detail. (Guess, not tested: the node-count diagonal boost 2*bincount is also relatively stronger on small maps, further skewing their votes.)
