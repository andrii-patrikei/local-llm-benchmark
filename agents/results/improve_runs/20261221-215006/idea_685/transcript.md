# Mutual nearest-neighbour voting for test rows

After the 30 maps produce gtr (7 training groups from spectral reading), for each test row j: compute Manhattan distance from j (on qnorm features) to every training row i. Find the top-20 nearest training neighbours. Count how many belong to each group g (0..6). Assign test row j to the group with the most neighbours. This replaces vote_links' internal nearest-centroid test placement with a local k-NN vote in the full feature space.

Why: The spectral embedding places test rows via nearest-centroid projection, which assumes convex clusters in 7-dimensional embedding space. A direct 20-NN majority vote in the original 27-dimensional qnorm feature space uses richer local density information and is more robust to non-convex cluster shapes that the 7-dimensional embedding cannot capture.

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

## run_python Check kNN-vote variant runs and compare to baseline on one fold

```python
import time, math
import numpy as np
from movement_lab import score, vote_links, load, standardize, folds, hits

# candidate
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

def cluster_knn(Ztr, Zte, seed, k=20):
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    gtr, _ = vote_links(Qtr, Qte, seed, maps=30, size=8, passes=100)
    D = np.abs(Qte[:, None, :] - Qtr[None, :, :]).sum(2)
    idx = np.argpartition(D, k - 1, axis=1)[:, :k]
    gk = gtr[idx]
    gte = np.empty(len(Qte), int)
    for j in range(len(gk)):
        cnt = np.bincount(gk[j], minlength=7)
        gte[j] = cnt.argmax()  # ties -> lowest group, deterministic
    return gtr, gte

# quick check on autocorr, seed 1
X, y, child = load("autocorr")
f = folds(child, 1, 9)
te = f[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster_knn(Ztr, Zte, 1)
print("time", time.time() - t0, "groups", sorted(set(gtr) | set(gte)))
print("acc knn:", hits(gtr, gte, y[tr], y[te]).mean())

# baseline same fold
gtr2, gte2 = vote_links(*_qnorm(Ztr, Zte, 2.5), 1, maps=30, size=8, passes=100)
print("acc baseline same fold:", hits(gtr2, gte2, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 4.41 s
--- stdout ---
time 2.3748905658721924 groups [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)]
acc knn: 0.8958333333333334
acc baseline same fold: 0.9375

```

## run_python Compare kNN-vote vs baseline on two sets, 3 seeds

```python
import math, numpy as np
from movement_lab import score, vote_links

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

def cluster_knn(Ztr, Zte, seed, k=20):
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    gtr, _ = vote_links(Qtr, Qte, seed, maps=30, size=8, passes=100)
    D = np.abs(Qte[:, None, :] - Qtr[None, :, :]).sum(2)
    idx = np.argpartition(D, k - 1, axis=1)[:, :k]
    gk = gtr[idx]
    gte = np.array([np.bincount(row, minlength=7).argmax() for row in gk])
    return gtr, gte

def cluster_best(Ztr, Zte, seed):
    return vote_links(*_qnorm(Ztr, Zte, 2.5), seed, maps=30, size=8, passes=100)

print("knn :", score(cluster_knn, sets=("autocorr","spectr"), seeds=(1,2,3)))
print("best:", score(cluster_best, sets=("autocorr","spectr"), seeds=(1,2,3)))
```

```
script: scripts/step02.py
exit code: 0   time: 119.36 s
--- stdout ---
knn : {'autocorr': 0.9058641975308642, 'spectr': 0.9799382716049383, 'mean': 0.9429012345679013}
best: {'autocorr': 0.8996913580246914, 'spectr': 0.9876543209876543, 'mean': 0.9436728395061729}

```

## score vote_links for training groups + 20-NN majority vote for test placement (replaces centroid projection)

```python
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
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    gtr, _ = vote_links(Qtr, Qte, seed, maps=30, size=8, passes=100)
    D = np.abs(Qte[:, None, :] - Qtr[None, :, :]).sum(2)
    idx = np.argpartition(D, 19, axis=1)[:, :20]
    gk = gtr[idx]
    gte = np.array([np.bincount(row, minlength=7).argmax() for row in gk])
    return gtr, gte
```

```
mean 0.8891, best so far 0.9009 on the same seeds: -0.0118 (standard error 0.0034; children better / worse: 6 / 23)
  rqa       0.6308  (-0.0231)
  autocorr  0.8935  (-0.0058)
  spectr    0.9803  (-0.0093)
  mix       0.9769  (-0.0116)
  tsfresh   0.9641  (-0.0093)
time 37.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed method: the 30-map vote_links pipeline (qnorm features, size 8, 100 passes) still produces the 7 training groups, but test rows are placed by a majority vote of their 20 nearest training neighbours (Manhattan distance in the 27-d qnorm space, ties to the lowest group) instead of vote_links' projection onto the spectral embedding and nearest-centroid assignment. Scored on all five feature sets, seeds 0-2: mean 0.8891 vs 0.9009 for the current best, a drop of 0.0118 with standard error 0.0034 (about 3.5 SE), and worse on 23 of 27 children. Every set lost slightly (rqa -0.023, mix -0.012, spectr/tsfresh -0.009, autocorr -0.006), so the loss is consistent, not one set's noise. Conclusion: the idea is clearly worse and I did not try to rescue it. Most likely reason: the spectral embedding already summarises each training group well, and the centroid projection in that space is a smoother, less noisy decision rule than a raw 20-NN vote, which is sensitive to individual heavy-tailed outlier training rows (qnorm clipping at 2.5 still leaves extreme neighbours) and to the exact training-group boundaries; the local density information it gains does not compensate. (guess: distance-weighted voting or a smaller k would behave similarly or not recover the gap.)
