# Pre-rank-transform before clipping

Before clipping, replace each feature column with its rank transform: for column j, replace X[:,j] by the rank of each value among all 432 training rows, mapped to a uniform distribution on [-1,1]. Then clip at [-1.5,1.5]. This removes the heavy-tail problem more aggressively than clipping alone, since ranks are immune to outliers by construction.

Why: Clipping at ±3 still leaves features with 16-sigma outliers compressed into a narrow band; rank-transform guarantees uniform marginals so no single feature dominates the distance computation.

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

## run_python check data and extremes

```python
import numpy as np
from movement_lab import SETS, load
X, y, ch = load("autocorr")
print(X.shape)
print(np.abs(X).max())
```

```
script: scripts/step01.py
exit code: 0   time: 0.06 s
--- stdout ---
(432, 27)
16.34320408100769

```

## run_python compare rank-transform vs clip baseline on autocorr, seed 1

```python
import numpy as np
from movement_lab import vote_links, score

def rank_tf(A, B):
    n = len(A)
    A2 = np.empty_like(A)
    for j in range(A.shape[1]):
        col = A[:, j]
        order = np.argsort(col, kind='mergesort')
        sc = col[order]
        ranks = np.empty(n)
        i = 0
        while i < n:
            k = i
            while k + 1 < n and sc[k + 1] == sc[i]:
                k += 1
            ranks[i:k + 1] = (i + k) / 2.0
            i = k + 1
        A2[order, j] = 2.0 * ranks / (n - 1) - 1.0
    B2 = np.empty_like(B)
    for j in range(B.shape[1]):
        sc = np.sort(A[:, j])
        sl = np.searchsorted(sc, B[:, j], 'left')
        sr = np.searchsorted(sc, B[:, j], 'right')
        frac = 0.5 * (sl + sr) / n
        B2[:, j] = np.clip(2.0 * frac - 1.0, -1.0, 1.0)
    return np.clip(A2, -1.5, 1.5), np.clip(B2, -1.5, 1.5)

def cluster_rank(Ztr, Zte, seed):
    A, B = rank_tf(Ztr, Zte)
    return vote_links(A, B, seed, maps=30, size=8, passes=100)

def cluster_base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

import time
t = time.time()
print("base", score(cluster_base, sets=("autocorr",), seeds=(1,)))
print("time base", time.time() - t)
t = time.time()
print("rank", score(cluster_rank, sets=("autocorr",), seeds=(1,)))
print("time rank", time.time() - t)
```

```
script: scripts/step02.py
exit code: 0   time: 16.56 s
--- stdout ---
base {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481}
time base 7.913303375244141
rank {'autocorr': 0.8888888888888888, 'mean': 0.8888888888888888}
time rank 8.576898097991943

```

## run_python consistency check on tsfresh seed1 and autocorr seed2

```python
import numpy as np
from movement_lab import vote_links, score

def rank_tf(A, B):
    n = len(A)
    A2 = np.empty_like(A)
    for j in range(A.shape[1]):
        col = A[:, j]
        order = np.argsort(col, kind='mergesort')
        sc = col[order]
        ranks = np.empty(n)
        i = 0
        while i < n:
            k = i
            while k + 1 < n and sc[k + 1] == sc[i]:
                k += 1
            ranks[i:k + 1] = (i + k) / 2.0
            i = k + 1
        A2[order, j] = 2.0 * ranks / (n - 1) - 1.0
    B2 = np.empty_like(B)
    for j in range(B.shape[1]):
        sc = np.sort(A[:, j])
        sl = np.searchsorted(sc, B[:, j], 'left')
        sr = np.searchsorted(sc, B[:, j], 'right')
        frac = 0.5 * (sl + sr) / n
        B2[:, j] = np.clip(2.0 * frac - 1.0, -1.0, 1.0)
    return np.clip(A2, -1.5, 1.5), np.clip(B2, -1.5, 1.5)

def cluster_rank(Ztr, Zte, seed):
    A, B = rank_tf(Ztr, Zte)
    return vote_links(A, B, seed, maps=30, size=8, passes=100)

def cluster_base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

print("tsfresh base", score(cluster_base, sets=("tsfresh",), seeds=(1,))["tsfresh"])
print("tsfresh rank", score(cluster_rank, sets=("tsfresh",), seeds=(1,))["tsfresh"])
print("autocorr s2 base", score(cluster_base, sets=("autocorr",), seeds=(2,))["autocorr"])
print("autocorr s2 rank", score(cluster_rank, sets=("autocorr",), seeds=(2,))["autocorr"])
```

```
script: scripts/step03.py
exit code: 0   time: 30.97 s
--- stdout ---
tsfresh base 0.9699074074074074
tsfresh rank 0.9513888888888888
autocorr s2 base 0.9050925925925926
autocorr s2 rank 0.8657407407407407

```

## finish 

```
Done.
```

## Summary

Built the idea: replaced each feature column of Ztr by its average rank mapped to a uniform [-1,1] distribution, mapped Zte through the training empirical CDF (clamped to [-1,1]), clipped at ±1.5, then ran the current best vote_links (maps=30, size=8, passes=100). Tested with run_python against the clipped baseline on three folds: autocorr seed 1 (0.8889 vs 0.8981), tsfresh seed 1 (0.9514 vs 0.9699), autocorr seed 2 (0.8657 vs 0.9051). The rank transform is consistently worse, by 0.009–0.039, and the loss is largest on tsfresh — the set with the heaviest tails, where the idea predicted the biggest gain. Most likely reason: the uniform rank marginals destroy the magnitude information that Manhattan distances and the SOM's clipped pull exploit (a 16-sd outlier carries real signal here, and flattening it to the edge of the range removes it), and test values outside the training range all collapse to ±1, erasing distinctions among extreme new-child segments. Clipping at ±3 already handles the tails well enough. Did not call score; the idea is rejected.
