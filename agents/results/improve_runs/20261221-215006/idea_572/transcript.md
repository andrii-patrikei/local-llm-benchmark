# Gaussian kernel bandwidth from child structure

After vote_links produces gtr and gte, instead of using the Nyström projection for test placement, build a Gaussian kernel on the quantile-normalized features: compute the pairwise Euclidean distance matrix D for all training+test rows, set the bandwidth to the median of within-group training distances (using gtr to identify within-group pairs), and place each test row by computing its kernel-weighted vote from the training labels gtr. This replaces the co-association-based test assignment with a direct feature-space kernel assignment calibrated by the cluster structure.

Why: The co-association T matrix is an indirect bridge through the map; a direct Gaussian kernel in feature space with a data-driven bandwidth calibrated to cluster cohesion gives a cleaner assignment for test rows, especially for those far from map prototypes.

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

## run_python test the kernel reassignment on one set/seed/fold vs baseline

```python
import math, time
import numpy as np
from movement_lab import vote_links, load, standardize, hits, folds

# reuse quantile-norm from best
import best as bestmod

def cluster_kernel(Ztr, Zte, seed, mode="plain"):
    A, B = bestmod._qnorm(Ztr, Zte, 2.5)
    gtr, gte = vote_links(A, B, seed, maps=30, size=8, passes=100)
    # full pairwise euclidean distance train+test
    allZ = np.vstack([A, B])
    D = np.sqrt(((allZ[:, None] - allZ[None]) ** 2).sum(2))
    n = len(A)
    # within-group training distances
    same = gtr[:, None] == gtr[None]
    iu = np.triu_indices(n, 1)
    wd = D[iu][same[iu]]
    h = np.median(wd)
    if h <= 0:
        return gtr, gte
    d = D[n:, :n]  # test x train
    K = np.exp(-(d ** 2) / (2 * h * h))
    K[np.isneginf(K)] = 0.0
    # weighted vote per group
    G = int(gtr.max()) + 1
    W = np.zeros((len(B), G))
    np.add.at(W, gtr, K.T)  # careful: add.at with gtr index
    # simpler:
    W = K @ np.eye(G)[gtr]
    if mode == "norm":
        cnt = np.bincount(gtr, minlength=G).astype(float)
        W = W / cnt
    new = W.argmax(1)
    return gtr, new

# test one set, one seed, one fold
X, y, child = load("mix")
f = folds(child, 1, 9)
te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
for mode in ("plain", "norm"):
    t0 = time.time()
    gtr, gte = cluster_kernel(Ztr, Zte, 1, mode)
    print(mode, hits(gtr, gte, y[tr], y[te]), "groups:", len(set(gtr)), f"{time.time()-t0:.1f}s")
# baseline
t0=time.time()
gtr, gte = bestmod.cluster(Ztr, Zte, 1)
print("baseline", hits(gtr, gte, y[tr], y[te]), f"{time.time()-t0:.1f}s")
```

```
script: scripts/step01.py
exit code: 1   time: 2.17 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_572/scripts/step01.py", line 44, in <module>
    gtr, gte = cluster_kernel(Ztr, Zte, 1, mode)
               ~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_572/scripts/step01.py", line 28, in cluster_kernel
    np.add.at(W, gtr, K.T)  # careful: add.at with gtr index
    ~~~~~~~~~^^^^^^^^^^^^^
ValueError: array is not broadcastable to correct shape

```

## run_python test kernel reassignment vs baseline on one fold

```python
import math, time
import numpy as np
from movement_lab import vote_links, load, standardize, hits, folds
import best as bestmod

def cluster_kernel(Ztr, Zte, seed, mode="plain", hmul=1.0):
    A, B = bestmod._qnorm(Ztr, Zte, 2.5)
    gtr, gte = vote_links(A, B, seed, maps=30, size=8, passes=100)
    allZ = np.vstack([A, B])
    D = np.sqrt(((allZ[:, None] - allZ[None]) ** 2).sum(2))
    n = len(A)
    same = gtr[:, None] == gtr[None]
    iu = np.triu_indices(n, 1)
    wd = D[iu][same[iu]]
    h = np.median(wd) * hmul
    d = D[n:, :n]
    K = np.exp(-(d ** 2) / (2 * h * h))
    G = int(gtr.max()) + 1
    W = K @ np.eye(G)[gtr]
    if mode == "norm":
        cnt = np.bincount(gtr, minlength=G).astype(float)
        W = W / cnt
    return gtr, W.argmax(1)

X, y, child = load("mix")
f = folds(child, 1, 9)
te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0=time.time()
gtr, gte = bestmod.cluster(Ztr, Zte, 1)
print("baseline", hits(gtr, gte, y[tr], y[te]), f"{time.time()-t0:.1f}s")
for mode in ("plain", "norm"):
    for hmul in (1.0, 2.0):
        t0 = time.time()
        gtr2, gte2 = cluster_kernel(Ztr, Zte, 1, mode, hmul)
        print(mode, hmul, hits(gtr2, gte2, y[tr], y[te]), f"{time.time()-t0:.1f}s")
```

```
script: scripts/step02.py
exit code: 0   time: 10.01 s
--- stdout ---
baseline [ True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True] 2.0s
plain 1.0 [ True  True  True  True  True  True False  True False  True  True  True
  True False  True  True  True  True  True  True  True  True False  True
 False  True  True  True  True  True  True  True  True  True  True  True
  True False False  True False  True False  True  True False False  True] 2.0s
plain 2.0 [False  True False False False False False  True False  True False False
 False False False  True False  True False False False False False  True
 False  True False False False False False  True False  True False False
 False False False  True False  True False False False False False  True] 2.0s
norm 1.0 [ True  True  True  True  True  True False  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True False  True  True  True  True  True  True  True False  True  True] 2.0s
norm 2.0 [ True  True  True  True  True  True False  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True False  True  True  True  True  True  True  True False  True  True] 2.0s

```

## run_python compare kernel variants vs baseline on 3 folds

```python
import math, time
import numpy as np
from movement_lab import vote_links, load, standardize, hits, folds
import best as bestmod

def cluster_kernel(Ztr, Zte, seed, hmul=1.0, mode="plain"):
    A, B = bestmod._qnorm(Ztr, Zte, 2.5)
    gtr, gte = vote_links(A, B, seed, maps=30, size=8, passes=100)
    allZ = np.vstack([A, B])
    D = np.sqrt(((allZ[:, None] - allZ[None]) ** 2).sum(2))
    n = len(A)
    same = gtr[:, None] == gtr[None]
    iu = np.triu_indices(n, 1)
    wd = D[iu][same[iu]]
    h = np.median(wd) * hmul
    d = D[n:, :n]
    K = np.exp(-(d ** 2) / (2 * h * h))
    G = int(gtr.max()) + 1
    W = K @ np.eye(G)[gtr]
    if mode == "norm":
        cnt = np.bincount(gtr, minlength=G).astype(float)
        W = W / cnt
    return gtr, W.argmax(1)

X, y, child = load("mix")
folds = folds(child, 1, 9)
for fi in (0, 1, 2):
    te = folds[fi]; tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    gtr, gte = bestmod.cluster(Ztr, Zte, 1)
    base = hits(gtr, gte, y[tr], y[te]).mean()
    res = []
    for mode in ("plain", "norm"):
        for hmul in (1.0, 2.0, 4.0, 8.0):
            gtr2, gte2 = cluster_kernel(Ztr, Zte, 1, hmul, mode)
            res.append(f"{mode}{hmul}:{hits(gtr2, gte2, y[tr], y[te]).mean():.3f}")
    print(f"fold{fi} base:{base:.3f}", " ".join(res))
```

```
script: scripts/step03.py
exit code: 0   time: 55.57 s
--- stdout ---
fold0 base:1.000 plain1.0:0.771 plain2.0:0.250 plain4.0:0.250 plain8.0:0.250 norm1.0:0.938 norm2.0:0.938 norm4.0:0.938 norm8.0:0.917
fold1 base:0.979 plain1.0:0.896 plain2.0:0.250 plain4.0:0.250 plain8.0:0.250 norm1.0:0.958 norm2.0:0.958 norm4.0:0.958 norm8.0:0.958
fold2 base:1.000 plain1.0:0.792 plain2.0:0.250 plain4.0:0.250 plain8.0:0.250 norm1.0:0.896 norm2.0:0.896 norm4.0:0.896 norm8.0:0.896

```

## score kernel-weighted vote replacing vote_links test placement, bandwidth = median within-group training distance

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
    A, B = _qnorm(Ztr, Zte, 2.5)
    gtr, gte = vote_links(A, B, seed, maps=30, size=8, passes=100)
    allZ = np.vstack([A, B])
    D = np.sqrt(((allZ[:, None] - allZ[None]) ** 2).sum(2))
    n = len(A)
    same = gtr[:, None] == gtr[None]
    iu = np.triu_indices(n, 1)
    h = np.median(D[iu][same[iu]])
    K = np.exp(-(D[n:, :n] ** 2) / (2 * h * h))
    G = int(gtr.max()) + 1
    cnt = np.bincount(gtr, minlength=G).astype(float)
    W = K @ (np.eye(G)[gtr] / cnt)
    return gtr, W.argmax(1)
```

```
mean 0.8634, best so far 0.9009 on the same seeds: -0.0375 (standard error 0.0070; children better / worse: 6 / 37)
  rqa       0.6296  (-0.0243)
  autocorr  0.8542  (-0.0451)
  spectr    0.9468  (-0.0428)
  mix       0.9444  (-0.0440)
  tsfresh   0.9421  (-0.0312)
time 25.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the idea: run vote_links (30 short robust maps, 8x8) to get training groups, then reassign test rows by a Gaussian kernel on quantile-normalized features with bandwidth set to the median of within-group training Euclidean distances, weighting each group's vote by its training-row count. Verified on three folds of "mix" (norm kernel: 0.94/0.96/0.90 vs baseline 1.00/0.98/1.00), then scored: mean 0.8634 vs best 0.9009, -0.0375 (se 0.0070), worse on 37/43 children and on every one of the five feature sets. Clearly worse; not rescued. Likely reason: the median within-group distance in the clipped quantile space is small, so the kernel is dominated by the nearest training neighbours and effectively discards the map-based co-association structure; a raw kernel-weighted vote also lets large groups win unless heavily normalized, and the vote_links spectral embedding + k-means placement is already a better-calibrated test assignment. (Whether a larger data-driven bandwidth or neighbour-count weighting would recover the gap was not tested — guess.)
