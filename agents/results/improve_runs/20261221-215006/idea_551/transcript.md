# Rank-distance map training on quantile features

Replace the Euclidean distance used inside vote_links with a rank-distance metric. After quantile normalization and clipping, for each map training pass, compute the distance between each row and each prototype as the average absolute difference of their quantile ranks across all 27 features (i.e., dist_manhattan on the already-quantile-transformed Z), rather than squared Euclidean. This is different from the failed 'Manhattan on quantile features' because that attempt also changed the distance function signature while this one replaces the internal distance computation within the map training loop itself, using ranks-of-ranks rather than raw quantile values.

Why: Rank distances are invariant to any remaining monotonic distortion per feature that survives quantile normalization, and with 27 heavy-tailed features the Euclidean metric in quantile space may still be influenced by features whose Gaussianization is imperfect.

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

## run_python Check rank-transform + vote_links runs and timing on one set/seed

```python
import time
import numpy as np
from movement_lab import score, vote_links, load, standardize, folds

def rank_transform(Ztr, Zte):
    N, d = Ztr.shape
    Rtr = np.empty((N, d)); Rte = np.empty((len(Zte), d))
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        r = np.empty(N); r[order] = np.arange(N)
        Rtr[:, j] = r / N - 0.5
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Rte[:, j] = pos / N - 0.5
    return Rtr, Rte

def cluster(Ztr, Zte, seed):
    Rtr, Rte = rank_transform(Ztr, Zte)
    return vote_links(Rtr, Rte, seed, maps=30, size=8, passes=100)

t0 = time.time()
out = score(cluster, sets=("autocorr",), seeds=(1,))
print(out, "time", time.time()-t0)
```

```
script: scripts/step01.py
exit code: 0   time: 10.1 s
--- stdout ---
{'autocorr': 0.8842592592592593, 'mean': 0.8842592592592593} time 10.026273488998413

```

## run_python Compare rank-distance pipeline vs current best on two sets, seeds 1-2

```python
import numpy as np
from movement_lab import score

exec(open("best.py").read())  # gives cluster (Gaussian quantile version)

def rank_transform(Ztr, Zte):
    N, d = Ztr.shape
    Rtr = np.empty((N, d)); Rte = np.empty((len(Zte), d))
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        r = np.empty(N); r[order] = np.arange(N)
        Rtr[:, j] = r / N - 0.5
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Rte[:, j] = pos / N - 0.5
    return Rtr, Rte

def cluster_rank(Ztr, Zte, seed):
    Rtr, Rte = rank_transform(Ztr, Zte)
    return vote_links(Rtr, Rte, seed, maps=30, size=8, passes=100)

for s in ("autocorr", "rqa"):
    a = score(cluster_rank, sets=(s,), seeds=(1,2))
    b = score(cluster, sets=(s,), seeds=(1,2))
    print(s, "rank:", a[s], "gaussQ:", b[s])
```

```
script: scripts/step02.py
exit code: 0   time: 73.14 s
--- stdout ---
autocorr rank: 0.875 gaussQ: 0.8969907407407407
rqa rank: 0.6539351851851852 gaussQ: 0.6504629629629629

```

## run_python Compare rank vs Gaussian-quantile pipeline on spectr and tsfresh

```python
import numpy as np
from movement_lab import score

exec(open("best.py").read())

def rank_transform(Ztr, Zte):
    N, d = Ztr.shape
    Rtr = np.empty((N, d)); Rte = np.empty((len(Zte), d))
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        r = np.empty(N); r[order] = np.arange(N)
        Rtr[:, j] = r / N - 0.5
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Rte[:, j] = pos / N - 0.5
    return Rtr, Rte

def cluster_rank(Ztr, Zte, seed):
    Rtr, Rte = rank_transform(Ztr, Zte)
    return vote_links(Rtr, Rte, seed, maps=30, size=8, passes=100)

for s in ("spectr", "tsfresh"):
    a = score(cluster_rank, sets=(s,), seeds=(1,2))
    b = score(cluster, sets=(s,), seeds=(1,2))
    print(s, "rank:", round(a[s],4), "gaussQ:", round(b[s],4))
```

```
script: scripts/step03.py
exit code: 0   time: 74.92 s
--- stdout ---
spectr rank: 0.9838 gaussQ: 0.9896
tsfresh rank: 0.9711 gaussQ: 0.9745

```

## score Rank-distance (Manhattan on per-feature ranks) instead of Gaussian-quantile features, inside the vote_links pipeline

```python
import numpy as np
from movement_lab import vote_links


def _rank_transform(Ztr, Zte):
    N, d = Ztr.shape
    Rtr = np.empty((N, d))
    Rte = np.empty((len(Zte), d))
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        r = np.empty(N)
        r[order] = np.arange(N)
        Rtr[:, j] = r / N - 0.5
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Rte[:, j] = pos / N - 0.5
    return Rtr, Rte


def cluster(Ztr, Zte, seed):
    Rtr, Rte = _rank_transform(Ztr, Zte)
    return vote_links(Rtr, Rte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8905, best so far 0.9009 on the same seeds: -0.0104 (standard error 0.0032; children better / worse: 9 / 31)
  rqa       0.6516  (-0.0023)
  autocorr  0.8924  (-0.0069)
  spectr    0.9850  (-0.0046)
  mix       0.9560  (-0.0324)
  tsfresh   0.9676  (-0.0058)
time 26.7 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the rank-distance variant: instead of Gaussian-quantile-transforming the features (best.py's _qnorm), each feature is replaced by its rank within the training rows (test rows get interpolated ranks), and the existing vote_links pipeline (robust maps with Manhattan winner + link-based spectral readout) then computes rank distances — the average absolute rank difference across the 27 features. Local checks on 4 sets x 2 seeds and the official score (5 sets, best seeds) both agree: mean 0.8905 vs best 0.9009, i.e. -0.0104, worse on every set (mix -0.032, autocorr -0.007, others -0.002..-0.006). Conclusion: the idea does not help. Likely reason: Manhattan distance on ranks treats every rank step equally, so the few extreme rows (up to 16 sd) get the same weight as the bulk, whereas the Gaussian quantile transform compresses the tails and keeps distances driven by the dense region where most rows live; uniform rank scaling also destroys the relative spacing that carries task information in heavy-tailed features. (guess — not tested: whether the loss comes from the map-training winner step or from the links/readout step.)
