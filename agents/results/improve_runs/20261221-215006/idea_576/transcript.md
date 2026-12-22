# Feature-wise Gaussian rank transform before qnorm

Before calling _qnorm, apply a per-feature Gaussian rank transform: for each column j, replace each value with Φ⁻¹((rank_j + 0.5) / N), where rank_j is the rank within column j across all 432 training rows and Φ⁻¹ is the inverse standard normal CDF. Then pass the transformed matrix to _qnorm with clip=2.5 as before.

Why: The Gaussian rank transform maps each feature to an exactly standard normal distribution before quantile normalization, removing the heavy-tail skew that distorts Manhattan distances in the map training step, while preserving the rank ordering that carries task signal.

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

## run_python Check whether gaussian-rank-before-qnorm changes anything vs the current best

```python
import time
import numpy as np
import movement_lab as ml
from best import _qnorm, _quantile_table, cluster as best_cluster
from movement_lab import vote_links

def gauss_rank(Ztr, Zte):
    """Per-feature Gaussian rank transform: value -> Phi^-1((rank+0.5)/N)."""
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Gtr = np.empty_like(Ztr); Gte = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Gtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Gte[:, j] = tab[pos]
    return Gtr, Gte

def cluster_idea(Ztr, Zte, seed):
    Ztr, Zte = gauss_rank(Ztr, Zte)          # the proposed new step
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)         # as before
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, child = ml.load("autocorr")
te = ml.folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
A, B = ml.standardize(X[tr], X[te])
print("shapes:", A.shape, B.shape)

# decisive check: are the inputs vote_links receives bit-identical?
A1, B1 = _qnorm(A, B, 2.5)
G, Gt = gauss_rank(A, B)
A2, B2 = _qnorm(G, Gt, 2.5)
print("preprocessed bitwise equal:", np.array_equal(A1, A2), np.array_equal(B1, B2))
print("max abs diff:", float(np.abs(A1 - A2).max()), float(np.abs(B1 - B2).max()))

# one full run of each
t0 = time.time(); g1 = best_cluster(A, B, 1); t1 = time.time()
g2 = cluster_idea(A, B, 1); t2 = time.time()
print("returned groups equal:", np.array_equal(g1[0], g2[0]) and np.array_equal(g1[1], g2[1]))
print("n groups idea:", len(set(g2[0].tolist()) | set(g2[1].tolist())))
print("time best / idea (s):", round(t1 - t0, 1), round(t2 - t1, 1))
```

```
script: scripts/step01.py
exit code: 0   time: 4.23 s
--- stdout ---
shapes: (384, 27) (48, 27)
preprocessed bitwise equal: True True
max abs diff: 0.0 0.0
returned groups equal: True
n groups idea: 7
time best / idea (s): 2.0 2.2

```

## score Gaussian rank transform applied before qnorm (expected to be a no-op: qnorm already is that transform)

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


def _gauss_rank(Ztr, Zte):
    """Per-feature Gaussian rank transform: value -> Phi^-1((rank+0.5)/N)."""
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Gtr = np.empty_like(Ztr)
    Gte = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Gtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Gte[:, j] = tab[pos]
    return Gtr, Gte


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
    Ztr, Zte = _gauss_rank(Ztr, Zte)      # new step: Gaussian rank transform
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)      # as before
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.9009, best so far 0.9009 on the same seeds: +0.0000 (standard error 0.0000; children better / worse: 0 / 0)
  rqa       0.6539  (+0.0000)
  autocorr  0.8993  (+0.0000)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 27.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed pipeline: per-feature Gaussian rank transform (value -> Φ⁻¹((rank+0.5)/N)) applied to Ztr/Zte before _qnorm(clip=2.5), then vote_links(maps=30, size=8, passes=100) as in best.py.

Score: mean 0.9009, +0.0000 on all five sets (rqa 0.6539, autocorr 0.8993, spectr 0.9896, mix 0.9884, tsfresh 0.9734), 0 children better / 0 worse — exactly the current best.

Reason (verified, not a guess): the idea is a mathematical no-op. The current best's _qnorm already IS the Gaussian rank transform — it replaces each column by tab[ranks] with tab[r] = Φ⁻¹((r+0.5)/N), the same formula, and only adds a ±2.5 clip. A Gaussian rank transform is strictly monotone per column, so the ranks _qnorm recomputes from the transformed data are identical to the original ranks, and its output is reproduced bit-for-bit. I confirmed this directly on one fold: the preprocessed matrices and the returned groups are bitwise equal to best.py's (max abs diff 0.0). The heavy-tail skew the idea targets is already removed by the existing qnorm step, so there is nothing left for the extra transform to do. Not rescued with other ideas; the clip value (2.5) is the only real knob here, and changing it would be a different idea.
