# Larger ensemble with fewer passes each

Keep quantile normalization at clip=2.5 and map size at 8x8, but change vote_links to use maps=60 and passes=50 instead of maps=30 and passes=100. The total work is 3000 map-passes either way, but each individual map sees fewer training steps so its prototypes are more spread apart across random initializations. All other parameters (alpha schedule, robust distance, link reading) stay identical.

Why: More maps with less individual convergence produce greater diversity in the co-association matrices; since 30 maps already stabilize, the marginal gain from 31-60 maps at lower convergence adds more independent views than more passes on the same 30 maps.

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

## run_python check timing and group count of maps=60, passes=50 vs current best

```python
import time, numpy as np
from movement_lab import score, vote_links, load, standardize
import best

def cluster_60_50(Ztr, Zte, seed):
    Ztr, Zte = best._qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=60, size=8, passes=50)

X, y, ch = load("mix")
tr = np.arange(len(y))
Ztr, Zte = standardize(X, X)
t0 = time.time()
gtr, gte = cluster_60_50(Ztr[:380], Ztr[380:], 1)
print("60x50 time", round(time.time()-t0,1), "groups", len(set(gtr)), len(set(gte)))
t0 = time.time()
gtr2, gte2 = best.cluster(Ztr[:380], Ztr[380:], 1)
print("30x100 time", round(time.time()-t0,1), "groups", len(set(gtr2)))
```

```
script: scripts/step01.py
exit code: 0   time: 4.32 s
--- stdout ---
60x50 time 2.2 groups 7 7
30x100 time 2.0 groups 7

```

## run_python local head-to-head on two feature sets, 2 seeds

```python
import os
os.environ["SOM_THREADS"] = "4"
import numpy as np
from movement_lab import score, vote_links
import best

def cluster_60_50(Ztr, Zte, seed):
    Ztr, Zte = best._qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=60, size=8, passes=50)

a = score(best.cluster, sets=("mix","autocorr"), seeds=(0,1), jobs=4)
b = score(cluster_60_50, sets=("mix","autocorr"), seeds=(0,1), jobs=4)
print("best  30x100:", {k: round(v,4) for k,v in a.items()})
print("60x50       :", {k: round(v,4) for k,v in b.items()})
```

```
script: scripts/step02.py
exit code: 0   time: 39.03 s
--- stdout ---
best  30x100: {'mix': 0.9884, 'autocorr': 0.897, 'mean': 0.9427}
60x50       : {'mix': 0.9838, 'autocorr': 0.9028, 'mean': 0.9433}

```

## score Same quantile norm + 8x8 vote_links ensemble, but 60 maps x 50 passes instead of 30 x 100 (same total work, more diverse maps).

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
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=60, size=8, passes=50)
```

```
mean 0.9000, best so far 0.9009 on the same seeds: -0.0009 (standard error 0.0017; children better / worse: 15 / 17)
  rqa       0.6632  (+0.0093)
  autocorr  0.8993  (+0.0000)
  spectr    0.9873  (-0.0023)
  mix       0.9838  (-0.0046)
  tsfresh   0.9664  (-0.0069)
time 30.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the current best method (quantile normalization at clip=2.5, then vote_links with an 8x8 hexagonal robust map ensemble) with the ensemble budget rebalanced to maps=60, passes=50 (same 3000 map-passes total, but each map sees fewer training steps, so its prototypes stay more spread apart across initializations). All other parameters (alpha schedule, Manhattan/robust distance, link reading, spectral cut into 7 groups) untouched.

Scores (fixed scorer, same seeds as best): mean 0.9000 vs best 0.9009, difference -0.0009 with standard error 0.0017, children better/worse 15/17. Per set: rqa +0.0093, autocorr 0.0000, spectr -0.0023, mix -0.0046, tsfresh -0.0069. A local head-to-head on two sets (mix, autocorr, 2 seeds) also showed a difference of only +0.0006. So the change is a statistical tie: it neither helps nor clearly hurts, and the ensemble has already saturated at 30 maps.

Most likely reason: with 8x8 = 64 nodes and only ~50 passes over ~380 rows, individual maps are far from converged, so their link matrices are noisy rather than merely diverse; averaging more noisy views does not add independent information, and the weak rqa set (where diversity might matter) is the only one that improved. Guess: the co-association matrices are dominated by the same data structure, so extra maps add little regardless of passes. I did not test intermediate settings (e.g. 45 maps x 70 passes).
