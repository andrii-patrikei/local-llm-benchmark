# Random subspace projection per map

Inside each of the 30 map trainings, randomly select 18 of the 27 features (using the map seed, with replacement across maps so each map sees a different subset). Train the robust map on the 18-feature subspace for that map. Build co-association matrices from the subspace maps and average all 30 as before.

Why: Different feature subsets force each map to emphasize different discriminative dimensions, increasing ensemble diversity and making the co-association matrix more robust to noisy or redundant features, especially on weak sets like rqa.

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
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python test subspace vote on autocorr, one fold, vs best

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, hits, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    p, maps = Ztr.shape[1], 30
    rng = np.random.default_rng(7 * seed + 1)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        cols = rng.choice(p, 18, replace=False)
        Zs, Ts = Ztr[:, cols], Zte[:, cols]
        W = train_map(Zs, 1000 * seed + i, 8, passes=100)
        a, b = dist(Zs, W).argmin(1), dist(Ts, W).argmin(1)
        C = links(Zs, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

# check on one set, one seed, one fold, and compare with best
X, y, child = load("autocorr")
te = folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
A, B = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(A, B, 1)
print("subspace time", round(time.time() - t0, 1), "groups:", len(set(gtr) | set(gte)))
print("subspace acc:", hits(gtr, gte, y[tr], y[te]).mean())

import best
t0 = time.time()
gtr2, gte2 = best.cluster(A, B, 1)
print("best time", round(time.time() - t0, 1), "best acc:", hits(gtr2, gte2, y[tr], y[te]).mean())

```

```
script: scripts/step01.py
exit code: 0   time: 3.15 s
--- stdout ---
subspace time 1.3 groups: 7
subspace acc: 0.9166666666666666
best time 1.8 best acc: 0.9375

```

## run_python score subspace version on rqa+autocorr seed 1

```python
import time
import numpy as np
import sys
sys.path.insert(0, ".")
from movement_lab import score

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    p, maps = Ztr.shape[1], 30
    rng = np.random.default_rng(7 * seed + 1)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        cols = rng.choice(p, 18, replace=False)
        Zs, Ts = Ztr[:, cols], Zte[:, cols]
        W = train_map(Zs, 1000 * seed + i, 8, passes=100)
        a, b = dist(Zs, W).argmin(1), dist(Ts, W).argmin(1)
        C = links(Zs, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS  # noqa
t0 = time.time()
r = score(cluster, sets=("rqa", "autocorr"), seeds=(1,))
print({k: round(v, 4) for k, v in r.items()}, "time", round(time.time() - t0, 1))

```

```
script: scripts/step02.py
exit code: 0   time: 10.91 s
--- stdout ---
{'rqa': 0.5972, 'autocorr': 0.9097, 'mean': 0.7535} time 10.8

```

## run_python best method on rqa+autocorr seed 1 for comparison

```python
import time
import numpy as np
import sys, os
sys.path.insert(0, os.getcwd())
from movement_lab import score
import best
t0 = time.time()
r = score(best.cluster, sets=("rqa", "autocorr"), seeds=(1,))
print({k: round(v, 4) for k, v in r.items()}, "time", round(time.time() - t0, 1))

```

```
script: scripts/step03.py
exit code: 0   time: 16.3 s
--- stdout ---
{'rqa': 0.6319, 'autocorr': 0.8981, 'mean': 0.765} time 16.2

```

## score random 18-of-27 feature subspace per map in vote_links ensemble

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    p, maps = Ztr.shape[1], 30
    rng = np.random.default_rng(7 * seed + 1)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        cols = rng.choice(p, 18, replace=False)
        Zs, Ts = Ztr[:, cols], Zte[:, cols]
        W = train_map(Zs, 1000 * seed + i, 8, passes=100)
        a, b = dist(Zs, W).argmin(1), dist(Ts, W).argmin(1)
        C = links(Zs, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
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
mean 0.8817, best so far 0.8944 on the same seeds: -0.0127 (standard error 0.0033; children better / worse: 12 / 30)
  rqa       0.5868  (-0.0509)
  autocorr  0.9086  (+0.0023)
  spectr    0.9792  (-0.0023)
  mix       0.9711  (-0.0069)
  tsfresh   0.9630  (-0.0058)
time 20.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built a modified vote_links ensemble where each of the 30 robust maps trains on a random 18-of-27 feature subspace (drawn per map with numpy default_rng seeded from the map seed), with co-association matrices built and averaged in each subspace as before. Scorer result: mean 0.8817 vs best 0.8944 (-0.0127, SE 0.0033, 12/30 children better), i.e. clearly worse. Per-set: rqa -0.051, autocorr +0.002, spectr -0.002, mix -0.007, tsfresh -0.006. The only gain was on autocorr, where the ensemble diversity helped marginally; the big loss on rqa shows that when features are individually weak, dropping 9 of 27 per map destroys more signal than the added diversity recovers — random subsampling hurts exactly where the idea expected to help. Did not attempt further fixes.
