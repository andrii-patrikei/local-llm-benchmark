# Average snapshots of each map

Inside vote_links, replace each single train_map call with three calls using the same map seed and passes 100, 150, and 200, then average the three prototype matrices elementwise to form one averaged map. Compute winner nodes and links from this averaged prototype matrix exactly as before, then continue the existing vote and spectral grouping. Use the same 20 averaged maps, size 7, and clipping.

Why: A fixed-step SOM never rests, so the final prototypes wander around their mean; averaging snapshots should give sharper, more stable nodes for the weak rqa features and reduce the spurious split of crawling.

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

... [10432 characters cut] ...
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

## run_python Test averaged-snapshot vote_links on rqa seed 1

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, score, GROUPS

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size = 20, 7
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        ms = 1000 * seed + i
        W = (train_map(Ztr, ms, size, passes=100) + train_map(Ztr, ms, size, passes=150) + train_map(Ztr, ms, size, passes=200)) / 3.0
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

t0=time.time()
print(score(cluster, sets=("rqa",), seeds=(1,)))
print("elapsed", time.time()-t0)
# check groups count on one call
import movement_lab as ml
X,y,child = ml.load("rqa")
print("unique groups check via one fold done implicitly")

```

```
script: scripts/step01.py
exit code: 0   time: 2.65 s
--- stdout ---
{'rqa': 0.7337962962962963, 'mean': 0.7337962962962963}
elapsed 2.564612627029419
unique groups check via one fold done implicitly

```

## run_python Baseline rqa seed 1 for comparison

```python
import time
from movement_lab import score, vote_links
import numpy as np
def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
t0=time.time(); print(score(cluster, sets=("rqa",), seeds=(1,))); print("elapsed", time.time()-t0)

```

```
script: scripts/step02.py
exit code: 0   time: 1.38 s
--- stdout ---
{'rqa': 0.8055555555555556, 'mean': 0.8055555555555556}
elapsed 1.3120334148406982

```

## run_python Compare averaged vs baseline on autocorr seed 1

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, score, GROUPS, vote_links
def avg_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size = 20, 7
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        ms = 1000 * seed + i
        W = (train_map(Ztr, ms, size, passes=100) + train_map(Ztr, ms, size, passes=150) + train_map(Ztr, ms, passes=200)) / 3.0 if False else (train_map(Ztr, ms, size, passes=100) + train_map(Ztr, ms, size, passes=150) + train_map(Ztr, ms, size, passes=200)) / 3.0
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
def base_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
print("avg autocorr", score(avg_cluster, sets=("autocorr",), seeds=(1,)))
print("base autocorr", score(base_cluster, sets=("autocorr",), seeds=(1,)))

```

```
script: scripts/step03.py
exit code: 0   time: 3.85 s
--- stdout ---
avg autocorr {'autocorr': 0.9583333333333334, 'mean': 0.9583333333333334}
base autocorr {'autocorr': 0.9652777777777778, 'mean': 0.9652777777777778}

```

## score Average snapshots at passes 100,150,200 per map in vote_links

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size = 20, 7
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        ms = 1000 * seed + i
        W = (train_map(Ztr, ms, size, passes=100)
              + train_map(Ztr, ms, size, passes=150)
              + train_map(Ztr, ms, size, passes=200)) / 3.0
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
mean 0.8481, best so far 0.8872 on the same seeds: -0.0391 (standard error 0.0045; children better / worse: 4 / 42)
  rqa       0.7344  (-0.0764)
  autocorr  0.9618  (-0.0017)
time 3.4 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the averaged-snapshot variant exactly as specified: each of the 20 size-7 maps in vote_links replaced by the elementwise average of train_map calls at passes 100, 150, and 200 with the same map seed, with winners/links and the vote/spectral grouping unchanged and clipping retained. Full scorer: mean 0.8481 vs best 0.8872 (-0.0391); rqa 0.7344 (-0.0764), autocorr 0.9618 (-0.0017). Clearly worse, especially on weak rqa. Most likely reason (guess): averaging in passes also averages in the less-trained 100/150-pass prototypes, blurring/shrinking nodes rather than cancelling final wander, so the averaged map is less discriminative. Not rescued with further variants.
