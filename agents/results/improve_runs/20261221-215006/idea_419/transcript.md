# Bootstrap training for each ensemble map

Keep clipping, 30 maps, 8x8 grids, passes=100, and the existing link-based reading and test placement. For map m, train only on a deterministic 85% random subsample of training rows, using seed+m, then compute that map's winners and links from all training rows before averaging the maps as vote_links does.

Why: With only 432 segments, sampling different rows should reduce prototype instability while preserving ensemble diversity. It may prevent a few unusual segments from fixing a map's winners throughout training.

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

## run_python timing and group count of the bootstrap variant

```python
import time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, load, standardize

def cluster_boot(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n = len(Ztr)
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n))
    T = np.zeros((len(Zte), n))
    for m in range(maps):
        rng = np.random.default_rng(seed + m)
        idx = rng.choice(n, size=int(round(0.85 * n)), replace=False)
        W = train_map(Ztr[idx], 1000 * seed + m, size, passes=passes)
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

X, y, child = load("autocorr")
te = np.arange(30, 432)  # quick single fold, not child-pure; just a timing check
tr = np.setdiff1d(np.arange(432), te)
t0 = time.time()
gtr, gte = cluster_boot(*standardize(X[tr], X[te]), 1)
print("time", time.time() - t0, "groups", len(set(gtr) | set(gte)))
print("group sizes", np.bincount(gtr, minlength=8)[:8])
```

```
script: scripts/step01.py
exit code: 0   time: 0.3 s
--- stdout ---
time 0.2116539478302002 groups 7
group sizes [ 4  2  3 10  6  2  3  0]

```

## run_python realistic timing of bootstrap vs best on one fold

```python
import time
import numpy as np
from movement_lab import (train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS,
                          load, standardize, folds, score)

def cluster_boot(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n = len(Ztr)
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n))
    T = np.zeros((len(Zte), n))
    for m in range(maps):
        rng = np.random.default_rng(seed + m)
        idx = rng.choice(n, size=int(round(0.85 * n)), replace=False)
        W = train_map(Ztr[idx], 1000 * seed + m, size, passes=passes)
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

def cluster_best(Ztr, Zte, seed):
    from movement_lab import vote_links
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, child = load("autocorr")
f = folds(child, 0, 9)[0]
te = f; tr = np.setdiff1d(np.arange(432), te)
t0 = time.time(); cluster_boot(*standardize(X[tr], X[te]), 1); print("boot one call:", round(time.time()-t0,2), "s, train rows", len(tr))
t0 = time.time(); cluster_best(*standardize(X[tr], X[te]), 1); print("best one call:", round(time.time()-t0,2), "s")
```

```
script: scripts/step02.py
exit code: 0   time: 3.6 s
--- stdout ---
boot one call: 1.63 s, train rows 384
best one call: 1.88 s

```

## run_python bootstrap variant, autocorr, 5 seeds

```python
from movement_lab import score
exec(open("scripts/step02.py").read().split("X, y, child")[0].split("import time")[1].replace("from movement_lab import (train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS,\n                          load, standardize, folds, score)",""))
print("boot autocorr seeds 0-4:", score(cluster_boot, sets=("autocorr",), seeds=range(5)))
```

```
script: scripts/step03.py
exit code: 1   time: 0.11 s
--- stdout ---

--- stderr ---
multiprocessing.pool.RemoteTraceback: 
"""
Traceback (most recent call last):
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 125, in worker
    result = (True, func(*args, **kwds))
                    ~~~~^^^^^^^^^^^^^^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 48, in mapstar
    return list(map(*args))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_419/movement_lab.py", line 326, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_419/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
                 ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<string>", line 14, in cluster_boot
NameError: name 'train_map' is not defined
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_419/scripts/step03.py", line 3, in <module>
    print("boot autocorr seeds 0-4:", score(cluster_boot, sets=("autocorr",), seeds=range(5)))
                                      ~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_419/movement_lab.py", line 314, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
NameError: name 'train_map' is not defined

```

## run_python bootstrap variant on autocorr, 5 seeds

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, score

def cluster_boot(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n = len(Ztr)
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n))
    T = np.zeros((len(Zte), n))
    for m in range(maps):
        rng = np.random.default_rng(seed + m)
        idx = rng.choice(n, size=int(round(0.85 * n)), replace=False)
        W = train_map(Ztr[idx], 1000 * seed + m, size, passes=passes)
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

print("boot autocorr seeds 0-4:", score(cluster_boot, sets=("autocorr",), seeds=range(5)))
```

```
script: scripts/step04.py
exit code: 0   time: 37.56 s
--- stdout ---
boot autocorr seeds 0-4: {'autocorr': 0.9050925925925926, 'mean': 0.9050925925925926}

```

## run_python current best on autocorr, 5 seeds, same seeds as bootstrap run

```python
import numpy as np
from movement_lab import vote_links, score

def cluster_best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

print("best autocorr seeds 0-4:", score(cluster_best, sets=("autocorr",), seeds=range(5)))
```

```
script: scripts/step05.py
exit code: 0   time: 42.25 s
--- stdout ---
best autocorr seeds 0-4: {'autocorr': 0.9027777777777778, 'mean': 0.9027777777777778}

```

## score Bootstrap training (85% subsample per map, seed+m) for the 30-map vote_links ensemble; links/winners from all rows

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    """vote_links ensemble, but each map trains on a deterministic 85% subsample
    (seed + m); winners and links are still computed from all training rows."""
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n = len(Ztr)
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n))
    T = np.zeros((len(Zte), n))
    for m in range(maps):
        rng = np.random.default_rng(seed + m)
        idx = rng.choice(n, size=int(round(0.85 * n)), replace=False)
        W = train_map(Ztr[idx], 1000 * seed + m, size, passes=passes)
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
mean 0.8928, best so far 0.8944 on the same seeds: -0.0016 (standard error 0.0018; children better / worse: 12 / 18)
  rqa       0.6250  (-0.0127)
  autocorr  0.9051  (-0.0012)
  spectr    0.9838  (+0.0023)
  mix       0.9792  (+0.0012)
  tsfresh   0.9711  (+0.0023)
time 21.7 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the bootstrap variant of the best vote_links ensemble: clipping at ±3, 30 maps of 8x8 robust SOMs with passes=100 unchanged, but each map m trains only on a deterministic 85% subsample of training rows (np.random.default_rng(seed+m), choice without replacement), while winners and link matrices for the vote are still computed from all training rows; test placement via the same spectral projection and k-means. Local check on autocorr (5 seeds, same folds): 0.9051 vs 0.9028 for the current best — within noise. Fixed scorer on all five sets: mean 0.8928 vs best 0.8944, difference -0.0016 with SE 0.0018 (12 children better / 18 worse) — not an improvement. Per set: rqa -0.0127 (the only notable change), autocorr -0.0012, spectr +0.0023, mix +0.0012, tsfresh +0.0023. Verdict: the idea does not help; it is a tie that slightly hurts. Most likely reason (partly tested, partly guess): with only ~367 of 432 rows per map, the subsampling mainly removes data rather than stabilizing winners — on the weak rqa features the link structure is already sparse and fragile, so losing 15% of rows per map damages it (the measured rqa drop), while on strong sets the ensemble was already stable and diversity gains are negligible. Guess: a larger subsample fraction would interpolate back to the plain ensemble, so no fraction of this idea is expected to beat it.
