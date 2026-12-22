# Ensemble with varying alpha decay schedules

Instead of all 30 maps using the same alpha=(0.05, 0.01), assign each map m a different decay schedule. For map m, set alpha_start = 0.05 * (0.5 + 0.02 * m) and alpha_end = 0.01 * (0.5 + 0.02 * m), so maps range from alpha=(0.025, 0.005) to alpha=(0.085, 0.017). All other settings (size=8, passes=100, clipping at ±3, co-association averaging) stay identical. The varying learning rates create diverse prototype convergence paths that enrich the co-association matrix diversity.

Why: The alpha schedule controls how prototypes adapt and how quickly they converge. Different decay rates mean different maps explore different prototype configurations, producing more diverse and informative co-association matrices than random initialization alone.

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

## run_python Test the alpha-schedule vote on autocorr, seed 1

```python
import numpy as np, time
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS, score

def vote_alpha(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        f = 0.5 + 0.02 * i
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes,
                      alpha=(0.05 * f, 0.01 * f))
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
out = score(lambda Ztr,Zte,s: vote_alpha(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), s), sets=("autocorr",), seeds=(1,))
print("alpha-variant:", out, "time %.1f s" % (time.time()-t0))
```

```
script: scripts/step01.py
exit code: 0   time: 9.16 s
--- stdout ---
alpha-variant: {'autocorr': 0.9074074074074074, 'mean': 0.9074074074074074} time 9.1 s

```

## run_python Baseline on autocorr seed 1 for comparison

```python
import numpy as np, time
from movement_lab import score, vote_links

def base(Ztr,Zte,seed):
    return vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

t0=time.time()
print("baseline:", score(base, sets=("autocorr",), seeds=(1,)), "%.1fs"%(time.time()-t0))
```

```
script: scripts/step02.py
exit code: 0   time: 9.91 s
--- stdout ---
baseline: {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481} 9.8s

```

## score 30 maps with per-map alpha schedules (0.05..0.085 start, 0.01..0.017 end) instead of one shared alpha

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    maps, size, passes = 30, 8, 100
    for i in range(maps):
        f = 0.5 + 0.02 * i
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes,
                      alpha=(0.05 * f, 0.01 * f))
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
mean 0.8905, best so far 0.8944 on the same seeds: -0.0039 (standard error 0.0019; children better / worse: 9 / 23)
  rqa       0.6192  (-0.0185)
  autocorr  0.9028  (-0.0035)
  spectr    0.9815  (+0.0000)
  mix       0.9769  (-0.0012)
  tsfresh   0.9722  (+0.0035)
time 23.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built an ensemble of 30 robust 8x8 maps (100 passes, ±3 clipping) where each map m got its own learning-rate schedule alpha=(0.05f, 0.01f) with f=0.5+0.02m (f from 0.5 to 1.08), instead of the shared alpha=(0.05, 0.01), then co-association averaging, spectral embedding and k-means as in vote_links. Fixed scorer: mean 0.8905 vs best 0.8944 (-0.0039, better/worse children 9/23); gains were nil on spectr/mix/tsfresh and a clear loss on rqa (-0.0185). The idea fails. Likely reason: the low-alpha maps (f=0.5, alpha_end=0.005) adapt too little in 100 passes, so their nodes stay close to the random initial sample and their link matrices are near-noise, diluting the co-association matrix — most damaging on the weak rqa features. A single-seed autocorr check suggested +0.009 but that was within seed noise.
