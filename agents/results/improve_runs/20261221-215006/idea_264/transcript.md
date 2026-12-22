# Clip after robust winsorization

Replace the fixed clip by training-column winsorization: for each of the 27 columns, set the lower and upper cutoffs to the 2nd and 98th percentiles of Ztr, clip both Ztr and Zte to those cutoffs, and then call the existing vote_links unchanged.

Why: Fixed standard-deviation cutoffs treat skewed and symmetric heavy tails alike, while these cutoffs bound each feature by its actual training tail. This preserves the dense task-defining region and limits individual 16-sd values for every feature set.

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

## run_python check winsorized cluster runs, timing, group count

```python
import time, numpy as np
from movement_lab import load, standardize, score

def cluster(Ztr, Zte, seed):
    lo = np.percentile(Ztr, 2, axis=0)
    hi = np.percentile(Ztr, 98, axis=0)
    Ztr = np.clip(Ztr, lo, hi)
    Zte = np.clip(Zte, lo, hi)
    from movement_lab import vote_links
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, child = load("autocorr")
tr = np.arange(len(y))
t0 = time.time()
Ztr, Zte = standardize(X[:400], X[400:])
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time()-t0, "groups", len(set(gtr)), len(set(gte)))
print("clip range example:", np.percentile(Ztr[:,0],[2,50,98]))
```

```
script: scripts/step01.py
exit code: 0   time: 2.22 s
--- stdout ---
time 2.1270549297332764 groups 7 7
clip range example: [-1.35452379 -0.3130059   2.16811851]

```

## run_python compare winsorization vs fixed clip on two sets, 3 seeds

```python
import numpy as np
from movement_lab import score, vote_links

def wins(Ztr, Zte, seed):
    lo = np.percentile(Ztr, 2, axis=0); hi = np.percentile(Ztr, 98, axis=0)
    return vote_links(np.clip(Ztr, lo, hi), np.clip(Zte, lo, hi), seed, maps=30, size=8, passes=100)

def fixed(Ztr, Zte, seed):
    return vote_links(np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3), seed, maps=30, size=8, passes=100)

print("wins:", score(wins, sets=("autocorr","rqa"), seeds=range(3)))
print("fixed:", score(fixed, sets=("autocorr","rqa"), seeds=range(3)))
```

```
script: scripts/step02.py
exit code: 0   time: 114.57 s
--- stdout ---
wins: {'autocorr': 0.9027777777777778, 'rqa': 0.6319444444444444, 'mean': 0.7673611111111112}
fixed: {'autocorr': 0.9012345679012346, 'rqa': 0.6381172839506173, 'mean': 0.7696759259259259}

```

## score winsorize at 2nd/98th percentiles of Ztr instead of fixed ±3 clip, vote_links unchanged

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    lo = np.percentile(Ztr, 2, axis=0)
    hi = np.percentile(Ztr, 98, axis=0)
    Ztr, Zte = np.clip(Ztr, lo, hi), np.clip(Zte, lo, hi)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8942, best so far 0.8944 on the same seeds: -0.0002 (standard error 0.0019; children better / worse: 17 / 16)
  rqa       0.6389  (+0.0012)
  autocorr  0.9028  (-0.0035)
  spectr    0.9815  (+0.0000)
  mix       0.9780  (+0.0000)
  tsfresh   0.9699  (+0.0012)
time 36.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: replaced the fixed ±3 sd clip in the best method (30-map vote_links, size 8) with per-column training winsorization at the 2nd/98th percentiles of Ztr, clipping Zte with the same cutoffs, then vote_links unchanged. Verified it runs (7 groups, ~2 s per call), compared locally on autocorr/rqa, then scored with 5 seeds on all five sets. Result: mean 0.8942 vs current best 0.8944 (difference -0.0002, SE 0.0019, 17/16 children better/worse) — a statistical tie, no improvement. Likely reason: vote_links already uses Manhattan distances and the robust map's clipped pull, so extreme values are largely neutralized downstream; the fixed ±3 clip and the percentile winsorization bound the same tails and leave the dense task-defining region intact, so the change alters little. Per the rules I did not rescue it with other cutoffs.
