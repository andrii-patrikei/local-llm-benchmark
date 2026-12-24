# Kurtosis-weighted feature scaling

Before calling vote_links, compute for each of the 27 features the excess kurtosis of Ztr. Set w = clip(1 + 0.35*max(kurtosis, 0) - 0.15*max(-kurtosis, 0), 0.7, 1.4), multiply Ztr and Zte by w, clip to [-2, 2], and call vote_links with maps=20, size=7, passes=200 unchanged.

Why: Task-specific extremes create heavy tails, whereas pure noise stays near-Gaussian. Upweighting heavy-tailed features should sharpen the weak rqa distinction between cone shuffle and bench jumping without discarding information as pruning did.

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

## run_python Test kurtosis-weighted scaling on rqa seed 1

```python
import numpy as np, time
from movement_lab import vote_links, score

def cluster(Ztr, Zte, seed):
    mu = Ztr.mean(0)
    c = Ztr - mu
    var = (c**2).mean(0)
    kurt = (c**4).mean(0) / np.maximum(var**2, 1e-12) - 3.0
    w = np.clip(1 + 0.35*np.maximum(kurt, 0) - 0.15*np.maximum(-kurt, 0), 0.7, 1.4)
    Ztr2, Zte2 = np.clip(Ztr*w, -2, 2), np.clip(Zte*w, -2, 2)
    return vote_links(Ztr2, Zte2, seed, maps=20, size=7, passes=200)

t0=time.time()
print(score(cluster, sets=("rqa",), seeds=(1,)))
print("elapsed", round(time.time()-t0,1))

```

```
script: scripts/step01.py
exit code: 0   time: 1.39 s
--- stdout ---
{'rqa': 0.8009259259259259, 'mean': 0.8009259259259259}
elapsed 1.3

```

## run_python Baseline best on rqa seed 1 for comparison

```python
import numpy as np, time
from movement_lab import score
def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    from movement_lab import vote_links
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
print(score(cluster, sets=("rqa",), seeds=(1,)))

```

```
script: scripts/step02.py
exit code: 0   time: 1.38 s
--- stdout ---
{'rqa': 0.8055555555555556, 'mean': 0.8055555555555556}

```

## score Kurtosis-weighted feature scaling before vote_links

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    mu = Ztr.mean(0)
    c = Ztr - mu
    var = (c ** 2).mean(0)
    kurt = (c ** 4).mean(0) / np.maximum(var ** 2, 1e-12) - 3.0
    w = np.clip(1 + 0.35 * np.maximum(kurt, 0) - 0.15 * np.maximum(-kurt, 0), 0.7, 1.4)
    Ztr, Zte = np.clip(Ztr * w, -2, 2), np.clip(Zte * w, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

```

```
mean 0.8851, best so far 0.8872 on the same seeds: -0.0020 (standard error 0.0022; children better / worse: 7 / 13)
  rqa       0.8061  (-0.0046)
  autocorr  0.9641  (+0.0006)
time 2.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built exactly the specified kurtosis-weighted scaling: excess kurtosis of Ztr per feature, w = clip(1 + 0.35*max(kurt,0) - 0.15*max(-kurt,0), 0.7, 1.4), applied to Ztr and Zte then clipped to [-2,2], with vote_links(maps=20, size=7, passes=200) unchanged. Full scorer: mean 0.8851 vs best 0.8872 (-0.0020, within noise); rqa 0.8061 (-0.0046), autocorr 0.9641 (+0.0006). Single-fold check also matched baseline (0.801 vs 0.806). No improvement, so the idea is rejected without further tuning. Most likely reason (guess, untested): heavy tails in these per-child-standardized features do not reliably mark task-specific signal, so upweighting them mainly amplifies noise/outliers in the Manhattan SOM distances.
