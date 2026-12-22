# Larger map grid with fewer maps

Replace 30 maps at size=8 (64 nodes) with 15 maps at size=10 (100 nodes), keeping passes=100 and clipping unchanged. Average the 15 co-association matrices and use the same spectral reading.

Why: A 10x10 grid has finer resolution so neighboring rows on the map are more likely to truly belong to the same task; with 15 maps the ensemble still averages out noise, and the 10x10 grid's richer link pattern may separate boundary segments better despite the earlier finding that single 10x10 maps lose accuracy.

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

## run_python does 15x10x100 run, timing, accuracy on autocorr seed 1

```python
import time
import numpy as np
from movement_lab import vote_links, score

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=15, size=10, passes=100)

t0 = time.time()
out = score(cluster, sets=("autocorr",), seeds=(1,))
print(out, "time", time.time()-t0)

```

```
script: scripts/step01.py
exit code: 0   time: 6.93 s
--- stdout ---
{'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481} time 6.851260423660278

```

## run_python head-to-head best vs 15x10 on autocorr seed 1

```python
import time
import numpy as np
from movement_lab import vote_links, score

def best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def new(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=15, size=10, passes=100)

t0=time.time()
print("best:", score(best, sets=("autocorr",), seeds=(1,)))
print("new :", score(new, sets=("autocorr",), seeds=(1,)))
print("time", time.time()-t0)

```

```
script: scripts/step02.py
exit code: 0   time: 17.23 s
--- stdout ---
best: {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481}
new : {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481}
time 17.143918991088867

```

## run_python best vs 15x10 on autocorr+rqa, 3 seeds

```python
import time
import numpy as np
from movement_lab import vote_links, score

def best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def new(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=15, size=10, passes=100)

t0=time.time()
b = score(best, sets=("autocorr","rqa"), seeds=range(3))
n = score(new, sets=("autocorr","rqa"), seeds=range(3))
print("best:", b)
print("new :", n)
print("time", time.time()-t0)

```

```
script: scripts/step03.py
exit code: 0   time: 85.59 s
--- stdout ---
best: {'autocorr': 0.9012345679012346, 'rqa': 0.6381172839506173, 'mean': 0.7696759259259259}
new : {'autocorr': 0.9035493827160493, 'rqa': 0.6350308641975309, 'mean': 0.7692901234567902}
time 85.44298601150513

```

## score 15 maps at size 10 (100 nodes) instead of 30 at size 8, same spectral reading

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=15, size=10, passes=100)

```

```
mean 0.8900, best so far 0.8944 on the same seeds: -0.0044 (standard error 0.0030; children better / worse: 15 / 20)
  rqa       0.6262  (-0.0116)
  autocorr  0.9086  (+0.0023)
  spectr    0.9803  (-0.0012)
  mix       0.9711  (-0.0069)
  tsfresh   0.9641  (-0.0046)
time 17.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the proposed change — 15 maps on a size-10 hexagonal grid (100 nodes) with passes=100 and clipping, averaged co-association with the same spectral reading, replacing 30 maps at size=8. Quick checks on autocorr+rqa (3 seeds) showed a statistical tie, but the full five-set score gave mean 0.8900 vs the current best 0.8944 (−0.0044, SE 0.0030): rqa −0.0116, mix −0.0069, tsfresh −0.0046, autocorr +0.0023, spectr −0.0012. Conclusion: the idea does not help; slightly worse overall, clearly worse on the weak rqa set. Most likely reasons: halving the ensemble from 30 to 15 maps weakens the noise averaging (the co-association matrix gets noisier, hurting the weak rqa features most), while the finer 10x10 grid spreads the 432 rows over more nodes, making the link pattern sparser and the spectral reading less stable — a richer grid does not pay for itself here (consistent with the earlier finding that single 10x10 maps lose accuracy). The number of maps matters more than the grid resolution at this data size.
