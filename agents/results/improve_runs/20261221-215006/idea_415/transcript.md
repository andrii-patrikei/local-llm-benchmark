# Winsorize instead of clip

Replace the ±3 clip with Winsorization: for each of the 27 columns, compute the 5th and 95th percentiles from training rows only, and set any value above the 95th percentile to that threshold and any value below the 5th to that threshold. Apply the same thresholds to test rows. Then run the same 30-map, 8x8, 100-pass ensemble and spectral reading.

Why: Fixed ±3 clipping keeps values that are extreme relative to the actual distribution but within ±3 sd, while Winsorization adapts to each column's true bulk and more aggressively suppresses the heavy tail that distorts Manhattan distances and prototype updates.

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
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

## run_python Test winsorized vote_links on autocorr, seed 1

```python
import numpy as np, time
from movement_lab import load, standardize, folds, hits, score
import sys
sys.path.insert(0, '.')

def winsorize(A, B, q=0.05):
    lo = np.quantile(A, q, axis=0)
    hi = np.quantile(A, 1-q, axis=0)
    return np.clip(A, lo, hi), np.clip(B, lo, hi)

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    from movement_lab import vote_links
    Ztr, Zte = winsorize(Ztr, Zte)
    return vote_links(Ztr, Zte, seed, maps=maps, size=size, passes=passes)

# quick run on one set, one seed
X, y, child = load("autocorr")
t = time.time()
te = folds(child, 1, 9)
accs = []
for fold in te:
    tr = np.setdiff1d(np.arange(len(y)), fold)
    gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
    accs.append(hits(gtr, gte, y[tr], y[te]).mean())
    print("n groups:", len(set(gtr)|set(gte)))
print("mean acc autocorr seed1:", np.mean(accs), "time:", time.time()-t)
```

```
script: scripts/step01.py
exit code: 1   time: 0.17 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_415/scripts/step01.py", line 23, in <module>
    gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
               ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_415/scripts/step01.py", line 14, in cluster
    return vote_links(Ztr, Zte, seed, maps=maps, size=size, passes=passes)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_415/movement_lab.py", line 246, in vote_links
    a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
                                   ~~~~^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_415/movement_lab.py", line 108, in dist
    d = A[:, None, :] - B[None]
        ~~~~~~~~~~~~~~^~~~~~~~~
ValueError: operands could not be broadcast together with shapes (9,1,48,27) (1,64,27) 

```

## run_python Winsorized vs clip baseline on autocorr seed 1

```python
import numpy as np, time
from movement_lab import load, standardize, folds, hits, vote_links

def winsorize(A, B, q=0.05):
    lo = np.quantile(A, q, axis=0)
    hi = np.quantile(A, 1-q, axis=0)
    return np.clip(A, lo, hi), np.clip(B, lo, hi)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = winsorize(Ztr, Zte)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, child = load("autocorr")
t = time.time()
folds_list = folds(child, 1, 9)
accs = []
for fold in folds_list:
    tr = np.setdiff1d(np.arange(len(y)), fold)
    gtr, gte = cluster(*standardize(X[tr], X[fold]), 1)
    accs.append(hits(gtr, gte, y[tr], y[fold]).mean())
print("groups seen:", len(set(gtr)|set(gte)), "mean acc autocorr seed1:", np.mean(accs), "time:", time.time()-t)

# baseline clip for comparison on same folds
def cluster_clip(Ztr, Zte, seed):
    return vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)
accs2 = []
for fold in folds_list:
    tr = np.setdiff1d(np.arange(len(y)), fold)
    gtr, gte = cluster_clip(*standardize(X[tr], X[fold]), 1)
    accs2.append(hits(gtr, gte, y[tr], y[fold]).mean())
print("clip baseline:", np.mean(accs2))
```

```
script: scripts/step02.py
exit code: 0   time: 33.37 s
--- stdout ---
groups seen: 7 mean acc autocorr seed1: 0.8981481481481483 time: 16.67669916152954
clip baseline: 0.8981481481481483

```

## run_python Check quantiles vs clip at ±3

```python
import numpy as np
from movement_lab import load, standardize
X, y, child = load("autocorr")
Z, _ = standardize(X, X)
print("autocorr 5%/95% quantiles per col:")
print(np.round(np.quantile(Z, 0.05, axis=0), 2))
print(np.round(np.quantile(Z, 0.95, axis=0), 2))
print("max abs:", np.abs(Z).max())
print("frac beyond 3:", np.mean(np.abs(Z) > 3))
print("frac beyond 5% quantile:", np.mean((np.abs(Z) > np.quantile(Z,0.95,axis=0)) | (np.abs(Z) < np.quantile(Z,0.05,axis=0))))
for s in ("rqa","spectr","mix","tsfresh"):
    Xs, ys, _ = load(s)
    Zs, _ = standardize(Xs, Xs)
    q95 = np.quantile(Zs, 0.95, axis=0)
    print(s, "median 95% q:", round(float(np.median(q95)),2), "frac>3:", round(float(np.mean(np.abs(Zs)>3)),4))
```

```
script: scripts/step03.py
exit code: 0   time: 0.08 s
--- stdout ---
autocorr 5%/95% quantiles per col:
[-1.2  -0.94 -1.1  -1.41 -1.65 -1.02 -1.04 -1.64 -1.53 -1.87 -1.55 -1.9
 -1.69 -1.37 -1.97 -1.58 -1.31 -1.43 -1.66 -1.83 -1.15 -1.29 -1.19 -0.6
 -1.74 -1.22 -2.01]
[2.   2.31 2.05 1.86 1.66 2.14 2.06 1.62 1.66 1.25 1.65 1.21 1.   1.78
 1.19 1.75 1.59 1.98 1.5  1.43 1.98 1.72 2.08 0.57 1.46 1.94 1.15]
max abs: 13.93039199488632
frac beyond 3: 0.0035150891632373116
frac beyond 5% quantile: 0.09653635116598079
rqa median 95% q: 1.79 frac>3: 0.0161
spectr median 95% q: 1.88 frac>3: 0.0144
mix median 95% q: 1.97 frac>3: 0.0141
tsfresh median 95% q: 1.87 frac>3: 0.0093

```

## run_python Compare clip vs winsorize on tsfresh and mix, seed 1

```python
import os, numpy as np
os.environ["SOM_THREADS"] = "2"
from movement_lab import score

def cluster_clip(Ztr, Zte, seed):
    from movement_lab import vote_links
    return vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

def cluster_wins(Ztr, Zte, seed):
    from movement_lab import vote_links
    lo, hi = np.quantile(Ztr, 0.05, axis=0), np.quantile(Ztr, 0.95, axis=0)
    return vote_links(np.clip(Ztr,lo,hi), np.clip(Zte,lo,hi), seed, maps=30, size=8, passes=100)

print("clip  :", score(cluster_clip, sets=("tsfresh","mix"), seeds=(1,)))
print("winsor:", score(cluster_wins, sets=("tsfresh","mix"), seeds=(1,)))
```

```
script: scripts/step04.py
exit code: 0   time: 32.25 s
--- stdout ---
clip  : {'tsfresh': 0.9699074074074074, 'mix': 0.9768518518518519, 'mean': 0.9733796296296297}
winsor: {'tsfresh': 0.9699074074074074, 'mix': 0.9791666666666666, 'mean': 0.974537037037037}

```

## run_python Full five-set comparison clip vs winsorize at seed 1

```python
import os, numpy as np
os.environ["SOM_THREADS"] = "4"
from movement_lab import score, SETS

def cluster_clip(Ztr, Zte, seed):
    from movement_lab import vote_links
    return vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

def cluster_wins(Ztr, Zte, seed):
    from movement_lab import vote_links
    lo, hi = np.quantile(Ztr, 0.05, axis=0), np.quantile(Ztr, 0.95, axis=0)
    return vote_links(np.clip(Ztr,lo,hi), np.clip(Zte,lo,hi), seed, maps=30, size=8, passes=100)

r1 = score(cluster_clip, sets=SETS, seeds=(1,), jobs=4)
r2 = score(cluster_wins, sets=SETS, seeds=(1,), jobs=4)
for s in SETS:
    print(f"{s:9s} clip={r1[s]:.4f}  winsor={r2[s]:.4f}  diff={r2[s]-r1[s]:+.4f}")
print("means:", round(r1['mean'],4), round(r2['mean'],4))
```

```
script: scripts/step05.py
exit code: 0   time: 42.36 s
--- stdout ---
rqa       clip=0.6319  winsor=0.6273  diff=-0.0046
autocorr  clip=0.8981  winsor=0.8981  diff=+0.0000
spectr    clip=0.9838  winsor=0.9838  diff=+0.0000
mix       clip=0.9769  winsor=0.9792  diff=+0.0023
tsfresh   clip=0.9699  winsor=0.9699  diff=+0.0000
means: 0.8921 0.8917

```

## score Winsorize (5%/95% training quantiles) instead of fixed ±3 clip, same 30-map ensemble

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    lo = np.quantile(Ztr, 0.05, axis=0)
    hi = np.quantile(Ztr, 0.95, axis=0)
    Ztr, Zte = np.clip(Ztr, lo, hi), np.clip(Zte, lo, hi)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8961, best so far 0.8944 on the same seeds: +0.0016 (standard error 0.0026; children better / worse: 19 / 19)
  rqa       0.6366  (-0.0012)
  autocorr  0.9109  (+0.0046)
  spectr    0.9850  (+0.0035)
  mix       0.9803  (+0.0023)
  tsfresh   0.9676  (-0.0012)
time 23.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the Winsorize-instead-of-clip variant: per-column 5th/95th percentiles computed from training rows only, both training and test rows clipped to those thresholds, then the same 30-map, 8x8, 100-pass vote_links ensemble. Fixed scorer: mean 0.8961 vs best 0.8944 (+0.0016, standard error 0.0026, children better/worse 19/19) — not significant; three sets moved by ≤0.005 and two were flat or slightly negative (rqa −0.0012, tsfresh −0.0012). Local five-set checks at seed 1 confirmed near-identical results. Conclusion: the change is neutral. Winsorization does clip ~10% of values per column (vs ~1% for the ±3 clip), but the 30-map ensemble with spectral link reading is evidently insensitive to moderate outlier handling: the Manhattan distances and prototype updates are already dominated by the bulk of the data, and the final 7-group partition barely changes. Most likely reason the tail suppression does not help: the misclassifications in the weak set (rqa, ~0.63) come from genuine task overlap, not from heavy-tailed outliers distorting distances (guess — not tested directly).
