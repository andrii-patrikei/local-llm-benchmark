# Prune highly correlated features

Before calling vote_links, clip Ztr and Zte to [-2, 2] and compute the 27x27 correlation matrix of Ztr. Greedily keep features in original order, dropping a feature if its absolute correlation with any already-kept feature is at least 0.85. Pass only the kept columns of Ztr and Zte to vote_links with the current maps=20, size=7, passes=200 settings.

Why: Redundant rqa features repeat the same weak signal and dilute Manhattan distances, making similar tasks merge and one task split; removing repeats keeps only features that change the meaning.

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

## run_python Test pruned vote_links on rqa seed 1

```python
import numpy as np, time
from movement_lab import vote_links, load, folds, standardize, score

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    C = np.corrcoef(Ztr, rowvar=False)
    C = np.nan_to_num(C)
    keep = []
    for j in range(Ztr.shape[1]):
        if all(abs(C[j, k]) < 0.85 for k in keep):
            keep.append(j)
    print("kept", len(keep), keep)
    return vote_links(Ztr[:, keep], Zte[:, keep], seed, maps=20, size=7, passes=200)

t=time.time()
res = score(cluster, sets=("rqa",), seeds=(1,))
print(res, "time", time.time()-t)

```

```
script: scripts/step01.py
exit code: 0   time: 1.0 s
--- stdout ---
kept 14 [0, 1, 2, 4, 5, 7, 8, 9, 10, 11, 12, 14, 18, 24]
kept 14 [0, 1, 2, 4, 5, 7, 8, 9, 10, 11, 12, 14, 18, 24]
kept 15 [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 14, 16, 18]
kept 14 [0, 1, 2, 4, 5, 7, 8, 9, 10, 11, 12, 14, 16, 18]
kept 14 [0, 1, 2, 4, 5, 7, 8, 9, 10, 11, 12, 14, 18, 24]
kept 14 [0, 1, 2, 4, 5, 7, 8, 9, 10, 11, 12, 14, 16, 18]
kept 14 [0, 1, 2, 4, 5, 7, 8, 9, 10, 11, 12, 14, 18, 24]
kept 14 [0, 1, 2, 4, 5, 7, 8, 9, 10, 11, 12, 14, 18, 24]
kept 15 [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 14, 18, 24]
{'rqa': 0.7870370370370371, 'mean': 0.7870370370370371} time 0.9324564933776855

```

## run_python Baseline comparison on rqa and autocorr seed 1

```python
import numpy as np, time
from movement_lab import vote_links, score
def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
t=time.time()
print(score(cluster, sets=("rqa","autocorr"), seeds=(1,)), "time", time.time()-t)

```

```
script: scripts/step02.py
exit code: 0   time: 2.35 s
--- stdout ---
{'rqa': 0.8055555555555556, 'autocorr': 0.9652777777777778, 'mean': 0.8854166666666667} time 2.2830262184143066

```

## run_python Check pruned autocorr seed 1 vs baseline 0.965

```python
import numpy as np
from movement_lab import vote_links, score
def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    C = np.nan_to_num(np.corrcoef(Ztr, rowvar=False))
    keep=[]
    for j in range(Ztr.shape[1]):
        if all(abs(C[j,k])<0.85 for k in keep): keep.append(j)
    print("kept", len(keep))
    return vote_links(Ztr[:,keep], Zte[:,keep], seed, maps=20, size=7, passes=200)
print(score(cluster, sets=("autocorr",), seeds=(1,)))

```

```
script: scripts/step03.py
exit code: 0   time: 0.91 s
--- stdout ---
kept 13
kept 13
kept 13
kept 13
kept 13
kept 13
kept 13
kept 13
kept 13
{'autocorr': 0.9629629629629629, 'mean': 0.9629629629629629}

```

## score Prune features with |corr|>=0.85 greedily in original order before vote_links

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    C = np.nan_to_num(np.corrcoef(Ztr, rowvar=False))
    keep = []
    for j in range(Ztr.shape[1]):
        if all(abs(C[j, k]) < 0.85 for k in keep):
            keep.append(j)
    return vote_links(Ztr[:, keep], Zte[:, keep], seed, maps=20, size=7, passes=200)

```

```
mean 0.8796, best so far 0.8872 on the same seeds: -0.0075 (standard error 0.0048; children better / worse: 12 / 20)
  rqa       0.7922  (-0.0185)
  autocorr  0.9670  (+0.0035)
time 1.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built greedy correlation pruning (threshold 0.85, original order, computed from clipped Ztr) before vote_links with maps=20, size=7, passes=200. Full score: mean 0.8796 vs best 0.8872 (-0.0075); rqa 0.7922 (-0.0185), autocorr 0.9670 (+0.0035). The idea is worse overall, driven by rqa. Likely reason (guess): dropping later correlated features removes complementary weak rqa signal rather than pure redundancy, so pruning loses information in the weak set while leaving autocorr essentially unchanged.
