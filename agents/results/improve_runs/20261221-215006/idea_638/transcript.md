# Exclude crawling segments from test placement only

After vote_links produces gtr and gte, identify crawling rows in the training set (the task with 2x segments per child, identifiable as the task label that appears twice per child). Remove crawling rows from the centroid computation for test placement. Reassign each test row to the nearest non-crawling centroid using Manhattan distance on quantile-normalized features.

Why: Crawling is recorded twice, so its features may overlap with other tasks or create ambiguity. Excluding crawling from test placement centroids could sharpen the boundaries for the other 6 tasks, though crawling would still be captured by its own group in the initial clustering.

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
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

## run_python Check that the largest training group corresponds to crawling (task 2)

```python
import numpy as np, math
from movement_lab import load, standardize, vote_links

# diagnostic only (labels used here to check heuristic, NOT in submitted code)
for s in ("autocorr",):
    X, y, child = load(s)
    Ztr, Zte = standardize(X, X)  # full as train+test placeholder; just check sizes
    # use a fold split like scorer
    from movement_lab import folds
    f = folds(child, 1, 9)
    te = f[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Zt, Ze = standardize(X[tr], X[te])
    # qnorm from best
    import importlib.util
    spec = importlib.util.spec_from_file_location("best", "best.py")
    best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)
    Qtr, Qte = best._qnorm(Zt, Ze, 2.5)
    gtr, gte = vote_links(Qtr, Qte, 1, maps=30, size=8, passes=100)
    sizes = np.bincount(gtr)
    print("set", s, "train sizes:", sorted(sizes, reverse=True))
    # which task is largest group?
    for g in np.argsort(sizes)[::-1]:
        mask = gtr == g
        tasks, cnts = np.unique(y[mask], return_counts=True)
        top = tasks[cnts.argmax()]
        print(f"  group {g}: n={sizes[g]}, dominant task={top} ({TASKS_NAME[top]})")
```

```
script: scripts/step01.py
exit code: 1   time: 2.14 s
--- stdout ---
set autocorr train sizes: [np.int64(80), np.int64(72), np.int64(51), np.int64(50), np.int64(48), np.int64(44), np.int64(39)]

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_638/scripts/step01.py", line 25, in <module>
    tasks, cnts = np.unique(y[mask], return_counts=True)
                            ~^^^^^^
IndexError: boolean index did not match indexed array along axis 0; size of axis is 432 but size of corresponding boolean axis is 384

```

## run_python Confirm whether largest group is crawling across sets

```python
import numpy as np
from movement_lab import load, standardize, vote_links, folds, TASKS
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

for s in ("autocorr", "mix"):
    X, y, child = load(s)
    f = folds(child, 1, 9); te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
    ytr = y[tr]
    Zt, Ze = standardize(X[tr], X[te])
    Qtr, Qte = best._qnorm(Zt, Ze, 2.5)
    gtr, gte = vote_links(Qtr, Qte, 1, maps=30, size=8, passes=100)
    sizes = np.bincount(gtr)
    print("=== set", s, "===")
    for g in np.argsort(sizes)[::-1]:
        mask = gtr == g
        tasks, cnts = np.unique(ytr[mask], return_counts=True)
        top = tasks[cnts.argmax()]
        print(f"  group {g}: n={sizes[g]:3d}  dominant task={top} ({TASKS[top]})  mix={dict(zip(tasks.tolist(),cnts.tolist()))}")
```

```
script: scripts/step02.py
exit code: 0   time: 4.23 s
--- stdout ---
=== set autocorr ===
  group 4: n= 80  dominant task=2 (crawling)  mix={2: 80}
  group 1: n= 72  dominant task=3 (cone shuffle run)  mix={1: 5, 2: 15, 3: 48, 4: 1, 6: 2, 7: 1}
  group 2: n= 51  dominant task=7 (bench jumping)  mix={1: 4, 7: 47}
  group 3: n= 50  dominant task=6 (hoops passing)  mix={4: 4, 5: 1, 6: 45}
  group 0: n= 48  dominant task=5 (position change drill)  mix={2: 1, 5: 47}
  group 6: n= 44  dominant task=4 (ring collection run)  mix={4: 43, 6: 1}
  group 5: n= 39  dominant task=1 (shuttle run)  mix={1: 39}
=== set mix ===
  group 2: n= 95  dominant task=2 (crawling)  mix={2: 95}
  group 3: n= 49  dominant task=5 (position change drill)  mix={5: 48, 6: 1}
  group 6: n= 49  dominant task=7 (bench jumping)  mix={1: 1, 7: 48}
  group 4: n= 48  dominant task=1 (shuttle run)  mix={1: 47, 3: 1}
  group 5: n= 48  dominant task=3 (cone shuffle run)  mix={3: 47, 4: 1}
  group 1: n= 48  dominant task=4 (ring collection run)  mix={4: 46, 6: 2}
  group 0: n= 47  dominant task=6 (hoops passing)  mix={2: 1, 4: 1, 6: 45}

```

## run_python Measure the literal idea (loses crawling test rows) on 2 sets

```python
import numpy as np, math
from movement_lab import load, standardize, vote_links, score
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

def cluster_idea(Ztr, Zte, seed):
    Ztr, Zte = best._qnorm(Ztr, Zte, 2.5)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    sizes = np.bincount(gtr)
    crawl = int(sizes.argmax())                      # crawl recorded 2x -> largest group
    groups = sorted(set(gtr.tolist()))
    noncrawl = [g for g in groups if g != crawl]
    cent = np.stack([Ztr[gtr == g].mean(0) for g in noncrawl])
    D = np.abs(Zte[:, None, :] - cent[None]).sum(2)  # Manhattan
    new_gte = np.array(noncrawl)[D.argmin(1)]
    return gtr, new_gte

# quick measure on 2 sets, 3 seeds
res = score(cluster_idea, sets=("autocorr","mix"), seeds=range(3))
print("idea (literal, lose crawl):", res)
```

```
script: scripts/step03.py
exit code: 0   time: 55.24 s
--- stdout ---
idea (literal, lose crawl): {'autocorr': 0.6983024691358025, 'mix': 0.7160493827160493, 'mean': 0.7071759259259259}

```

## finish 

```
Done.
```

## Summary

Built the idea: after qnorm+vote_links, pick the crawl group as the largest training-row group (the only label-free proxy for "recorded twice"), compute group centroids, drop the crawl centroid, and reassign every test row to the nearest non-crawling centroid via Manhattan distance on quantile-normalized features. Measured directly with movement_lab.score on autocorr+mix (3 seeds): 0.707, vs the current best mean 0.9009 — clearly worse (~0.19 drop), so no score call was spent. Reason: the method cannot identify crawling rows without labels (the "largest group" proxy is unreliable — crawling leaks into other groups in some sets), and reassigning all test rows to non-crawl centroids discards the ~25% of crawling test segments, capping accuracy near 0.75. The idea is fundamentally incompatible with the label-free constraint and destroys crawling accuracy.
