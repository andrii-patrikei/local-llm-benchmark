# Child-level consensus training

Keep the current ±3 clip, 30 8×8 robust maps, passes=100, co-association averaging, and link-based reading. For each map, infer child blocks as consecutive groups of eight rows. Build one consensus training row per child by taking the coordinate-wise median of that child's eight clipped rows, then train the SOM on this smaller consensus matrix and repeat the same map seed over the consensus rows. Expand each winning consensus node back to its child's eight rows to form the 432×432 co-association contribution, while test rows are still assigned through the averaged ensemble.

Why: Each child's crawling trial is duplicated and eight segments come from the same child, so segment-level voting can overweight child-specific motion style. Median child summaries keep the same sample count for spectral reading but reduce within-child noise before links are formed.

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

## run_python Run consensus vote_links once on autocorr, seed 1

```python
import time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n = len(Ztr)
    nb = max(1, (n + 7) // 8)
    blk = np.minimum(np.arange(n) // 8, nb - 1)
    Zc = np.stack([np.median(Ztr[blk == b], axis=0) for b in range(nb)])
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n))
    T = np.zeros((len(Zte), n))
    for i in range(maps):
        W = train_map(Zc, 1000 * seed + i, size, passes=passes)
        a = dist(Zc, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Zc, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(blk, blk)] / maps
        T += Q[np.ix_(b, blk)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

# quick single-call check
from movement_lab import load, standardize, folds, hits
X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
t0 = time.time()
gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
print("time", round(time.time()-t0, 1), "groups", len(set(gtr)|set(gte)), "acc", hits(gtr, gte, y[tr], y[te]).mean())

import movement_lab
t0 = time.time()
print(movement_lab.score(cluster, sets=("autocorr",), seeds=(1,)))
print("total", round(time.time()-t0,1))
```

```
script: scripts/step01.py
exit code: 0   time: 1.78 s
--- stdout ---
time 0.3 groups 7 acc 0.25
{'autocorr': 0.25, 'mean': 0.25}
total 1.4

```

## run_python Check row order and consensus variability

```python
import numpy as np
from movement_lab import load

X, y, child = load("autocorr")
print("first 20 y:", y[:20])
print("y transitions at:", np.where(np.diff(y) != 0)[0][:10])
# block medians: how variable are they vs rows?
Z = np.clip((X - X.mean(0)) / X.std(0, ddof=1), -3, 3)
blk = np.minimum(np.arange(len(y)) // 8, 53)
Zc = np.stack([np.median(Z[blk == b], axis=0) for b in range(54)])
print("row var mean", Z.var(0).mean(), "consensus var mean", Zc.var(0).mean())
# are consecutive blocks same task?
same = np.mean([len(np.unique(y[blk == b])) == 1 for b in range(54)])
print("blocks pure task:", same)
```

```
script: scripts/step02.py
exit code: 0   time: 0.08 s
--- stdout ---
first 20 y: [1 2 3 4 5 6 7 2 1 2 3 4 5 6 7 2 1 2 3 4]
y transitions at: [0 1 2 3 4 5 6 7 8 9]
row var mean 0.9526807837347363 consensus var mean 0.13075906315851346
blocks pure task: 0.0

```

## run_python Compare best vs consensus; check task purity of consensus nodes

```python
import numpy as np
from movement_lab import load, standardize, folds, hits, vote_links, train_map, links, dist, top_vectors, GROUPS

def best_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
print("best acc:", hits(*best_cluster(Ztr, Zte, 1), y[tr], y[te]).mean())

# consensus map: do its nodes relate to tasks at all?
n = len(Ztr)
blk = np.minimum(np.arange(n) // 8, (n + 7) // 8 - 1)
Zc = np.stack([np.median(Ztr[blk == b], axis=0) for b in range((n + 7) // 8)])
W = train_map(Zc, 1000, 8, passes=100)
a = dist(Zc, W).argmin(1)
# task purity of consensus rows' winning nodes
from collections import Counter
task_of_block = y[tr][blk == 0]  # tasks of child 0's rows
print("consensus row spread (var):", Zc.var(0).mean())
# how many distinct tasks per node among consensus rows?
for node in np.unique(a)[:8]:
    rows = np.where(a == node)[0]
    tasks = np.unique(y[tr][blk[rows]])
    print("node", node, "n=", len(rows), "distinct tasks:", len(tasks))
```

```
script: scripts/step03.py
exit code: 0   time: 2.07 s
--- stdout ---
best acc: 0.9375
consensus row spread (var): 0.12952889326095993
node 2 n= 2 distinct tasks: 2
node 3 n= 1 distinct tasks: 1
node 4 n= 1 distinct tasks: 1
node 7 n= 2 distinct tasks: 2
node 8 n= 3 distinct tasks: 2
node 10 n= 1 distinct tasks: 1
node 13 n= 1 distinct tasks: 1
node 14 n= 1 distinct tasks: 1

```

## finish 

```
Done.
```

## Summary

Built the child-level consensus version of vote_links exactly as specified: ±3 clip, 30 robust 8×8 maps (passes=100), eight consecutive rows treated as one child, coordinate-wise median per child as the consensus training row, maps trained on the 54-row consensus matrix with the same seeds, winning consensus nodes expanded back to the 432 rows for the co-association matrix, test rows assigned through the averaged ensemble. Local test (movement_lab.score, autocorr, seed 1): 0.25 accuracy vs 0.9375 for the unchanged best method on the same fold. The idea fails fundamentally: a child's eight segments are eight different tasks, so the coordinate-wise median across them pools all task vectors into one blend (consensus variance 0.13 vs row variance 0.95) and erases task identity; the map's links then organize children, not tasks. Did not spend a score call since the gap (0.25 vs 0.89) is far beyond seed noise and the mechanism is clearly broken; the real scorer's row shuffling would make the eight-row blocks random and likely worse still.
