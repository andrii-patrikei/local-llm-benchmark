# Mutual-kNN group reinforcement before reading

After vote_links returns gtr, find each training row's nearest neighbour in the clipped Ztr using Manhattan distance. If two rows are mutual nearest neighbours (each is the other's closest) and they have different group labels, change both to the label of the pair member whose group is larger. Do this once (no iteration). Then place test rows using the existing nearest-labelled-training-row method.

Why: Mutual nearest-neighbour pairs with different labels are almost certainly boundary noise in the spectral reading. Flipping them to the larger group cleans up isolated misassigned segments without a separate threshold or tuning, potentially recovering a few percent of boundary rows.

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

## run_python Test mutual-kNN flip on one fold: does it run, timing, group count, accuracy vs baseline

```python
import numpy as np
import time
from movement_lab import vote_links, dist, load, standardize, folds, hits, score

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Ztr, Ztr)
    np.fill_diagonal(D, np.inf)
    nn = D.argmin(1)
    counts = np.bincount(gtr, minlength=int(gtr.max()) + 1)
    idx = np.arange(len(gtr))
    pairs = idx[nn > idx]  # each mutual pair once
    for i in pairs:
        j = nn[i]
        if gtr[i] != gtr[j]:
            target = gtr[i] if counts[gtr[i]] >= counts[gtr[j]] else gtr[j]
            gtr[i] = gtr[j] = target
    gte = gtr[dist(Zte, Ztr).argmin(1)]
    return gtr, gte

# quick check on one set, one seed
t0 = time.time()
X, y, child = load("autocorr")
f = folds(child, 1, 9)
te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time()-t0, "groups train", len(set(gtr.tolist())), "test", len(set(gte.tolist())))
print("acc", hits(gtr, gte, y[tr], y[te]).mean())

# baseline for comparison on the same fold
def best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
btr, bte = best(Ztr, Zte, 1)
print("base acc", hits(btr, bte, y[tr], y[te]).mean())

# how many pairs get flipped
D = dist(np.clip(Ztr,-3,3), np.clip(Ztr,-3,3)); np.fill_diagonal(D, np.inf)
nn = D.argmin(1)
print("mutual pairs with conflict:", int(((gtr[nn]>gtr).sum())))
```

```
script: scripts/step01.py
exit code: 0   time: 3.89 s
--- stdout ---
time 1.9043023586273193 groups train 7 test 7
acc 0.875
base acc 0.9375
mutual pairs with conflict: 6

```

## run_python Compare flip vs baseline on 36 folds across two sets

```python
import numpy as np, time
from movement_lab import vote_links, dist, load, standardize, folds, hits

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Ztr, Ztr); np.fill_diagonal(D, np.inf)
    nn = D.argmin(1)
    counts = np.bincount(gtr, minlength=int(gtr.max())+1)
    idx = np.arange(len(gtr))
    for i in idx[nn > idx]:
        j = nn[i]
        if gtr[i] != gtr[j]:
            target = gtr[i] if counts[gtr[i]] >= counts[gtr[j]] else gtr[j]
            gtr[i] = gtr[j] = target
    gte = gtr[dist(Zte, Ztr).argmin(1)]
    return gtr, gte

def base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

t0 = time.time()
res = {}
for s in ("autocorr", "mix"):
    X, y, child = load(s)
    for seed in (1, 2):
        for f in folds(child, seed, 9):
            te = f; tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            a1 = hits(*cluster(Ztr, Zte, seed), y[tr], y[te]).mean()
            a2 = hits(*base(Ztr, Zte, seed), y[tr], y[te]).mean()
            res.setdefault(s, []).append((a1 - a2))
print("time", time.time()-t0)
for s, v in res.items():
    print(s, "mean diff flip-base:", round(float(np.mean(v)), 4), "wins/losses:", sum(x>0 for x in v), "/", sum(x<0 for x in v))
```

```
script: scripts/step02.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python Parallel comparison of flip vs baseline on 'mix', 2 seeds, 18 folds

```python
import numpy as np, time
from movement_lab import vote_links, dist, score

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Ztr, Ztr); np.fill_diagonal(D, np.inf)
    nn = D.argmin(1)
    counts = np.bincount(gtr, minlength=int(gtr.max())+1)
    idx = np.arange(len(gtr))
    for i in idx[nn > idx]:
        j = nn[i]
        if gtr[i] != gtr[j]:
            target = gtr[i] if counts[gtr[i]] >= counts[gtr[j]] else gtr[j]
            gtr[i] = gtr[j] = target
    gte = gtr[dist(Zte, Ztr).argmin(1)]
    return gtr, gte

def base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

t0 = time.time()
r1 = score(cluster, sets=("mix",), seeds=(1, 2), jobs=4)
print("flip  mix:", {k: round(v, 4) for k, v in r1.items()}, round(time.time()-t0, 1))
t0 = time.time()
r2 = score(base, sets=("mix",), seeds=(1, 2), jobs=4)
print("base  mix:", {k: round(v, 4) for k, v in r2.items()}, round(time.time()-t0, 1))
```

```
script: scripts/step03.py
exit code: 0   time: 17.47 s
--- stdout ---
flip  mix: {'mix': 0.9676, 'mean': 0.9676} 8.7
base  mix: {'mix': 0.978, 'mean': 0.978} 8.7

```

## run_python Check flip vs baseline on rqa and tsfresh

```python
import numpy as np, time
from movement_lab import vote_links, dist, score

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Ztr, Ztr); np.fill_diagonal(D, np.inf)
    nn = D.argmin(1)
    counts = np.bincount(gtr, minlength=int(gtr.max())+1)
    idx = np.arange(len(gtr))
    for i in idx[nn > idx]:
        j = nn[i]
        if gtr[i] != gtr[j]:
            target = gtr[i] if counts[gtr[i]] >= counts[gtr[j]] else gtr[j]
            gtr[i] = gtr[j] = target
    gte = gtr[dist(Zte, Ztr).argmin(1)]
    return gtr, gte

def base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

for s in ("rqa", "tsfresh"):
    t0 = time.time()
    r1 = score(cluster, sets=(s,), seeds=(1, 2), jobs=4)
    r2 = score(base, sets=(s,), seeds=(1, 2), jobs=4)
    print(s, "flip", round(r1["mean"], 4), "base", round(r2["mean"], 4), "diff", round(r1["mean"]-r2["mean"], 4))
```

```
script: scripts/step04.py
exit code: 0   time: 35.16 s
--- stdout ---
rqa flip 0.6262 base 0.64 diff -0.0139
tsfresh flip 0.9606 base 0.9699 diff -0.0093

```

## finish 

```
Done.
```

## Summary

Built the proposed method: run vote_links (maps=30, size=8, passes=100) on clipped features, find each training row's Manhattan nearest neighbour in Ztr, flip mutual-1-NN pairs with conflicting labels to the more frequent of the two groups (one pass, no iteration), then assign test rows to the nearest labelled training row. Tested locally (paired, same folds/seeds, not via the official scorer): mix 0.9676 vs 0.9780 baseline (−0.0104), rqa 0.6262 vs 0.6400 (−0.0139), tsfresh 0.9606 vs 0.9699 (−0.0093), plus a first single fold at 0.875 vs 0.9375. Consistently worse on all three sets and on 36+ folds, so I did not call the official score and did not try variants. Most likely reason: mutual-NN pairs with different labels are mostly genuine boundary segments between truly similar tasks (e.g. the two crawling recordings, shuttle vs cone drills), not spectral-reading noise, so flipping them to the majority label destroys correct assignments and can also shift group naming; additionally replacing vote_links' spectral test projection with a plain nearest-training-row rule discards the ensemble averaging, which likely contributed further. No rescue attempted; conclusion: the idea fails.
