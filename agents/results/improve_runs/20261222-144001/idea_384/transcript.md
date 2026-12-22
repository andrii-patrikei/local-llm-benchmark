# Use Manhattan distance for final test placement

After vote_links returns lab and test assignments, recompute the test assignment using Manhattan distance instead of Euclidean. Specifically: compute the 7 training group centroids in U-space (centres), then assign each test row to the nearest centroid using `np.abs(V[:, None] - centres[None]).sum(2).argmin(1)` instead of `((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)`. This makes the placement consistent with the Manhattan distance used in map training and link computation.

Why: The entire pipeline uses Manhattan distance for map winners and link matrices, but the final spectral embedding assignment uses Euclidean. In rqa features where the geometry is non-Gaussian and features have different scales, Manhattan distance is more robust to outlier dimensions and should align better with how the map already separated tasks.

## run_python list working folder files

```python
import os
print(os.listdir("."))
```

```
script: scripts/step01.py
exit code: 0   time: 0.02 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']

```

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def whiten(A, B, eps_frac=0.01):
    C = np.cov(A.T)
    w, V = np.linalg.eigh(C)
    eps = eps_frac * w.max()
    M = V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T
    return A @ M, B @ M


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = whiten(Ztr, Zte)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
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

## run_python check the Manhattan-placement variant runs and its timing on rqa seed 1

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, score, standardize, load, folds

def whiten(A, B, eps_frac=0.01):
    C = np.cov(A.T)
    w, V = np.linalg.eigh(C)
    eps = eps_frac * w.max()
    M = V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T
    return A @ M, B @ M

def vote_links_manhattan(Ztr, Zte, seed, maps=20, size=7, passes=200):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    # Manhattan instead of Euclidean for test placement
    gte = np.abs(V[:, None] - centres[None]).sum(2).argmin(1)
    return lab, gte

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = whiten(Ztr, Zte)
    return vote_links_manhattan(Ztr, Zte, seed, maps=20, size=7, passes=200)

X, y, child = load("rqa")
folds_ = folds(child, 1, k=9)
te = folds_[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time()-t0, "groups tr", sorted(set(gtr)), "groups te", sorted(set(gte)))
print("n te", len(te))
```

```
script: scripts/step02.py
exit code: 0   time: 1.84 s
--- stdout ---
time 1.7663421630859375 groups tr [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)] groups te [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)]
n te 48

```

## run_python compare Euclidean vs Manhattan test placement accuracy on rqa seed 1 (9 folds)

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, standardize, load, folds, hits, name_groups

def whiten(A, B, eps_frac=0.01):
    C = np.cov(A.T)
    w, V = np.linalg.eigh(C)
    eps = eps_frac * w.max()
    M = V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T
    return A @ M, B @ M

def core(Ztr, Zte, seed, maps=20, size=7, passes=200, manhattan=False):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    if manhattan:
        gte = np.abs(V[:, None] - centres[None]).sum(2).argmin(1)
    else:
        gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte

def make_cluster(manhattan):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
        Ztr, Zte = whiten(Ztr, Zte)
        return core(Ztr, Zte, seed, manhattan=manhattan)
    return cluster

X, y, child = load("rqa")
acc_e, acc_m = [], []
for seed in range(1):
    for te in folds(child, seed, k=9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        acc_e.append(hits(*make_cluster(False)(Ztr, Zte, seed), y[tr], y[te]))
        acc_m.append(hits(*make_cluster(True)(Ztr, Zte, seed), y[tr], y[te]))
print("rqa seed1: euclidean=%.4f manhattan=%.4f" % (np.mean(acc_e), np.mean(acc_m)))
```

```
script: scripts/step03.py
exit code: 0   time: 30.84 s
--- stdout ---
rqa seed1: euclidean=0.9028 manhattan=0.9028

```

## run_python compare Euclidean vs Manhattan on autocorr seed 1

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, standardize, load, folds, hits

def whiten(A, B, eps_frac=0.01):
    C = np.cov(A.T); w, V = np.linalg.eigh(C); eps = eps_frac * w.max()
    M = V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T
    return A @ M, B @ M

def core(Ztr, Zte, seed, manhattan=False, maps=20, size=7, passes=200):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps; T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    if manhattan: gte = np.abs(V[:, None] - centres[None]).sum(2).argmin(1)
    else: gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte

def cl(man):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr,-2,2), np.clip(Zte,-2,2); Ztr, Zte = whiten(Ztr, Zte)
        return core(Ztr, Zte, seed, manhattan=man)
    return cluster

X, y, child = load("autocorr")
ae, am = [], []
for te in folds(child, 1, k=9):
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    ae.append(hits(*cl(False)(Ztr, Zte, 1), y[tr], y[te]))
    am.append(hits(*cl(True)(Ztr, Zte, 1), y[tr], y[te]))
print("autocorr seed1: euclidean=%.4f manhattan=%.4f" % (np.mean(ae), np.mean(am)))
```

```
script: scripts/step04.py
exit code: 0   time: 34.62 s
--- stdout ---
autocorr seed1: euclidean=0.9699 manhattan=0.9676

```

## score Manhattan distance for final test placement instead of Euclidean

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def whiten(A, B, eps_frac=0.01):
    C = np.cov(A.T)
    w, V = np.linalg.eigh(C)
    eps = eps_frac * w.max()
    M = V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T
    return A @ M, B @ M


def vote_links_manhattan(Ztr, Zte, seed, maps=20, size=7, passes=200):
    """Same as movement_lab.vote_links, but the test rows are placed by Manhattan
    distance to the training-group centres, matching the Manhattan geometry used to
    train the maps and build the link matrices."""
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = np.abs(V[:, None] - centres[None]).sum(2).argmin(1)   # Manhattan placement
    return lab, gte


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = whiten(Ztr, Zte)
    return vote_links_manhattan(Ztr, Zte, seed, maps=20, size=7, passes=200)
```

```
mean 0.9375, best so far 0.9369 on the same seeds: +0.0006 (standard error 0.0007; children better / worse: 4 / 2)
  rqa       0.9057  (+0.0012)
  autocorr  0.9693  (+0.0000)
time 22.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

I built the proposed idea: after the vote_links pipeline (20 robust maps, size 7, 200 passes, whitened+clipped features), I recompute the final test placement using Manhattan distance to the 7 training-group centres — np.abs(V[:,None]-centres[None]).sum(2).argmin(1) — instead of the Euclidean distance, to match the Manhattan geometry used when training the maps and building the link matrices.

What the scores say: the scorer reports mean +0.0006 over the current best (rqa +0.0012, autocorr +0.0000), with a standard error of 0.0007. This is far below the 0.005 threshold, so the change is statistically indistinguishable from the current best. Local runs on rqa seed 1 (9 folds) gave identical accuracy (0.9028 vs 0.9028) and on autocorr seed 1 slightly lower (0.9676 vs 0.9699), consistent with a neutral-to-noise effect. The idea did not win, so I did not try to rescue it.

Most likely reason: the test rows are placed in a unit-normalized spectral embedding space (V) whose coordinates are already Euclidean-friendly; the k-means centres are Euclidean centroids of that embedding. Switching the distance metric there changes which centroid a row is closest to only for rows near a decision boundary, and in these 27-dimensional within-child-standardized features the boundary cases are few, so the placement is essentially unchanged. (Guess: the Manhattan advantage seen in the raw map-training step does not carry over to the low-dimensional normalized spectral space where the final placement happens.)
