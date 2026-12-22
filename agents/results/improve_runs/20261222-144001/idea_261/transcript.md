# Scale diagonal boost by node occupancy

In each map's link matrix, replace the fixed diagonal boost `2.0 * bincount(a)` with `boost_i = 0.5 + 3.0 * (n_i / max_n)`, where n_i is the number of training rows assigned to node i and max_n is the largest count across all nodes. Multiply each diagonal element by this boost. Nodes capturing many rows (likely crawling) get a boost near 3.5, while sparse nodes get ~0.5. This makes crawling's within-node similarity dominate cross-node links for those rows.

Why: A uniform 2.0 boost gives crawling's dense nodes the same relative advantage as everyone else. Scaling by occupancy amplifies crawling's self-similarity so the spectral cut naturally allocates more groups to crawling without changing the group count.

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

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

```

## run_python Compare original vs occupancy-boosted vote_links on rqa seed 1

```python
import time
import numpy as np
from movement_lab import (train_map, dist, links, top_vectors, unit_rows, kmeans,
                          GROUPS, score, load, standardize, hits, folds)

def vote_occ(Ztr, Zte, seed, maps=20, size=7, passes=200):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W)
        n = np.bincount(a, minlength=len(W)).astype(float)
        mx = max(n.max(), 1.0)
        boost = 0.5 + 3.0 * (n / mx)          # idea: occupancy-scaled boost
        C = C + np.diag(boost)
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

from best import cluster as best_cluster

t0 = time.time()
X, y, child = load("rqa")
f = folds(child, 1, 9)
res_best, res_occ = [], []
for te in f:
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    gb, gt = best_cluster(Ztr, Zte, 1)
    res_best.append(hits(gb, gt, y[tr], y[te]).mean())
    go, go2 = vote_occ(Ztr, Zte, 1)
    res_occ.append(hits(go, go2, y[tr], y[te]).mean())
print("best rqa seed1:", np.mean(res_best), "time", time.time()-t0)
t0 = time.time()
print("occupancy rqa seed1:", np.mean(res_occ), "time", time.time()-t0)
```

```
script: scripts/step01.py
exit code: 0   time: 29.32 s
--- stdout ---
best rqa seed1: 0.8055555555555556 time 29.252938747406006
occupancy rqa seed1: 0.7986111111111112 time 6.67572021484375e-06

```

## run_python Verify timing and compare three boost interpretations on one fold

```python
import time
import numpy as np
from movement_lab import (train_map, dist, links, top_vectors, unit_rows, kmeans,
                          GROUPS, load, standardize, hits, folds)

def vote_boost(Ztr, Zte, seed, mode, maps=20, size=7, passes=200):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W)
        n = np.bincount(a, minlength=len(W)).astype(float)
        mx = max(n.max(), 1.0)
        if mode == "orig":
            C = C + np.diag(2.0 * n)
        elif mode == "add":          # replace 2*n by 0.5 + 3*n/max
            C = C + np.diag(0.5 + 3.0 * (n / mx))
        elif mode == "scale":        # keep 2*n but scale it by the occupancy factor
            C = C + np.diag(2.0 * n * (0.5 + 3.0 * (n / mx)) / 2.0)
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("rqa")
f = folds(child, 1, 9)
tr = np.setdiff1d(np.arange(len(y)), f[0])
Ztr, Zte = standardize(X[tr], X[te])
for mode in ("orig", "add", "scale"):
    t0 = time.time()
    g, gt = vote_boost(Ztr, Zte, 1, mode)
    print(mode, "acc", round(float(hits(g, gt, y[tr], y[te]).mean()), 4), "time", round(time.time()-t0,1))
# occupancy distribution
W = train_map(Ztr, 1000, 7, passes=200)
n = np.bincount(dist(Ztr, W).argmin(1), minlength=49)
print("occupancy min/median/max:", n.min(), np.median(n), n.max())
```

```
script: scripts/step02.py
exit code: 1   time: 0.09 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261222-144001/idea_261/scripts/step02.py", line 33, in <module>
    Ztr, Zte = standardize(X[tr], X[te])
                                    ^^
NameError: name 'te' is not defined. Did you mean: 'tr'?

```

## run_python Compare three boost interpretations on one rqa fold

```python
import time
import numpy as np
from movement_lab import (train_map, dist, links, top_vectors, unit_rows, kmeans,
                          GROUPS, load, standardize, hits, folds)

def vote_boost(Ztr, Zte, seed, mode, maps=20, size=7, passes=200):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W)
        n = np.bincount(a, minlength=len(W)).astype(float)
        mx = max(n.max(), 1.0)
        if mode == "orig":
            C = C + np.diag(2.0 * n)
        elif mode == "add":
            C = C + np.diag(0.5 + 3.0 * (n / mx))
        elif mode == "scale":
            C = C + np.diag(2.0 * n * (0.5 + 3.0 * (n / mx)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("rqa")
f = folds(child, 1, 9)
te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
for mode in ("orig", "add", "scale"):
    t0 = time.time()
    g, gt = vote_boost(Ztr, Zte, 1, mode)
    print(mode, "acc", round(float(hits(g, gt, y[tr], y[te]).mean()), 4), "time", round(time.time()-t0,1))
W = train_map(Ztr, 1000, 7, passes=200)
n = np.bincount(dist(Ztr, W).argmin(1), minlength=49)
print("occupancy min/median/max:", n.min(), np.median(n), n.max())
```

```
script: scripts/step03.py
exit code: 0   time: 5.12 s
--- stdout ---
orig acc 0.7708 time 1.6
add acc 0.7708 time 1.6
scale acc 0.7708 time 1.7
occupancy min/median/max: 0 7.0 28

```

## run_python 9-fold rqa seed-1 comparison of orig / add / scale boosts

```python
import time
import numpy as np
from movement_lab import (train_map, dist, links, top_vectors, unit_rows, kmeans,
                          GROUPS, load, standardize, hits, folds)

def vote_boost(Ztr, Zte, seed, mode, maps=20, size=7, passes=200):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W)
        n = np.bincount(a, minlength=len(W)).astype(float)
        mx = max(n.max(), 1.0)
        if mode == "orig":
            C = C + np.diag(2.0 * n)
        elif mode == "add":
            C = C + np.diag(0.5 + 3.0 * (n / mx))
        elif mode == "scale":
            C = C + np.diag(2.0 * n * (0.5 + 3.0 * (n / mx)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("rqa")
f = folds(child, 1, 9)
out = {"orig": [], "add": [], "scale": []}
for mode in out:
    t0 = time.time()
    for te in f:
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        g, gt = vote_boost(Ztr, Zte, 1, mode)
        out[mode].append(float(hits(g, gt, y[tr], y[te]).mean()))
    print(mode, "rqa seed1 mean:", round(float(np.mean(out[mode])), 4), "time", round(time.time()-t0,1))
```

```
script: scripts/step04.py
exit code: 0   time: 42.59 s
--- stdout ---
orig rqa seed1 mean: 0.794 time 14.5
add rqa seed1 mean: 0.7986 time 14.0
scale rqa seed1 mean: 0.7986 time 14.1

```

## run_python Check autocorr seed-1: orig vs occupancy-scaled boosts (with clipping)

```python
import time
import numpy as np
from movement_lab import (train_map, dist, links, top_vectors, unit_rows, kmeans,
                          GROUPS, load, standardize, hits, folds)

def vote_boost(Ztr, Zte, seed, mode, maps=20, size=7, passes=200):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W)
        n = np.bincount(a, minlength=len(W)).astype(float)
        mx = max(n.max(), 1.0)
        if mode == "orig":
            C = C + np.diag(2.0 * n)
        elif mode == "add":
            C = C + np.diag(0.5 + 3.0 * (n / mx))
        elif mode == "scale":
            C = C + np.diag(2.0 * n * (0.5 + 3.0 * (n / mx)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
f = folds(child, 1, 9)
out = {"orig": [], "add": [], "scale": []}
for mode in out:
    for te in f:
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
        g, gt = vote_boost(Ztr, Zte, 1, mode)
        out[mode].append(float(hits(g, gt, y[tr], y[te]).mean()))
    print(mode, "autocorr seed1 mean:", round(float(np.mean(out[mode])), 4))
```

```
script: scripts/step05.py
exit code: 0   time: 49.61 s
--- stdout ---
orig autocorr seed1 mean: 0.9653
add autocorr seed1 mean: 0.963
scale autocorr seed1 mean: 0.9653

```

## score Occupancy-scaled diagonal boost (0.5 + 3*n/max_n) replaces 2.0*bincount(a) in each map's link matrix

```python
import numpy as np
from movement_lab import (train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W)
        n = np.bincount(a, minlength=len(W)).astype(float)
        mx = max(n.max(), 1.0)
        C = C + np.diag(0.5 + 3.0 * (n / mx))          # occupancy-scaled diagonal boost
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
mean 0.8883, best so far 0.8872 on the same seeds: +0.0012 (standard error 0.0008; children better / worse: 4 / 1)
  rqa       0.8113  (+0.0006)
  autocorr  0.9653  (+0.0017)
time 20.4 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: in each of the 20 maps of vote_links, replaced the fixed diagonal boost 2.0*bincount(a) with the occupancy-scaled boost 0.5 + 3.0*(n_i/max_n), keeping everything else (clip at 2, 20 maps, 7x7 size, 200 passes, spectral clustering of the segment graph).

Scores (score call, rqa + autocorr vs current best): mean 0.8883 vs 0.8872, +0.0012 — below the 0.005 threshold, so the difference says nothing. Local checks agreed: on rqa seed 1 the variant was +0.005 vs original (0.7986 vs 0.794, unclipped) and on autocorr seed 1 it was -0.002 (0.9630 vs 0.9653). I also tested the alternative reading "multiply the 2*n diagonal by the occupancy factor" locally: identical accuracy to both on rqa seed 1 and on autocorr seed 1, so no variant of the idea showed a real effect.

Verdict: the idea does not help. Most likely reason: the added diagonal boost is at most ~3.5, tiny compared with the link counts it replaces (2*n_i, up to ~56) and with the off-diagonal link counts (tens), so it is effectively a no-op; and occupancy information was already carried implicitly by the original 2*n_i boost, so rescaling it changes the spectral cut only marginally (guess: crawled segments are already separable via their cross-node link pattern, not via the diagonal).
