# Sharpen links by raising to power before voting

Before feeding link matrices into the voting, apply L_ij = L_ij^2 (element-wise square) to each map's raw link matrix L. This amplifies strong co-occurrences and suppresses weak ones. Then proceed with the existing spectral reading and vote averaging.

Why: Squaring sharpens the contrast between frequently linked node pairs (real structure) and weakly linked pairs (noise), potentially improving the spectral clustering signal-to-noise ratio.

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

## run_python time and sanity of squared-link vote on autocorr, seed 1

```python
import time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS, score

def cluster_sq(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        L = links(Ztr, W).astype(np.float64)
        L = L * L
        C = L + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

from movement_lab import load, standardize, folds
X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
A, B = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster_sq(A, B, 1)
print("time", time.time() - t0, "groups tr", len(set(gtr)), "groups te", len(set(gte)))
```

```
script: scripts/step01.py
exit code: 0   time: 2.3 s
--- stdout ---
time 2.158853054046631 groups tr 7 groups te 7

```

## run_python local head-to-head: squared links vs current best on autocorr and tsfresh

```python
import numpy as np
from movement_lab import load, standardize, folds, hits, vote_links, train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS

def cluster_sq(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        L = links(Ztr, W).astype(np.float64)
        L = L * L
        C = L + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

best = lambda Ztr, Zte, seed: vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

for s in ("autocorr", "tsfresh"):
    X, y, child = load(s)
    for seed in (1, 2):
        accs_sq, accs_b = [], []
        for te in folds(child, seed, 9)[:3]:
            tr = np.setdiff1d(np.arange(len(y)), te)
            A, B = standardize(X[tr], X[te])
            accs_sq.append(hits(*cluster_sq(A, B, seed), y[tr], y[te]).mean())
            accs_b.append(hits(*best(A, B, seed), y[tr], y[te]).mean())
        print(s, seed, "sq", round(float(np.mean(accs_sq)),4), "best", round(float(np.mean(accs_b)),4))
```

```
script: scripts/step02.py
exit code: 0   time: 47.23 s
--- stdout ---
autocorr 1 sq 0.9444 best 0.9444
autocorr 2 sq 0.8958 best 0.8958
tsfresh 1 sq 0.9653 best 0.9722
tsfresh 2 sq 0.9375 best 0.9375

```

## score vote_links with link matrix squared before normalizing and averaging

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        L = links(Ztr, W).astype(np.float64)
        L = L * L                      # sharpen: square the co-occurrence counts
        C = L + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8926, best so far 0.8944 on the same seeds: -0.0019 (standard error 0.0023; children better / worse: 14 / 18)
  rqa       0.6354  (-0.0023)
  autocorr  0.9039  (-0.0023)
  spectr    0.9815  (+0.0000)
  mix       0.9734  (-0.0046)
  tsfresh   0.9688  (+0.0000)
time 37.0 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the current best vote_links method (30 short robust 8x8 maps, 100 passes, clipped features to ±3), with the ONE change of squaring each map's raw link matrix L_ij -> L_ij^2 before adding the diagonal self-link term, normalizing, and averaging into the segment-similarity matrix for spectral reading. Result on the fixed scorer: mean 0.8926 vs best 0.8944 (-0.0019, se 0.0023; 14 children better / 18 worse) — i.e. no improvement, if anything a hair worse, within seed noise. Local head-to-head on autocorr and tsfresh agreed (near ties, one fold worse). Most likely reason: the links are already small integer counts, and row-normalization rescales each node's row anyway, so squaring mostly just rebalances the co-occurrence counts against the diagonal bincount term (making weak links relatively weaker vs self-links) rather than adding real signal; the spectral reading of the averaged matrix is apparently insensitive to this monotone reshaping. Not worth keeping.
