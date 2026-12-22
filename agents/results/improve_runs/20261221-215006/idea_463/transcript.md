# Widen links to second-best-2 neighborhood

Keep clipping, 30 maps, size=8, and the ensemble readout unchanged. For each map, after computing each row's best node, also record its second-best node. Build the co-association matrix by incrementing entries not just when two rows share the best node, but when two rows share a best node OR share the pair {best, second-best}. Average the 30 co-association matrices as usual and feed into the existing spectral reading.

Why: With 432 rows and 64 nodes, many rows have close second-best nodes; counting shared second-best neighbors thickens the link graph and reduces sparsity, which should help spectral clustering separate task groups more cleanly.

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

## run_python run the widened-links vote on autocorr, seed 1

```python
import time
import numpy as np
from movement_lab import train_map, top_vectors, kmeans, unit_rows, dist, load, standardize, GROUPS, hits
from movement_lab import folds


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        k = len(W)
        A = dist(Ztr, W).argsort(1)[:, :2]
        B = dist(Zte, W).argsort(1)[:, :2]
        a1, a2 = A[:, 0], A[:, 1]
        b1, b2 = B[:, 0], B[:, 1]
        pa = np.minimum(a1, a2).astype(np.int64) * k + np.maximum(a1, a2)
        pb = np.minimum(b1, b2).astype(np.int64) * k + np.maximum(b1, b2)
        S += (a1[:, None] == a1[None, :]) | (pa[:, None] == pa[None, :])
        T += (a1[None, :] == b1[:, None]) | (pa[None, :] == pb[:, None])
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


X, y, child = load("autocorr")
te = folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time() - t0, 1), "groups", len(set(gtr) | set(gte)), "acc", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 1.89 s
--- stdout ---
time 1.8 groups 7 acc 0.9375

```

## score 30-map vote where two rows are alike if they share the best node OR the unordered {best, second-best} pair; same spectral readout as best.py

```python
import numpy as np
from movement_lab import train_map, top_vectors, kmeans, unit_rows, dist, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        k = len(W)
        A = dist(Ztr, W).argsort(1)[:, :2]
        B = dist(Zte, W).argsort(1)[:, :2]
        a1, a2 = A[:, 0], A[:, 1]
        b1, b2 = B[:, 0], B[:, 1]
        pa = np.minimum(a1, a2).astype(np.int64) * k + np.maximum(a1, a2)
        pb = np.minimum(b1, b2).astype(np.int64) * k + np.maximum(b1, b2)
        S += (a1[:, None] == a1[None, :]) | (pa[:, None] == pa[None, :])
        T += (a1[None, :] == b1[:, None]) | (pa[None, :] == pb[:, None])
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8928, best so far 0.8944 on the same seeds: -0.0016 (standard error 0.0022; children better / worse: 15 / 21)
  rqa       0.6586  (+0.0208)
  autocorr  0.9109  (+0.0046)
  spectr    0.9850  (+0.0035)
  mix       0.9722  (-0.0058)
  tsfresh   0.9375  (-0.0312)
time 22.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the 30-map vote of best.py (clip ±3, size=8, 100 passes, spectral readout), but with the co-association thickened so that two training rows count as alike when they share the best node OR the unordered {best, second-best} pair; test rows are matched the same way and embedded in the same spectral space. Scored mean 0.8928 vs best 0.8944 on the same seeds (Δ = −0.0016, SE 0.0022) — indistinguishable from noise, with a real drop on tsfresh (−0.031). Most likely reason: the pair-sharing is largely redundant with the links()-based thickening already present in vote_links (which counts best/second-best node pairs), and the extra OR-links blur boundaries between adjacent nodes, hurting the heavier-tailed tsfresh set; the rqa gain (+0.021) is offset by losses elsewhere. The idea does not improve on the current best.
