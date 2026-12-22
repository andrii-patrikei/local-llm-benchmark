# Decorrelate features by whitening rotation

Before running vote_links, compute the 27x27 covariance matrix of Ztr. Find its eigenvalues and eigenvectors. Then replace each column j with a weighted sum: project Ztr onto the eigenvector basis, scale each principal component by 1/sqrt(eigenvalue + epsilon) (with epsilon = 0.01 * max eigenvalue to avoid blow-up), then project back. Apply the same linear transform to Zte. This decorrelates the 27 features so that each dimension carries independent information and Manhattan distance is no longer inflated by redundant correlated features.

Why: In rqa, many recurrence measures capture the same underlying movement regularity. When features are correlated, Manhattan distance sums their contributions multiple times, over-weighting redundant information and distorting the map geometry. Whitening equalizes the independent information each dimension carries.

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

## run_python test whitening+vote_links on rqa seed1

```python
import numpy as np, time
from movement_lab import load, standardize, folds, hits, vote_links

def whiten(Ztr, Zte, eps_frac=0.01):
    C = np.cov(Ztr.T)
    w, V = np.linalg.eigh(C)
    eps = eps_frac * w.max()
    M = V @ np.diag(1.0/np.sqrt(w + eps)) @ V.T
    return Ztr @ M, Zte @ M

def cluster_white(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = whiten(Ztr, Zte)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

X, y, child = load("rqa")
f = folds(child, 1, k=9)
tr = np.setdiff1d(np.arange(len(y)), f[0])
Ztr, Zte = standardize(X[tr], X[f[0]])
t0=time.time()
gtr, gte = cluster_white(Ztr, Zte, 1)
print("time", time.time()-t0, "groups", sorted(set(gtr)|set(gte)))
print("acc", hits(gtr, gte, y[tr], y[f[0]]))
```

```
script: scripts/step01.py
exit code: 0   time: 2.37 s
--- stdout ---
time 2.2616400718688965 groups [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)]
acc [ True  True False  True  True  True False  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True False  True  True  True  True  True  True  True False  True]

```

## run_python compare baseline vs whitened on rqa seeds 1-3

```python
import numpy as np
from movement_lab import load, standardize, folds, hits, vote_links

X, y, child = load("rqa")
for seed in (1,2,3):
    f = folds(child, seed, k=9)
    tr = np.setdiff1d(np.arange(len(y)), f[0])
    Ztr, Zte = standardize(X[tr], X[f[0]])
    def base():
        gtr, gte = vote_links(np.clip(Ztr,-2,2), np.clip(Zte,-2,2), 1, maps=20, size=7, passes=200)
        return hits(gtr, gte, y[tr], y[f[0]]).mean()
    # whitening inline
    def white(eps_frac):
        C = np.cov(Ztr.T); w,V = np.linalg.eigh(C); eps = eps_frac*w.max()
        M = V @ np.diag(1/np.sqrt(w+eps)) @ V.T
        a,b = Ztr@M, Zte@M
        gtr, gte = vote_links(np.clip(a,-2,2), np.clip(b,-2,2), 1, maps=20, size=7, passes=200)
        return hits(gtr, gte, y[tr], y[f[0]]).mean()
    print(seed, "base", base(), "white.01", white(0.01), "white.001", white(0.001))
```

```
script: scripts/step02.py
exit code: 0   time: 17.73 s
--- stdout ---
1 base 0.8125 white.01 0.9166666666666666 white.001 0.8541666666666666
2 base 0.8541666666666666 white.01 0.9583333333333334 white.001 0.9375
3 base 0.8333333333333334 white.01 0.9166666666666666 white.001 0.9166666666666666

```

## score Whiten features (covariance eigenbasis, 1/sqrt(eig+0.01*max)) before vote_links

```python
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

```
mean 0.9369, best so far 0.8872 on the same seeds: +0.0498 (standard error 0.0075; children better / worse: 39 / 6)
  rqa       0.9045  (+0.0938)
  autocorr  0.9693  (+0.0058)
time 19.4 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: whitening rotation before vote_links — compute the 27x27 covariance of Ztr, project onto its eigenvectors, scale each component by 1/sqrt(eigenvalue + 0.01*max eigenvalue), project back, apply the same linear transform to Zte, then run the unchanged vote_links (maps=20, size=7, passes=200). Score: mean 0.9369 vs best 0.8872 (+0.0498, SE 0.0075, 39 children better / 6 worse); rqa 0.9045 (+0.0938), autocorr 0.9693 (+0.0058). Local check on rqa folds 1-3 agreed (0.833 -> 0.930 mean) and eps=0.01 beat eps=0.001. Most likely reason: the 27 features are strongly correlated (redundant recurrence measures), so Manhattan distance double-counted the same regularity information and distorted the map geometry; whitening equalizes the independent information per dimension. A small epsilon floor kept the transform stable for near-zero eigenvalues.
