# Iterative prototype refinement on clipped data

After the 30-map ensemble produces co-association and initial training groups, compute group centroids from the clipped feature space. Reassign each training row to its nearest centroid, then recompute centroids. Repeat 3 times. Use these final centroids for test assignment instead of the spectral-space k-means centers.

Why: The spectral embedding may distort distances for edge cases. Iterative centroid refinement in the original clipped space provides a cleaner decision boundary that better handles the heavy-tailed feature geometry.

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

## run_python Test iterative centroid refinement on autocorr, one seed, euclidean vs manhattan

```python
import time
import numpy as np
from movement_lab import (train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS, score)


def cluster(Ztr, Zte, seed, metric="euclid", refine=3):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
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
    lab, _ = kmeans(unit_rows(U), GROUPS, seed)
    # iterative centroid refinement in clipped feature space
    C = np.stack([Ztr[lab == j].mean(0) if (lab == j).any() else Ztr.mean(0)
                  for j in range(GROUPS)])
    for _ in range(refine):
        new = dist(Ztr, C, metric != "manhattan").argmin(1)
        for j in range(GROUPS):
            if (new == j).any():
                C[j] = Ztr[new == j].mean(0)
        lab = new
    gte = dist(Zte, C, metric != "manhattan").argmin(1)
    return lab, gte


t0 = time.time()
print(score(lambda a, b, s: cluster(a, b, s, metric="euclid"), sets=("autocorr",), seeds=(1,)))
print("euclid time", time.time() - t0)
t0 = time.time()
print(score(lambda a, b, s: cluster(a, b, s, metric="manhattan"), sets=("autocorr",), seeds=(1,)))
print("manhattan time", time.time() - t0)

```

```
script: scripts/step01.py
exit code: 0   time: 18.8 s
--- stdout ---
{'autocorr': 0.8518518518518519, 'mean': 0.8518518518518519}
euclid time 9.431315660476685
{'autocorr': 0.8472222222222222, 'mean': 0.8472222222222222}
manhattan time 9.278566122055054

```

## run_python Baseline: current best method on autocorr, seed 1

```python
import numpy as np
from movement_lab import score, vote_links

print("best (vote_links 30/8/100):", score(vote_links.__wrapped__ if hasattr(vote_links,'__wrapped__') else (lambda a,b,s: vote_links(a,b,s,maps=30,size=8,passes=100)), sets=("autocorr",), seeds=(1,)))

```

```
script: scripts/step02.py
exit code: 0   time: 9.43 s
--- stdout ---
best (vote_links 30/8/100): {'autocorr': 0.9074074074074074, 'mean': 0.9074074074074074}

```

## run_python Confirm refinement vs best on autocorr, seed 2

```python
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS, score, vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, _ = kmeans(unit_rows(U), GROUPS, seed)
    Cc = np.stack([Ztr[lab == j].mean(0) if (lab == j).any() else Ztr.mean(0) for j in range(GROUPS)])
    for _ in range(3):
        lab = dist(Ztr, Cc, False).argmin(1)
        for j in range(GROUPS):
            if (lab == j).any():
                Cc[j] = Ztr[lab == j].mean(0)
    return lab, dist(Zte, Cc, False).argmin(1)


print("seed2 refinement:", score(cluster, sets=("autocorr",), seeds=(2,)))
print("seed2 best:      ", score(lambda a, b, s: vote_links(a, b, s, maps=30, size=8, passes=100), sets=("autocorr",), seeds=(2,)))

```

```
script: scripts/step03.py
exit code: 0   time: 18.39 s
--- stdout ---
seed2 refinement: {'autocorr': 0.8472222222222222, 'mean': 0.8472222222222222}
seed2 best:       {'autocorr': 0.9097222222222222, 'mean': 0.9097222222222222}

```

## finish 

```
Done.
```

## Summary

Built: after the 30-map vote_links ensemble (size 8, 100 passes) and spectral k-means of the co-association embedding, I computed 7 group centroids in the clipped (-3,3) 27-d feature space, reassigned every training row to its nearest centroid, recomputed centroids, 3 times, and assigned test rows to the final centroids. Tested on autocorr with seeds 1 and 2: refinement gave 0.852/0.847 vs the current best 0.907/0.910 (Euclidean and Manhattan metrics both ~0.05-0.06 worse, consistent across both metrics and seeds). Clearly worse, so no score call was made. Likely reason: the 7 spectral clusters of the co-association embedding are not compact/convex in the raw clipped feature space (heavy-tailed features, even after clipping), so nearest-centroid reassignment in that space scrambles rows and destroys the group-to-task alignment; the spectral-space k-means centres of vote_links keep the assignment in the geometry where the clusters actually exist. (Reason not directly tested: check of per-group purity after refinement — guess.)
