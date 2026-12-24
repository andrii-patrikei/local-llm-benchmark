# Merge by bottleneck density

After accumulating S, compute top_vectors(S, 12) and kmeans(unit_rows(U), 12, seed). For each pair of current clusters, compute the 25th percentile of S over all cross-cluster row pairs. Repeatedly merge the pair with the largest 25th-percentile value, recompute cross-cluster percentiles, and stop at 7 clusters. Project test rows into the same 12-dimensional embedding as in vote_links, assign each test row to the nearest of the 12 centres, then translate it through the recorded merges.

Why: Duplicate crawling halves should be uniformly connected throughout, whereas cone shuffle and bench jumping are joined only by a thin bridge. A bottleneck-density merge therefore merges the crawling halves first, while mean-based merging can be fooled by the bridge.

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

## run_python Test bottleneck-density merge on rqa seed 1

```python
import time, numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, score, GROUPS

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 12)
    lab12, centres = kmeans(unit_rows(U), 12, seed)
    # clusters as lists of row indices
    clusters = [np.where(lab12 == j)[0] for j in range(12)]
    # track which initial ids in each cluster
    members_init = [[j] for j in range(12)]
    while len(clusters) > 7:
        best = (-np.inf, -1, -1)
        for i in range(len(clusters)):
            for j in range(i+1, len(clusters)):
                vals = S[np.ix_(clusters[i], clusters[j])]
                q = np.percentile(vals, 25)
                if q > best[0]:
                    best = (q, i, j)
        _, i, j = best
        clusters[i] = np.concatenate([clusters[i], clusters[j]])
        members_init[i] = members_init[i] + members_init[j]
        del clusters[j]; del members_init[j]
    init_to_final = {}
    for f, ids in enumerate(members_init):
        for init in ids: init_to_final[init] = f
    lab = np.array([init_to_final[v] for v in lab12])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    init_te = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    lab_te = np.array([init_to_final[v] for v in init_te])
    return lab, lab_te

t0=time.time()
print(score(cluster, sets=("rqa",), seeds=(1,)))
print("elapsed", round(time.time()-t0,1))

```

```
script: scripts/step01.py
exit code: 0   time: 1.51 s
--- stdout ---
{'rqa': 0.5578703703703703, 'mean': 0.5578703703703703}
elapsed 1.4

```

## run_python Baseline rqa seed 1 for comparison

```python
import time
from movement_lab import score
from best import cluster
t0=time.time(); print(score(cluster, sets=("rqa",), seeds=(1,))); print(round(time.time()-t0,1))

```

```
script: scripts/step02.py
exit code: 0   time: 1.38 s
--- stdout ---
{'rqa': 0.8055555555555556, 'mean': 0.8055555555555556}
1.3

```

## finish 

```
Done.
```

## Summary

Built the specified bottleneck-density variant: replicated vote_links accumulation (20 maps, size 7, passes 200, clip ±2), used top_vectors(S, 12) and kmeans on unit_rows(U) for 12 initial clusters, then repeatedly merged the pair with the largest 25th-percentile of cross-cluster S values until 7 clusters remained, projecting test rows into the same 12-D embedding and translating nearest-centre assignments through the merges.

Single-set check (rqa, seed 1): 0.558 vs current best 0.806 on the same set/seed. This is clearly worse, so no further tuning or rescue was attempted and no full score call was made.

Most likely reason (guess, untested): the 25th-percentile cross-cluster statistic does not separate uniformly-connected crawling halves from thinly-bridged pairs in S — or the extra 12-cluster kmeans step loses the structure that direct 7-cluster spectral clustering retains.
