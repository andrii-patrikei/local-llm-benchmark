# Keep extreme training rows out of map training only

In cluster(), before the maps are trained, compute for each training row its Manhattan distance to the nearest node of one short pilot map, W0 = train_map(Ztr, seed, 7, passes=50). Mark a row as extreme when that distance is above the 97.5th percentile of all training distances. Inside vote_links, pass only the non-extreme rows (Ztr[keep]) to train_map for each map. Keep all rows in the a and T assignments, the links and the spectral step as now. So the extreme rows are still placed and linked, but they cannot pull the nodes.

Why: A few crawling or cone shuffle segments that differ strongly from their task may drag a node into the wrong region, and the links then spread the error. Leaving them out of the map training while still placing them tests whether they are mistakes, without throwing them away from the grouping.

## run_python one feature set, one seed: runs, time, groups

```python
import sys, time
import numpy as np
sys.path.insert(0, "/home/claude/desks/haiku/idea_123")
import movement_lab as ml
from method import cluster

X, y, child = ml.load("rqa")
folds_ = ml.folds(child, 1)
tr = np.concatenate(folds_[1:])
te = folds_[0]
Ztr, Zte = ml.standardize(X[tr], X[te])
t = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time() - t, 2), "s")
print("groups", sorted(set(int(g) for g in gtr)), sorted(set(int(g) for g in gte)))
print("sizes", len(gtr), len(gte))

```

```
script: scripts/step01.py
exit code: 0   time: 0.49 s
--- stdout ---
time 0.39 s
groups [0, 1, 2, 3, 4, 5, 6] [0, 1, 2, 3, 4, 5, 6]
sizes 384 48

```

## score pilot map flags 2.5% extreme training rows; they are left out of map training only

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows

GROUPS = 7


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    # pilot map: rows far from every node of it are treated as extreme
    W0 = train_map(Ztr, seed, 7, passes=50)
    d0 = dist(Ztr, W0).min(1)
    keep = d0 <= np.quantile(d0, 0.975)
    Zk = Ztr[keep]
    maps, passes, size = 20, 200, 7
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Zk, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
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
mean 0.8872, best so far 0.8872 on the same seeds: +0.0000 (standard error 0.0021; children better / worse: 7 / 14)
  rqa       0.8067  (-0.0041)
  autocorr  0.9676  (+0.0041)
time 27.9 s. Score calls left: 2.
```

## Summary

```
Built: a pilot map (7x7, 50 passes) on the training rows gives each row its distance to the nearest node. Rows above the 97.5th percentile are marked extreme and left out of the training of the 20 maps only; all rows are still assigned, linked and placed as before. Test: runs in about 0.4 s on one split, 7 groups. Score: mean 0.8872 vs 0.8872 (+0.0000, standard error 0.0021), rqa 0.8067 (-0.0041), autocorr 0.9676 (+0.0041); 7 children better, 14 worse. Result is no clear change. Most likely reason (guess): the extreme segments are mostly real movement variety (the crawling pair and the varied cone shuffle runs), so removing them from training makes the nodes cover less of the tasks, which cancels the gain from cleaner nodes.
```

