# Count links only for near second-best nodes

Keep vote_links as it is, but replace the links function with links_strong(Z, W). For each row, sort the Manhattan distances to all nodes and take the best distance d1 and second-best distance d2. Add 1 to C[best, second] (and to the symmetric entry) only if d2 <= 1.5 * d1. If d2 is larger, the row adds nothing to the link matrix. The diagonal term, the normalisation and the spectral step stay the same. Use links_strong inside a copy of vote_links, with maps=20, size=7, passes=200 and the clip to plus or minus 2.

Why: A segment that sits between two far-apart nodes gives a weak and unreliable link, which is what joins the rqa groups of cone shuffle run and bench jumping. Keeping only clear co-activations should sharpen the group borders, as lateral inhibition does in the brain, and the autocorr errors between shuttle runs and bench jumps should drop.

## run_python smoke test: one rqa fold, seed 1, time, 7 groups, repeatability

```python
import sys, time
import numpy as np
sys.path.insert(0, "/home/claude/desks/haiku/idea_106")
import movement_lab as ml
from strong_links import cluster
X, y, child = ml.load("rqa")
f = ml.folds(child, 1)[0]
test_idx = np.array(f)
train_idx = np.setdiff1d(np.arange(len(X)), test_idx)
Ztr, Zte = ml.standardize(X[train_idx], X[test_idx])
t = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
gtr2, gte2 = cluster(Ztr, Zte, 1)
print("time", round(time.time() - t, 1), "s")
print("groups train", sorted(set(gtr.tolist())), "test", sorted(set(gte.tolist())))
print("repeatable", np.array_equal(gtr, gtr2) and np.array_equal(gte, gte2))

```

```
script: scripts/step01.py
exit code: 0   time: 0.96 s
--- stdout ---
time 0.8 s
groups train [0, 1, 2, 3, 4, 5, 6] test [0, 1, 2, 3, 4, 5, 6]
repeatable True

```

## score links counted only when second-best distance is within 1.5x of best

```python
import numpy as np
from movement_lab import train_map, dist, top_vectors, unit_rows, kmeans


def links_strong(Z, W, manhattan=True):
    """Like links, but a row adds a link between its best and second-best node only when the
    second-best distance is at most 1.5 times the best distance."""
    D = dist(Z, W, manhattan)
    two = np.argsort(D, axis=1)[:, :2]
    d1 = D[np.arange(len(Z)), two[:, 0]]
    d2 = D[np.arange(len(Z)), two[:, 1]]
    keep = d2 <= 1.5 * d1
    C = np.zeros((len(W), len(W)))
    np.add.at(C, (two[keep, 0], two[keep, 1]), 1)
    return C + C.T


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links_strong(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8863, best so far 0.8872 on the same seeds: -0.0009 (standard error 0.0010; children better / worse: 3 / 5)
  rqa       0.8084  (-0.0023)
  autocorr  0.9641  (+0.0006)
time 30.8 s. Score calls left: 2.
```

## Summary

```
Built links_strong (same as links, but a row adds its best-second link only when the second-best Manhattan distance is at most 1.5 times the best) inside the vote_links scheme with maps=20, size=7, passes=200 and clip to plus or minus 2. Smoke test on one rqa fold: 7 groups, repeatable. Score: mean 0.8863 vs best 0.8872 (-0.0009, SE 0.0010; children better/worse 3/5); rqa 0.8084 (-0.0023), autocorr 0.9641 (+0.0006). No measurable difference, below the 0.005 threshold, so no win to check further. Most likely reason (guess, not tested): the links between nodes already carry the useful information, and the 1.5 threshold drops few rows, so the links barely change.
```

