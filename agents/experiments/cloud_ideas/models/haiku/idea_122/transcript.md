# Shared-neighbour similarity for the co-association matrix

In vote_links, after S is built from the maps and before top_vectors, take the training co-association matrix S and keep for each row its 10 largest entries (set the others to 0). Build the shared-neighbour matrix SNN = Kn @ Kn.T / 10, where Kn is this sparse 0/1 matrix, and set S_new = S + 0.5 * SNN. Use S_new in place of S for top_vectors and kmeans. Leave the test-side formula T unchanged, and recompute T from the same maps as now.

Why: Two segments of the same task are often not put in the same node, but they are both linked to the same neighbouring nodes. Adding the overlap of their strongest neighbours should pull such segments together without changing the map itself, which may help the crawling and cone shuffle run split in rqa.

## run_python one feature set, one seed: runs, time, groups

```python
import sys, time
import numpy as np
sys.path.insert(0, "/home/claude/desks/haiku/idea_122")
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
exit code: 0   time: 0.5 s
--- stdout ---
time 0.4 s
groups [0, 1, 2, 3, 4, 5, 6] [0, 1, 2, 3, 4, 5, 6]
sizes 384 48

```

## score shared-neighbour term from top-10 co-association entries, S + 0.5 * SNN

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows

GROUPS = 7


def vote_links_snn(Ztr, Zte, seed, maps=20, size=7, passes=200, k=10):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # shared-neighbour term: keep the k strongest entries of each row of S
    Kn = np.zeros_like(S)
    idx = np.argsort(-S, axis=1)[:, :k]
    rows = np.arange(len(S))[:, None]
    Kn[rows, idx] = 1.0
    SNN = Kn @ Kn.T / k
    S_new = S + 0.5 * SNN
    w, U, d = top_vectors(S_new, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links_snn(Ztr, Zte, seed)

```

```
mean 0.8843, best so far 0.8872 on the same seeds: -0.0029 (standard error 0.0012; children better / worse: 2 / 12)
  rqa       0.8056  (-0.0052)
  autocorr  0.9630  (-0.0006)
time 28.3 s. Score calls left: 2.
```

## Summary

```
Built: in vote_links, after the 20 maps give S, each row keeps its 10 largest entries (0/1 matrix Kn), SNN = Kn @ Kn.T / 10, and S_new = S + 0.5 * SNN goes into top_vectors and kmeans. The test-side T and the rest are unchanged. Test: runs in about 0.4 s on one split, 7 groups. Score: mean 0.8843 vs 0.8872 (-0.0029), rqa 0.8056 (-0.0052), autocorr 0.9630 (-0.0006); 2 children better, 12 worse. Most likely reason (guess): the top-10 neighbours of a row already sit in the same big co-association blocks, so the added overlap mainly reinforces the existing large groups and blurs the small cone shuffle run and bench jumping boundary.
```

