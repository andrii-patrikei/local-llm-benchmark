# Place test rows by vote of nearest training rows in the embedding

Keep vote_links as it is up to the line that computes V. Instead of comparing V with the k-means centres, take for each test row the 7 nearest training rows in the space of V_train (the unit-row embedding of the training segments, U, before the k-means step), using Euclidean distance. The group of the test row is the most frequent group label lab among those 7 neighbours; ties go to the nearest one. Implement it with dist-style broadcasting on the k x k distances. Keep the same S, T, U and lab as before.

Why: The centres of k-means are pulled towards the large crawling group, so a shuttle run or bench jump that sits near the border gets the wrong group. The nearest training rows follow the local shape of the clusters and need no extra assumption about their size.

## run_python check it runs on rqa, one seed, count groups and time

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans

MAPS, SIZE, PASSES, GROUPS, K_NN = 20, 7, 200, 7, 7


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    # same training steps as vote_links
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(MAPS):
        W = train_map(Ztr, 1000 * seed + i, SIZE, passes=PASSES)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / MAPS
        T += Q[np.ix_(b, a)] / MAPS
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    Vtr = unit_rows(U)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    # placing: vote of the K_NN nearest training rows in the embedding
    D = ((V[:, None, :] - Vtr[None]) ** 2).sum(2)
    nn = np.argsort(D, axis=1, kind="stable")[:, :K_NN]
    test = np.empty(len(Zte), dtype=int)
    for i in range(len(Zte)):
        labs = lab[nn[i]]                      # ordered nearest first
        counts = np.bincount(labs, minlength=GROUPS)
        top = counts.max()
        test[i] = next(l for l in labs if counts[l] == top)   # ties go to the nearest
    return lab, test

```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---

```

## run_python rqa, seed 1: does it run, groups, time

```python
import sys, time
sys.path.insert(0, "/home/claude/desks/haiku/idea_109")
import numpy as np
import movement_lab as ml
from cand import cluster

X, y, child = ml.load("rqa")
t = time.time()
folds = ml.folds(child, 1)
tr = folds[0]
te = folds[1]
Z = ml.standardize(X[np.concatenate(tr)], X)[1] if False else None
print("folds ok", len(folds), round(time.time() - t, 2))
r = ml.score(cluster, sets=("rqa",), seeds=(1,))
print(r)
print("time", round(time.time() - t, 2))

```

```
script: scripts/step02.py
exit code: 0   time: 3.61 s
--- stdout ---
folds ok 9 0.0
{'rqa': 0.8009259259259259, 'mean': 0.8009259259259259}
time 3.52

```

## score placing by vote of 7 nearest training rows in the embedding

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans

MAPS, SIZE, PASSES, GROUPS, K_NN = 20, 7, 200, 7, 7


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    # same training steps as vote_links
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(MAPS):
        W = train_map(Ztr, 1000 * seed + i, SIZE, passes=PASSES)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / MAPS
        T += Q[np.ix_(b, a)] / MAPS
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    Vtr = unit_rows(U)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    # placing: vote of the K_NN nearest training rows in the embedding
    D = ((V[:, None, :] - Vtr[None]) ** 2).sum(2)
    nn = np.argsort(D, axis=1, kind="stable")[:, :K_NN]
    test = np.empty(len(Zte), dtype=int)
    for i in range(len(Zte)):
        labs = lab[nn[i]]                      # ordered nearest first
        counts = np.bincount(labs, minlength=GROUPS)
        top = counts.max()
        test[i] = next(l for l in labs if counts[l] == top)   # ties go to the nearest
    return lab, test

```

```
mean 0.8866, best so far 0.8872 on the same seeds: -0.0006 (standard error 0.0012; children better / worse: 6 / 7)
  rqa       0.8096  (-0.0012)
  autocorr  0.9635  (+0.0000)
time 28.5 s. Score calls left: 2.
```

## Summary

```
Built cand.py: same vote_links steps, but test rows are placed by majority vote of their 7 nearest training rows in the unit-row embedding (ties to the nearest), instead of the nearest k-means centre. Ran on rqa seed 1 (0.801, 7 groups, 3.5 s). Full score: mean 0.8866 vs best 0.8872 (-0.0006, SE 0.0012, 6 children better / 7 worse); rqa 0.8096 (-0.0012), autocorr 0.9635 (+0.0000). No gain. Most likely reason (guess): the training rows already sit close to the k-means centres in the embedding, so nearest-neighbour voting gives almost the same group as the centre rule; the boundary cases that matter are few.
```

