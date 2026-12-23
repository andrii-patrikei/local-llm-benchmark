# Drop one feature from each highly correlated pair

Inside cluster(), before the clipping, compute the correlation matrix of the 27 columns of Ztr using only the training rows. Walk through the pairs (i, j) with i < j in order and mark j for removal when abs(corr[i, j]) > 0.9 and j is not already removed. Keep the other columns. Apply the same column selection to Ztr and Zte, then clip to -2..2 and call vote_links as now on the reduced matrices. The map, the links and the spectral step stay unchanged.

Why: Many of the 27 features measure nearly the same movement, so rqa and autocorr give some properties twice as much weight in the distance. Removing one copy of each near-duplicate pair should let the rarer, task-specific features matter, such as the ones that separate crawling from cone shuffle run.

## run_python one feature set, one seed: runs, time, number of groups

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    C = np.corrcoef(Ztr, rowvar=False)
    C = np.nan_to_num(C)
    keep = np.ones(Ztr.shape[1], dtype=bool)
    for j in range(Ztr.shape[1]):
        for i in range(j):
            if keep[i] and abs(C[i, j]) > 0.9:
                keep[j] = False
                break
    Ztr, Zte = Ztr[:, keep], Zte[:, keep]
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

```

```
script: scripts/step01.py
exit code: 0   time: 0.09 s
--- stdout ---

```

## run_python one feature set, one seed: runs, time, groups

```python
import sys, time
import numpy as np
sys.path.insert(0, "/home/claude/desks/haiku/idea_121")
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
print("groups", sorted(set(gtr)), sorted(set(gte)))
print("n kept columns check", Ztr.shape)

```

```
script: scripts/step02.py
exit code: 0   time: 0.38 s
--- stdout ---
time 0.28 s
groups [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)] [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)]
n kept columns check (384, 27)

```

## score drop one feature from each pair with |corr| > 0.9 on training rows

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    C = np.corrcoef(Ztr, rowvar=False)
    C = np.nan_to_num(C)
    keep = np.ones(Ztr.shape[1], dtype=bool)
    for j in range(Ztr.shape[1]):
        for i in range(j):
            if keep[i] and abs(C[i, j]) > 0.9:
                keep[j] = False
                break
    Ztr, Zte = Ztr[:, keep], Zte[:, keep]
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

```

```
mean 0.8840, best so far 0.8872 on the same seeds: -0.0032 (standard error 0.0057; children better / worse: 15 / 22)
  rqa       0.8027  (-0.0081)
  autocorr  0.9653  (+0.0017)
time 19.1 s. Score calls left: 2.
```

## Summary

```
Built: inside cluster(), the 27 columns of Ztr are checked pairwise on the training rows only, and a column is dropped when |corr| > 0.9 with an earlier column that is still kept (a greedy reading of 'one from each pair'). The reduced matrices then go through the unchanged clip and vote_links. Test: runs in about 0.3 s on one split, 7 groups. Score: mean 0.8840 vs 0.8872 (-0.0032, below noise), rqa 0.8027 (-0.0081), autocorr 0.9653 (+0.0017). Most likely reason (guess): the near-duplicate features carry the within-task shape that separates crawling from cone shuffle run, so removing them loses more than the weighting gain.
```

