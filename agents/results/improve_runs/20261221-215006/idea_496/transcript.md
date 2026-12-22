# Larger ensemble at 60 maps, 50 passes

Keep clipping at ±3 and size=8. Use 60 maps instead of 30, but keep passes=50 per map (total work: 3000, same as 30×100). Average all 60 co-association matrices and use the same spectral reading and test placement. The extra maps with shorter annealing should still converge enough since 50 passes covers most updates for a 64-node grid with 432 rows.

Why: More maps with moderate passes gives better noise averaging in the co-association matrix than 30 maps at full convergence, since map diversity (different initializations) matters more than individual map polish for the ensemble consensus.

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python inspect vote_links and read_links

```python
import inspect, movement_lab
src = inspect.getsource(movement_lab.vote_links)
print(src)
print("---")
print(inspect.getsource(movement_lab.read_links)[:2000])
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
def vote_links(Ztr, Zte, seed, maps=10, size=5, passes=200):
    """Several short robust maps vote: two segments are alike if the maps put them into the
    same node or into linked nodes. Then spectral clustering of the segments."""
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
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)      # test rows, same space
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

---
def read_links(Z, W, seed, manhattan=True):
    """Groups of nodes that are strongly linked by the data (spectral clustering of links())."""
    used = np.unique(dist(Z, W, manhattan).argmin(1))
    U = top_vectors(links(Z, W, manhattan)[np.ix_(used, used)] + 1e-9, GROUPS)[1]
    lab = np.zeros(len(W), int)
    lab[used] = kmeans(unit_rows(U), GROUPS, seed)[0]
    empty = np.setdiff1d(np.arange(len(W)), used)
    if len(empty):
        lab[empty] = lab[used[dist(W[empty], W[used], manhattan).argmin(1)]]
    return lab


```

## run_python test 60 maps x 50 passes on one fold, check timing and groups

```python
import time, numpy as np
from movement_lab import load, standardize, score, GROUPS
import movement_lab as ml
print("GROUPS =", GROUPS)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return ml.vote_links(Ztr, Zte, seed, maps=60, size=8, passes=50)

X, y, ch = load("autocorr")
folds = ml.folds(ch, 1, 9)
tr = folds[0]; te = folds[1]
Ztr, Zte = ml.standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time()-t0, "groups", len(set(gtr.tolist())), len(set(gte.tolist())))
print("acc on test fold:", ml.hits(gtr, gte, y[tr], y[te]))
```

```
script: scripts/step02.py
exit code: 0   time: 0.41 s
--- stdout ---
GROUPS = 7
time 0.32890868186950684 groups 7 6
acc on test fold: [ True  True False  True  True  True  True  True  True  True False  True
  True  True  True  True  True  True False  True False  True  True  True
  True  True False  True  True False  True  True False  True False  True
 False  True  True  True  True  True False  True  True  True  True  True]

```

## score 60 maps at 50 passes (same total work as 30x100) instead of 30x100

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=60, size=8, passes=50)
```

```
mean 0.8861, best so far 0.8944 on the same seeds: -0.0083 (standard error 0.0023; children better / worse: 9 / 30)
  rqa       0.6030  (-0.0347)
  autocorr  0.9005  (-0.0058)
  spectr    0.9815  (+0.0000)
  mix       0.9780  (+0.0000)
  tsfresh   0.9676  (-0.0012)
time 27.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed variant: vote_links with 60 maps × 50 passes (same total work as the best 30 × 100), clipping at ±3, size=8, identical spectral reading and test placement. Verified locally it runs fast and yields 7 groups. Scored on all five feature sets: mean 0.8861 vs current best 0.8944 (−0.0083, exceeding the ~0.005 seed-to-seed step; 9 children better vs 30 worse). Per-set: rqa −0.0347, autocorr −0.0058, spectr/mix unchanged, tsfresh −0.0012. Conclusion: the idea fails — more maps with halved annealing do not improve the co-association consensus; the drop is concentrated in the weakest feature set (rqa), suggesting the shorter 50-pass maps converge less reliably there and the added diversity cannot compensate. Likely reason: individual map quality (full convergence) matters more than map count for consensus, especially on heavy-tailed rqa features; the diversity-vs-polish tradeoff assumed by the idea is not favorable at this work budget.
