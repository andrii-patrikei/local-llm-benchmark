# Cap each feature's voice when choosing nodes

Keep train_map as it is. In vote_links, wherever a row is compared with the prototypes (best node for train and test rows, and best and second-best node inside the links matrix), use d(x,w) = sum over j of min(|x_j - w_j|, 1.0) instead of the plain Manhattan distance. Everything else (2 sd clip, 20 maps, size 7, 200 passes, cut) is unchanged.

Why: After the clip one feature can still differ by up to 4 and dominate the match; with a cap a node wins because many features agree with it, not because one disagreement is huge or small.

## run_python runs, time, groups

```python
import time, numpy as np, movement_lab as ml
from m import cluster
def c(a,b,s):
    g,h=cluster(a,b,s); print(len(set(g.tolist())), end=';'); return g,h
t=time.time(); print(ml.score(c,sets=("rqa",),seeds=(1,)), time.time()-t)

```

```
script: scripts/step01.py
exit code: 0   time: 3.54 s
--- stdout ---
7;7;7;7;7;7;7;7;7;{'rqa': 0.8032407407407407, 'mean': 0.8032407407407407} 3.4511420726776123

```

## score feature differences capped at 1 when choosing nodes

```python
import numpy as np
from movement_lab import train_map, top_vectors, kmeans, unit_rows


def capped(A, W):
    return np.minimum(np.abs(A[:, None] - W[None]), 1.0).sum(2)


def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    n = len(Ztr)
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        two = np.argsort(capped(Ztr, W), axis=1)[:, :2]
        a, b = two[:, 0], capped(Zte, W).argmin(1)
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (two[:, 0], two[:, 1]), 1)
        C = C + C.T + np.diag(2.0 * np.bincount(a, minlength=len(W)))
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
mean 0.8764, best so far 0.8872 on the same seeds: -0.0107 (standard error 0.0036; children better / worse: 7 / 20)
  rqa       0.7992  (-0.0116)
  autocorr  0.9537  (-0.0098)
time 27.8 s. Score calls left: 2.
```

## Summary

```
Built: in vote_links each feature difference is capped at 1 when picking best and second-best nodes (training unchanged). Score: mean -0.0107 (se 0.0036), rqa -0.012, autocorr -0.010; clearly worse. Guess: large single-feature differences carry real task information, and after the 2 sd clip nothing wild is left to suppress.
```

