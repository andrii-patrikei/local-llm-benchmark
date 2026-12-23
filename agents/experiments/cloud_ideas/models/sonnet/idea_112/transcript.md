# Add a shared-neighbour witness to the vote matrix

On the clipped training rows find each row's 20 nearest training rows (Manhattan) and make the 0/1 matrix N (row i has ones at its neighbours); for test rows make Nt the same way against the training rows. Set P = N N^T / 20 for train and Pt = Nt N^T / 20 for test. Before the eigenvectors replace S by S/mean(S) + P/mean(P) and T by T/mean(S) + Pt/mean(P), using the same two means from the training matrices.

Why: The map votes only see which of 49 nodes a segment fell into; shared neighbours compare the company two segments keep, which is finer than a node and independent of the map's random start.

## run_python runs and timing

```python
import time, numpy as np, movement_lab as m
exec(open('/home/claude/desks/sonnet/idea_112/a.py').read())
t=time.time(); print(m.score(cluster, sets=("rqa",), seeds=(1,)), time.time()-t)

```

```
script: scripts/step01.py
exit code: 0   time: 3.85 s
--- stdout ---
{'rqa': 0.7986111111111112, 'mean': 0.7986111111111112} 3.756026268005371

```

## score shared-neighbour matrix added to vote matrix

```python
import numpy as np
from movement_lab import dist, train_map, links, top_vectors, unit_rows, kmeans


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    n, maps = len(Ztr), 20
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    D = dist(Ztr, Ztr)
    np.fill_diagonal(D, np.inf)

    def neighbours(D):
        N = np.zeros(D.shape)
        np.put_along_axis(N, np.argsort(D, axis=1, kind="stable")[:, :20], 1.0, axis=1)
        return N

    N, Nt = neighbours(D), neighbours(dist(Zte, Ztr))
    P, Pt = N @ N.T / 20, Nt @ N.T / 20
    ms, mp = S.mean(), P.mean()
    S, T = S / ms + P / mp, T / ms + Pt / mp
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    R = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((R[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8840, best so far 0.8872 on the same seeds: -0.0032 (standard error 0.0033; children better / worse: 6 / 16)
  rqa       0.8027  (-0.0081)
  autocorr  0.9653  (+0.0017)
time 29.8 s. Score calls left: 2.
```

## Summary

```
Added a shared-20-nearest-neighbour similarity (scaled by its mean) to the vote matrix. Score -0.0032 (se 0.0033): rqa -0.008, autocorr +0.002, no gain. Guess: in rqa the raw neighbourhoods mix tasks more than the map votes do, so the extra witness is not independent enough and adds noise.
```

