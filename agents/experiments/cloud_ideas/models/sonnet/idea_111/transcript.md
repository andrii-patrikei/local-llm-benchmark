# Half the maps read softly whitened features

After clipping to 2 sd, make a second version of the data: take the eigendecomposition V, e of the training covariance, project train and test (minus the training mean) with V, multiply component k by (e_k + 0.05*mean(e))^(-0.25), rotate back with V transposed, and rescale by one scalar so that the training total variance equals that of the original. In vote_links use the original data for 10 of the 20 maps and this version for the other 10 (same seeds, size 7, 200 passes), adding all of them into the same S and T, then continue unchanged.

Why: Correlated rqa features are counted several times in the Manhattan distance; the softened view lets a rare distinct direction, possibly the one between cone shuffle and bench jumping, be heard, while the original view keeps what already works.

## run_python runs and timing

```python
import time, numpy as np, movement_lab as m
exec(open('/home/claude/desks/sonnet/idea_111/a.py').read())
t=time.time(); print(m.score(cluster, sets=("rqa",), seeds=(1,)), time.time()-t)

```

```
script: scripts/step01.py
exit code: 0   time: 3.58 s
--- stdout ---
{'rqa': 0.7986111111111112, 'mean': 0.7986111111111112} 3.4933054447174072

```

## score 10 maps original, 10 maps soft-whitened

```python
import numpy as np
from movement_lab import dist, train_map, links, top_vectors, unit_rows, kmeans


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    m = Ztr.mean(0)
    e, V = np.linalg.eigh(np.cov(Ztr.T))
    M = (V * (np.maximum(e, 0) + 0.05 * e.mean()) ** -0.25) @ V.T
    A, B = (Ztr - m) @ M, (Zte - m) @ M
    c = np.sqrt(Ztr.var(0).sum() / A.var(0).sum())
    A, B = A * c, B * c
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    maps = 20
    for i in range(maps):
        X, Y = (Ztr, Zte) if i < 10 else (A, B)
        W = train_map(X, 1000 * seed + i, 7, passes=200)
        a, b = dist(X, W).argmin(1), dist(Y, W).argmin(1)
        C = links(X, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    R = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((R[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8932, best so far 0.8872 on the same seeds: +0.0061 (standard error 0.0037; children better / worse: 21 / 12)
  rqa       0.8113  (+0.0006)
  autocorr  0.9751  (+0.0116)
time 28.2 s. Score calls left: 2.
```

## Summary

```
Ten of the 20 maps read a softly whitened copy (eigenvalue+0.05 mean)^-0.25 of the clipped features, all vote into one S/T. Score +0.0061 (se 0.0037): rqa +0.001, autocorr +0.012, children 21 better, 12 worse. Guess: correlated features were counted repeatedly; the second view lowers their weight and helps separate shuttle run from bench jumping in autocorr, while rqa is unchanged.
```

