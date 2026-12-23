# Shrink the noise directions seen between near neighbours

After clipping to 2 sd, find for each training row its 5 nearest other training rows (Manhattan) and collect the differences row minus neighbour. Let C be the mean outer product of these differences, divided by trace(C)/27, and M = (0.5*C + 0.5*I)^(-1/2) by eigendecomposition. Multiply training and test rows by M (M is symmetric) and run vote_links(maps=20, size=7, passes=200) on the result.

Why: Directions in which near-identical segments still differ are mostly nuisance; damping them should let the weak rqa features that separate cone shuffle run from bench jumping count more.

## run_python does it run

```python
import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    D = dist(Ztr, Ztr)
    np.fill_diagonal(D, np.inf)
    near = np.argsort(D, axis=1, kind="stable")[:, :5]
    diff = (Ztr[:, None] - Ztr[near]).reshape(-1, Ztr.shape[1])
    C = diff.T @ diff / len(diff)
    C /= np.trace(C) / len(C)
    w, V = np.linalg.eigh(0.5 * C + 0.5 * np.eye(len(C)))
    M = (V / np.sqrt(w)) @ V.T
    return vote_links(Ztr @ M, Zte @ M, seed, maps=20, size=7, passes=200)


if __name__ == "__main__":
    import time, movement_lab as ml
    t = time.time()
    print(ml.score(cluster, sets=("rqa",), seeds=(1,)), time.time() - t)

```

```
script: scripts/step01.py
exit code: 0   time: 3.73 s
--- stdout ---
{'rqa': 0.8263888888888888, 'mean': 0.8263888888888888} 3.640594244003296

```

## score within-neighbour whitening, shrink 0.5

```python
import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    D = dist(Ztr, Ztr)
    np.fill_diagonal(D, np.inf)
    near = np.argsort(D, axis=1, kind="stable")[:, :5]
    diff = (Ztr[:, None] - Ztr[near]).reshape(-1, Ztr.shape[1])
    C = diff.T @ diff / len(diff)
    C /= np.trace(C) / len(C)
    w, V = np.linalg.eigh(0.5 * C + 0.5 * np.eye(len(C)))
    M = (V / np.sqrt(w)) @ V.T
    return vote_links(Ztr @ M, Zte @ M, seed, maps=20, size=7, passes=200)


if __name__ == "__main__":
    import time, movement_lab as ml
    t = time.time()
    print(ml.score(cluster, sets=("rqa",), seeds=(1,)), time.time() - t)

```

```
mean 0.8941, best so far 0.8872 on the same seeds: +0.0069 (standard error 0.0029; children better / worse: 16 / 6)
  rqa       0.8148  (+0.0041)
  autocorr  0.9734  (+0.0098)
time 29.3 s. Score calls left: 2.
```

## Summary

```
Built: covariance of differences to 5 nearest training rows, scaled to mean diagonal 1, shrunk 0.5 to identity, inverse square root applied to train and test before vote_links. Score +0.0069 (se 0.0029): rqa +0.004, autocorr +0.010; 16 children better, 6 worse. Guess: directions where near-identical segments still differ are correlated nuisance features; damping them mostly helps separate tasks in autocorr.
```

