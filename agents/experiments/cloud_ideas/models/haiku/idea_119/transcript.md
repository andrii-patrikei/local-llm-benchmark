# Smooth the spectral rows over mutual neighbours first

In vote_links, after U is computed by top_vectors and before kmeans, take the unit rows Un = unit_rows(U). Build the mutual k-nearest-neighbour graph with k = 7 on Un using Euclidean distances: keep the pair (i, j) only if j is among the 7 nearest of i and i is among the 7 nearest of j, and include i itself. Replace each row by the mean of its own row and its kept neighbours' rows. Then call unit_rows on the result and run kmeans(…, GROUPS, seed) on it. Test placement stays as it is, using the centres from this step.

Why: A chain of a few points between cone shuffle run and bench jumping has few mutual neighbours on each side, so averaging over mutual neighbours pulls the chain toward the side it belongs to and leaves the dense cores of the tasks almost unchanged. Only the group cut changes, not the maps.

## run_python one feature set, one seed: runs, time, 7 groups

```python
import time
import sys
sys.path.insert(0, "/home/claude/desks/haiku/idea_119")
import numpy as np
from movement_lab import score
from cand import cluster

t = time.time()
r = score(cluster, sets=("rqa",), seeds=(1,))
print("rqa seed1:", r)
print("seconds:", round(time.time() - t, 1))

```

```
script: scripts/step01.py
exit code: 0   time: 3.71 s
--- stdout ---
rqa seed1: {'rqa': 0.8032407407407407, 'mean': 0.8032407407407407}
seconds: 3.6

```

## score mutual 7-NN smoothing of spectral rows before kmeans

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes, groups = 20, 7, 200, 7
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, groups)
    # mutual k-nearest-neighbour smoothing of the spectral rows
    Un = unit_rows(U)
    E = np.sqrt(((Un[:, None] - Un[None]) ** 2).sum(2))
    np.fill_diagonal(E, np.inf)
    k = 7
    nn = np.argsort(E, axis=1)[:, :k]
    knn = np.zeros((len(Un), len(Un)), dtype=bool)
    knn[np.arange(len(Un))[:, None], nn] = True
    mutual = knn & knn.T
    M = mutual.astype(float) + np.eye(len(Un))
    Us = unit_rows((M @ Un) / M.sum(1, keepdims=True))
    lab, centres = kmeans(Us, groups, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8883, best so far 0.8872 on the same seeds: +0.0012 (standard error 0.0007; children better / worse: 5 / 1)
  rqa       0.8131  (+0.0023)
  autocorr  0.9635  (+0.0000)
time 31.5 s. Score calls left: 2.
```

## Summary

```
Built vote_links with one extra step before kmeans: Un = unit rows of U; mutual 7-nearest-neighbour graph on Un (Euclidean); each row replaced by the mean of itself and its mutual neighbours; unit_rows; kmeans on that. Test placement unchanged (uses the centres from this step). Ran in about 4 s on rqa seed 1 with 7 groups. Score on search seeds: mean 0.8883 vs 0.8872 best (+0.0012, standard error 0.0007; children better/worse 5/1); rqa 0.8131 (+0.0023), autocorr 0.9635 (+0.0000). Below the 0.005 threshold, so no clear gain. Most likely reason (guess): few training rows are mutual neighbours of more than one task, so the smoothing barely moves the k-means cut.
```

