# Blend the map co-association with raw feature closeness

In vote_links, after S is built and before top_vectors, compute D = dist(Ztr, Ztr) with Manhattan distance and set h to the median of the off-diagonal values of D. Build K = exp(-D / h). Replace S by (1 - 0.2) * S + 0.2 * K, and continue exactly as now with top_vectors(S, GROUPS), kmeans and the test placement. Keep the weight 0.2 as the only new setting and do not change anything else.

Why: The maps see only the nodes, so two segments that are close in the raw feature space but fall on distant nodes get no link. A small share of raw closeness fills those gaps, and the weight 0.2 is the product that has to be right: too large and it swamps the map structure, too small and it changes nothing.

## run_python one feature set, one seed: runs, time, 7 groups

```python
import time
import sys
sys.path.insert(0, "/home/claude/desks/haiku/idea_118")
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
exit code: 0   time: 3.89 s
--- stdout ---
rqa seed1: {'rqa': 0.7870370370370371, 'mean': 0.7870370370370371}
seconds: 3.8

```

## score blend 0.2 of raw Manhattan closeness into the co-association

```python
import numpy as np
from movement_lab import vote_links, train_map, lattice, dist, links, top_vectors, kmeans, unit_rows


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
    # raw feature closeness, Manhattan, scaled by the median off-diagonal distance
    D = dist(Ztr, Ztr)
    off = D[~np.eye(len(D), dtype=bool)]
    h = float(np.median(off))
    K = np.exp(-D / h)
    S = (1 - 0.2) * S + 0.2 * K
    w, U, d = top_vectors(S, groups)
    lab, centres = kmeans(unit_rows(U), groups, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8524, best so far 0.8872 on the same seeds: -0.0347 (standard error 0.0079; children better / worse: 10 / 33)
  rqa       0.7882  (-0.0226)
  autocorr  0.9167  (-0.0469)
time 30.7 s. Score calls left: 2.
```

## Summary

```
Built vote_links with S replaced by 0.8*S + 0.2*K, where K = exp(-D/h), D = Manhattan distances between training rows, h = median off-diagonal distance. Everything else unchanged (20 maps, size 7, 200 passes, 7 groups). Ran in about 4 s on rqa, seed 1, with 7 groups. Score on search seeds: mean 0.8524 vs 0.8872 best (-0.0347, standard error 0.0079; children better/worse 10/33); rqa 0.7882 (-0.0226), autocorr 0.9167 (-0.0469). Clearly worse, so not pursued. Most likely reason (guess): the raw distance in the 27 standardized features is dominated by the same-child structure and by between-task noise, so the kernel pulls together segments that the map had correctly separated (cone shuffle run vs bench jumping), and it swamps the map links even at 0.2.
```

