# Square the co-association matrix before the eigen step

In vote_links, after S is built (after the loop over maps and before top_vectors), replace S by S2 = S @ S / len(S). Then continue exactly as now: top_vectors(S2, GROUPS), kmeans, and the test placement with T unchanged. Keep the rest of the code as it is.

Why: S @ S counts the paths of length two in the vote graph, so segments that reach the same third segment gain similarity, which can join a crawling part that the direct votes keep apart while leaving the shuttle and bench boundary as it is.

## run_python rqa, seed 1: runs, time, accuracy

```python
import time
import movement_lab as ml
import square

t = time.time()
res = ml.score(square.cluster, sets=("rqa",), seeds=(1,))
print("result:", res)
print("seconds:", round(time.time() - t, 1))

```

```
script: scripts/step01.py
exit code: 0   time: 3.81 s
--- stdout ---
result: {'rqa': 0.8009259259259259, 'mean': 0.8009259259259259}
seconds: 3.7

```

## score square the co-association matrix S @ S / n before the eigen step

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    GROUPS = 7
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S = S @ S / len(S)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8863, best so far 0.8872 on the same seeds: -0.0009 (standard error 0.0008; children better / worse: 2 / 5)
  rqa       0.8084  (-0.0023)
  autocorr  0.9641  (+0.0006)
time 29.4 s. Score calls left: 2.
```

## Summary

```
Built square.py: vote_links unchanged except S = S @ S / len(S) before top_vectors (test placement unchanged). Runs in about 3.7 s per set and seed. Score: mean 0.8863 vs best 0.8872 (-0.0009, standard error 0.0008; rqa 0.8084 -0.0023; autocorr 0.9641 +0.0006; children better/worse 2/5). Not an improvement, and the difference is within noise. Most likely reason (guess): squaring the co-association spreads weak paths through shared neighbours, which blurs the cone shuffle / bench jumping separation as much as it helps the crawling split.
```

