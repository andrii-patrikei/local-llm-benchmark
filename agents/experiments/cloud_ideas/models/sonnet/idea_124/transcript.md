# Half the votes from a second kind of map

In vote_links keep 20 maps of size 7 and 200 passes, but train the odd-numbered maps with train_map(..., robust=False), the classical map with Euclidean winner and full pull. For exactly these maps use Euclidean distance (manhattan=False) for train winners, test winners and links; the even maps stay as now.

Why: The two map types are about equally good since the child comparison removed the outliers, but they respond differently to large differences, so their errors should partly cancel in the vote matrix.

## run_python runs and time

```python
import time, movement_lab as ml
from m import cluster
t=time.time(); print(ml.score(cluster,sets=("rqa",),seeds=(1,)), time.time()-t)

```

```
script: scripts/step01.py
exit code: 0   time: 3.43 s
--- stdout ---
{'rqa': 0.7847222222222222, 'mean': 0.7847222222222222} 3.3478777408599854

```

## score odd maps are classical with Euclidean winners

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows


def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    n = len(Ztr)
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    for i in range(maps):
        robust = i % 2 == 0
        W = train_map(Ztr, 1000 * seed + i, size, robust=robust, passes=passes)
        a, b = dist(Ztr, W, robust).argmin(1), dist(Zte, W, robust).argmin(1)
        C = links(Ztr, W, robust) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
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
mean 0.8770, best so far 0.8872 on the same seeds: -0.0101 (standard error 0.0030; children better / worse: 6 / 22)
  rqa       0.7876  (-0.0231)
  autocorr  0.9664  (+0.0029)
time 27.2 s. Score calls left: 2.
```

## Summary

```
Built: in vote_links the odd-numbered of 20 maps are classical (robust=False) with Euclidean winners and links, even maps unchanged. Score: mean -0.0101 (se 0.0030), rqa -0.023, autocorr +0.003; worse, due to rqa. Guess: the classical maps are clearly weaker on rqa, so their votes add their own errors more than they cancel those of the robust maps.
```

