# Maps learn only from the dense core

After the 2 sd clip, compute for every training row r = Manhattan distance to its 10th nearest other training row, and keep as core the rows with r <= the 80th percentile of r. In vote_links call train_map on Ztr[core] only (same seeds, size 7, passes 200) and compute links C and the winner counts for the diagonal also from the core rows only. All training rows and test rows still get their winners a and b from these maps, and S, T, the spectral cut and placing stay as they are.

Why: Rows in thinly filled space are the in-between segments that bridge tasks; without them the prototypes and links show the task cores and the real gaps.

## run_python rqa one seed, runtime

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, score

def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    D = dist(Ztr, Ztr)
    r = np.sort(D, axis=1)[:, 10]                 # column 0 is the row itself
    core = r <= np.quantile(r, 0.8)
    Zc = Ztr[core]
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Zc, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Zc, W) + np.diag(2.0 * np.bincount(a[core], minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

if __name__ == "__main__":
    import time
    t = time.time()
    print(score(cluster, sets=("rqa",), seeds=(1,)), time.time() - t)

```

```
script: scripts/step01.py
exit code: 0   time: 3.38 s
--- stdout ---
{'rqa': 0.7847222222222222, 'mean': 0.7847222222222222} 3.276312828063965

```

## score maps and links from the dense 80% core

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, score

def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    D = dist(Ztr, Ztr)
    r = np.sort(D, axis=1)[:, 10]                 # column 0 is the row itself
    core = r <= np.quantile(r, 0.8)
    Zc = Ztr[core]
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Zc, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Zc, W) + np.diag(2.0 * np.bincount(a[core], minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

if __name__ == "__main__":
    import time
    t = time.time()
    print(score(cluster, sets=("rqa",), seeds=(1,)), time.time() - t)

```

```
mean 0.8756, best so far 0.8872 on the same seeds: -0.0116 (standard error 0.0051; children better / worse: 9 / 24)
  rqa       0.7865  (-0.0243)
  autocorr  0.9647  (+0.0012)
time 26.2 s. Score calls left: 2.
```

## Summary

```
Built: maps trained and links counted on the 80% densest training rows (10th neighbour distance), all rows still get winners and votes. Score: mean -0.0116 (se 0.0051), rqa -0.024, autocorr +0.001; worse. Guess: in rqa the sparse rows are whole parts of some tasks, not bridges, so dropping them gives those tasks too few nodes.
```

