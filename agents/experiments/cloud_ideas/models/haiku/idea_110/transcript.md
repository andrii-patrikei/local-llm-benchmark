# Smooth the link matrix over grid neighbours

In vote_links, after C = links(Z, W) + diag(...), build the grid adjacency N = (lattice(size) < 1.1) as a 0/1 float matrix (6 neighbours per node, no self). Replace C by C2 = C + 0.1 * (N @ C + C @ N). Use C2 everywhere C is used (the degree d and Q). Keep all other steps and parameters the same.

Why: Crawling and cone shuffle run are cut in different places by different maps, and the hexagonal neighbours of a node are often the other half of the same task. A light smoothing over the grid joins these halves more softly than a hard threshold, which should help the spectral step put the two tasks that are confused in rqa and autocorr into separate groups.

## run_python rqa seed 1 quick check (runs, 7 groups, time)

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, lattice, kmeans as _km

MAPS, SIZE, PASSES, GROUPS = 20, 7, 200, 7


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    N = (lattice(SIZE) < 1.1).astype(float)          # 6 hexagonal neighbours per node, no self
    for i in range(MAPS):
        W = train_map(Ztr, 1000 * seed + i, SIZE, passes=PASSES)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        C = C + 0.1 * (N @ C + C @ N)                # smooth the links over grid neighbours
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / MAPS
        T += Q[np.ix_(b, a)] / MAPS
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---

```

## run_python rqa seed 1: runs, time

```python
import sys, time
sys.path.insert(0, "/home/claude/desks/haiku/idea_110")
import numpy as np
import movement_lab as ml
from cand import cluster

X, y, child = ml.load("rqa")
t = time.time()
print(ml.score(cluster, sets=("rqa",), seeds=(1,)))
print("time", round(time.time() - t, 2))

```

```
script: scripts/step02.py
exit code: 0   time: 3.8 s
--- stdout ---
{'rqa': 0.8125, 'mean': 0.8125}
time 3.71

```

## score links smoothed over the 6 grid neighbours with weight 0.1

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, lattice, kmeans as _km

MAPS, SIZE, PASSES, GROUPS = 20, 7, 200, 7


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    N = (lattice(SIZE) < 1.1).astype(float)          # 6 hexagonal neighbours per node, no self
    for i in range(MAPS):
        W = train_map(Ztr, 1000 * seed + i, SIZE, passes=PASSES)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        C = C + 0.1 * (N @ C + C @ N)                # smooth the links over grid neighbours
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / MAPS
        T += Q[np.ix_(b, a)] / MAPS
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8880, best so far 0.8872 on the same seeds: +0.0009 (standard error 0.0029; children better / worse: 8 / 12)
  rqa       0.8177  (+0.0069)
  autocorr  0.9583  (-0.0052)
time 28.4 s. Score calls left: 2.
```

## Summary

```
Built cand.py: vote_links with the link matrix C smoothed over the 6 hexagonal neighbours, C = C + 0.1*(N@C + C@N), used for degrees and Q. Runs in about 3.8 s on rqa seed 1 (7 groups). Full score: mean 0.8880 vs best 0.8872 (+0.0009, SE 0.0029, 8 children better / 12 worse); rqa 0.8177 (+0.0069), autocorr 0.9583 (-0.0052). Mixed result, no clear gain, so I did not tune the weight or run further looks. Most likely reason (guess): the smoothing spreads the heavy diagonal self-counts onto neighbours, which helps rqa's crawling/cone split but blurs autocorr's shuttle/bench boundary.
```

