# Momentum in map training to pass small bumps

Copy train_map into train_map_mom and keep the same winner, schedule, neighbourhood and clipped pull. Keep a velocity matrix V (same shape as W), starting at zero. At each step compute the pull P = a * clip(e[near], -clip, clip) for the near nodes, as now. Then set V[near] = 0.5 * V[near] + P, and W[near] += V[near]. Nodes not near the winner keep their velocity but do not move, and all other settings stay. Use train_map_mom inside a copy of vote_links, with maps=20, size=7, passes=200 and the clip to plus or minus 2.

Why: Each map is trained on segments in a fixed random order, so a node can be pulled off its best place by a few atypical segments. With a little momentum the node keeps moving through such bumps and settles on the broad structure, which should keep the crawling segments and the cone shuffle run and bench jumping from being merged early.

## run_python smoke test: one rqa fold, seed 1, time, 7 groups, repeatability

```python
import sys, time
import numpy as np
sys.path.insert(0, "/home/claude/desks/haiku/idea_107")
import movement_lab as ml
from momentum import cluster
X, y, child = ml.load("rqa")
f = ml.folds(child, 1)[0]
test_idx = np.array(f)
train_idx = np.setdiff1d(np.arange(len(X)), test_idx)
Ztr, Zte = ml.standardize(X[train_idx], X[test_idx])
t = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
gtr2, gte2 = cluster(Ztr, Zte, 1)
print("time", round(time.time() - t, 1), "s for two runs")
print("groups train", sorted(set(gtr.tolist())), "test", sorted(set(gte.tolist())))
print("repeatable", np.array_equal(gtr, gtr2) and np.array_equal(gte, gte2))

```

```
script: scripts/step01.py
exit code: 0   time: 22.86 s
--- stdout ---
time 22.7 s for two runs
groups train [0, 1, 2, 3, 4, 5, 6] test [0, 1, 2, 3, 4, 5, 6]
repeatable True

```

## score momentum 0.5 in map training, nodes move with velocity

```python
import numpy as np
from movement_lab import dist, lattice, links, top_vectors, unit_rows, kmeans, RRandom


def train_map_mom(Z, seed, size=5, passes=200, alpha=(0.05, 0.01)):
    """Robust online SOM as train_map (Manhattan winner, pull clipped at one sd, same schedule),
    but each node keeps a velocity: V = 0.5 * V + pull, and W += V for the nodes near the winner."""
    G, r = lattice(size), RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    V = np.zeros_like(W)
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    r0, S = float(np.quantile(G, 2 / 3)), len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad, a, e = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f, Z[i] - W
        b = np.abs(e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        P = a * np.clip(e[near], -clip, clip)
        V[near] = 0.5 * V[near] + P
        W[near] += V[near]
    return W


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map_mom(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V2 = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V2[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8845, best so far 0.8872 on the same seeds: -0.0026 (standard error 0.0027; children better / worse: 9 / 12)
  rqa       0.8061  (-0.0046)
  autocorr  0.9630  (-0.0006)
time 827.1 s. Score calls left: 2.
```

## Summary

```
Built train_map_mom: the robust train_map schedule (Manhattan winner, pull clipped at one sd, same radius and step size) with a velocity per node, V = 0.5*V + pull for the nodes near the winner, then W += V. Used inside the vote_links scheme with maps=20, size=7, passes=200, clip to plus or minus 2. Smoke test on one rqa fold: 7 groups, repeatable, about 11 s per run. Score: mean 0.8845 vs best 0.8872 (-0.0026, SE 0.0027; children better/worse 9/12); rqa 0.8061 (-0.0046), autocorr 0.9630 (-0.0006). Within noise and below the 0.005 threshold, so no win and no further checks. Most likely reason (guess, not tested): the momentum carries the nodes past the sharp task structure as well as past the noise, and with only 200 passes the map has no time to settle, so the momentum mostly adds jitter.
```

