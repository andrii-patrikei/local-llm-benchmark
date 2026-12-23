# Fatigue on frequent winners during map training

Copy train_map into a new function train_map_fatigue with the same schedule, Manhattan winner and clipped pull. Keep a count c_j of how often node j has won in the current pass over the data, starting at zero for every pass. For each segment, the winner is the node b that minimises d_j + 0.5 * s * (c_j / (mean of c + 1) - 1), where d_j is the Manhattan distance to node j and s is the mean distance from the segment to all nodes. Then add 1 to c_b. Everything else (the pull, the neighbourhood radius and the step size alpha) stays as in train_map. Use it inside vote_links in place of train_map, with maps=20, size=7, passes=200, and the clip to plus or minus 2 as now.

Why: The map currently lets a few nodes win most segments, so the other nodes learn little, and two tasks get pushed into one group. A fatigue bias spreads the winners over the grid, which should give each task its own region of the map, especially cone shuffle run and bench jumping.

## run_python smoke test: run on rqa with seed 1, check groups and time

```python
import numpy as np
from movement_lab import vote_links, lattice, dist, RRandom, links, top_vectors, unit_rows, kmeans, GROUPS
import movement_lab as ml


def train_map_fatigue(Z, seed, size=5, passes=1000, alpha=(0.05, 0.01)):
    """Robust online SOM as train_map, but a node that has won too often in the current pass
    is held back: the winner minimises d_j + 0.5 * s * (c_j / (mean(c) + 1) - 1)."""
    G, r = lattice(size), RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    r0 = float(np.quantile(G, 2 / 3))
    S, n = len(pick), len(Z)
    c = np.zeros(len(W))
    for s_idx, i in enumerate(pick):
        if s_idx % n == 0:
            c = np.zeros(len(W))
        f = s_idx / S
        rad, a = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f
        e = Z[i] - W
        d = np.abs(e).sum(1)
        mean_d = d.mean()
        penalty = 0.5 * mean_d * (c / (c.mean() + 1) - 1)
        b = (d + penalty).argmin()
        c[b] += 1
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(e[near], -clip, clip)
    return W


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map_fatigue(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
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
script: scripts/step01.py
exit code: 0   time: 0.1 s
--- stdout ---

```

## run_python smoke test: one fold of rqa, seed 1, time and group count

```python
import sys, time
import numpy as np
sys.path.insert(0, "/home/claude/desks/haiku/idea_105")
import movement_lab as ml
from fatigue import cluster
X, y, child = ml.load("rqa")
folds_list = ml.folds(child, 1)
f = folds_list[0]
test_idx = np.array(f)
train_idx = np.setdiff1d(np.arange(len(X)), test_idx)
Ztr, Zte = ml.standardize(X[train_idx], X[test_idx])
t = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time() - t, 1), "s")
print("groups train", sorted(set(gtr.tolist())), "test", sorted(set(gte.tolist())))

```

```
script: scripts/step02.py
exit code: 0   time: 16.06 s
--- stdout ---
time 15.9 s
groups train [0, 1, 2, 3, 4, 5, 6] test [0, 1, 2, 3, 4, 5, 6]

```

## score fatigue bias on frequent winners in train_map, inside vote_links

```python
import numpy as np
from movement_lab import vote_links, lattice, dist, RRandom, links, top_vectors, unit_rows, kmeans, GROUPS
import movement_lab as ml


def train_map_fatigue(Z, seed, size=5, passes=1000, alpha=(0.05, 0.01)):
    """Robust online SOM as train_map, but a node that has won too often in the current pass
    is held back: the winner minimises d_j + 0.5 * s * (c_j / (mean(c) + 1) - 1)."""
    G, r = lattice(size), RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    r0 = float(np.quantile(G, 2 / 3))
    S, n = len(pick), len(Z)
    c = np.zeros(len(W))
    for s_idx, i in enumerate(pick):
        if s_idx % n == 0:
            c = np.zeros(len(W))
        f = s_idx / S
        rad, a = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f
        e = Z[i] - W
        d = np.abs(e).sum(1)
        mean_d = d.mean()
        penalty = 0.5 * mean_d * (c / (c.mean() + 1) - 1)
        b = (d + penalty).argmin()
        c[b] += 1
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(e[near], -clip, clip)
    return W


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map_fatigue(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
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
mean 0.8822, best so far 0.8872 on the same seeds: -0.0049 (standard error 0.0031; children better / worse: 11 / 16)
  rqa       0.8032  (-0.0075)
  autocorr  0.9612  (-0.0023)
time 626.2 s. Score calls left: 2.
```

## Summary

```
Built train_map_fatigue (copy of the robust train_map; each node's win count resets every pass, and the winner minimises Manhattan distance plus a penalty 0.5*s*(c_j/(mean c+1)-1)) inside the vote_links scheme with maps=20, size=7, passes=200 and clip to plus or minus 2. Smoke test ran in 16 s per fold with 7 groups. Score: mean 0.8822 vs best 0.8872 (-0.0049, SE 0.0031; children better/worse 11/16); rqa 0.8032 (-0.0075), autocorr 0.9612 (-0.0023). Clearly worse, so not rescued. Most likely reason (not tested): forcing winners to spread over the grid pulls segments of similar tasks away from their best node and weakens the links that the spectral step relies on. Guess.
```

