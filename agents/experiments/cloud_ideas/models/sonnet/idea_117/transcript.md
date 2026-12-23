# Let every map come to rest at its mean

Inside vote_links (maps=20, size=7, passes=200, 2 sd clip), right after train_map and before winners and links, settle W on Ztr without chance: repeat 20 times: a = dist(Ztr, W).argmin(1); G = lattice(7); for every node j take all training rows whose winner a has G[a, j] <= 0.5 (its own rows) and, if there are any, set W[j] += 0.5 * mean(clip(Ztr[rows] - W[j], -c, c)), where c = sqrt(mean(Ztr.var(0, ddof=1))). Nodes without rows stay where they are.

Why: The online map stops while still jittering; its noise-free resting point gives more reliable best and second-best nodes, which matters most for the noisy rqa set.

## run_python rqa one seed, runtime

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, lattice, score

def settle(Z, W):
    G, c = lattice(7), float(np.sqrt(Z.var(0, ddof=1).mean()))
    for _ in range(20):
        a = dist(Z, W).argmin(1)
        M = (G[a] <= 0.5).T                       # node x row
        new = W.copy()
        for j in range(len(W)):
            if M[j].any():
                new[j] = W[j] + 0.5 * np.clip(Z[M[j]] - W[j], -c, c).mean(0)
        W = new
    return W

def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = settle(Ztr, train_map(Ztr, 1000 * seed + i, size, passes=passes))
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

if __name__ == "__main__":
    import time
    t = time.time()
    print(score(cluster, sets=("rqa",), seeds=(1,)), time.time() - t)

```

```
script: scripts/step01.py
exit code: 0   time: 8.41 s
--- stdout ---
{'rqa': 0.8078703703703703, 'mean': 0.8078703703703703} 8.326848030090332

```

## score 20 noise-free settling steps after each map

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, lattice, score

def settle(Z, W):
    G, c = lattice(7), float(np.sqrt(Z.var(0, ddof=1).mean()))
    for _ in range(20):
        a = dist(Z, W).argmin(1)
        M = (G[a] <= 0.5).T                       # node x row
        new = W.copy()
        for j in range(len(W)):
            if M[j].any():
                new[j] = W[j] + 0.5 * np.clip(Z[M[j]] - W[j], -c, c).mean(0)
        W = new
    return W

def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = settle(Ztr, train_map(Ztr, 1000 * seed + i, size, passes=passes))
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

if __name__ == "__main__":
    import time
    t = time.time()
    print(score(cluster, sets=("rqa",), seeds=(1,)), time.time() - t)

```

```
mean 0.8857, best so far 0.8872 on the same seeds: -0.0014 (standard error 0.0013; children better / worse: 6 / 9)
  rqa       0.8096  (-0.0012)
  autocorr  0.9618  (-0.0017)
time 66.3 s. Score calls left: 2.
```

## Summary

```
Built the idea as written: after each of the 20 maps, 20 noise-free settling steps (node's own rows, half step, clipped pull) before winners and links. Score: mean -0.0014 (se 0.0013), rqa -0.001, autocorr -0.002; no gain. Guess: the last-step jitter is small compared with the differences between maps, and the 20-map vote already averages it out.
```

