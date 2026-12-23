# Elastic map relaxing from stiff to soft

Replace train_map inside vote_links by an elastic map on the same 7x7 hexagonal grid: prototypes start as random training rows; repeat 60 times: give each training row its nearest node (Manhattan), then solve (diag(n) + lam*L) W = s, where n is the number of rows per node, s the sum of the rows per node, L the graph Laplacian of grid neighbours (nodes at grid distance below 1.1). lam falls geometrically from 10 to 0.3 over the 60 rounds. Keep 20 maps with different seeds and the rest of vote_links unchanged.

Why: An elastic sheet uses all rows at every step and its stiffness holds neighbouring nodes together, so the node links reflect the large task regions rather than the order in which rows were drawn.

## run_python rqa one seed, timing and group sizes

```python
import numpy as np
from movement_lab import lattice, dist, links, top_vectors, unit_rows, kmeans


def elastic(Z, seed, size=7, rounds=60):
    G = lattice(size)
    E = ((G > 0) & (G < 1.1)).astype(float)
    L = np.diag(E.sum(1)) - E
    rng = np.random.default_rng(seed)
    W = Z[rng.choice(len(Z), len(G), replace=False)].copy()
    for lam in np.geomspace(10, 0.3, rounds):
        a = dist(Z, W).argmin(1)
        n = np.bincount(a, minlength=len(G))
        s = np.zeros_like(W)
        np.add.at(s, a, Z)
        W = np.linalg.solve(np.diag(n.astype(float)) + lam * L, s)
    return W


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps = 20
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = elastic(Ztr, 1000 * seed + i)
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
    from movement_lab import score
    import time
    t = time.time()
    def f(A, B, s):
        a, b = cluster(A, B, s)
        print("sizes", np.bincount(a))
        return a, b
    print(score(f, sets=("rqa",), seeds=(1,)), time.time() - t)

```

```
script: scripts/step01.py
exit code: 0   time: 18.12 s
--- stdout ---
sizes [ 48  50  46  47  24 121  48]
sizes [ 50  49  48  21 124  76  16]
sizes [ 51 120  50  54  23  36  50]
sizes [125  51  50  50  75  13  20]
sizes [124  51  16  54  82  35  22]
sizes [ 51  52 120  34  24  17  86]
sizes [ 25  25 122  50  21  89  52]
sizes [119  38  54  49  49  24  51]
sizes [ 25  25  26  52 120  86  50]
{'rqa': 0.7152777777777778, 'mean': 0.7152777777777778} 18.017699241638184

```

## score elastic map lam 10 to 0.3 instead of online map

```python
import numpy as np
from movement_lab import lattice, dist, links, top_vectors, unit_rows, kmeans


def elastic(Z, seed, size=7, rounds=60):
    G = lattice(size)
    E = ((G > 0) & (G < 1.1)).astype(float)
    L = np.diag(E.sum(1)) - E
    rng = np.random.default_rng(seed)
    W = Z[rng.choice(len(Z), len(G), replace=False)].copy()
    for lam in np.geomspace(10, 0.3, rounds):
        a = dist(Z, W).argmin(1)
        n = np.bincount(a, minlength=len(G))
        s = np.zeros_like(W)
        np.add.at(s, a, Z)
        W = np.linalg.solve(np.diag(n.astype(float)) + lam * L, s)
    return W


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps = 20
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = elastic(Ztr, 1000 * seed + i)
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
    from movement_lab import score
    import time
    t = time.time()
    def f(A, B, s):
        a, b = cluster(A, B, s)
        print("sizes", np.bincount(a))
        return a, b
    print(score(f, sets=("rqa",), seeds=(1,)), time.time() - t)

```

```
mean 0.7775, best so far 0.8872 on the same seeds: -0.1097 (standard error 0.0059; children better / worse: 0 / 53)
  rqa       0.7182  (-0.0926)
  autocorr  0.8368  (-0.1267)
time 124.7 s. Score calls left: 2.
```

## Summary

```
Built: elastic map (60 batch rounds, lam 10 to 0.3) in place of the online map inside vote_links. Score: much worse, mean -0.110 (rqa -0.093, autocorr -0.127). Guess: stiffness stays too high, nodes bunch in the middle and one huge group forms with a few tiny ones.
```

