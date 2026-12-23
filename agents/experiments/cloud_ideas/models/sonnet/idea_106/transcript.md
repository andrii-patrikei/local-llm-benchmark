# Many small groups first, then join by co-activity

In vote_links, take the top 14 eigenvectors of S and run k-means with 14 clusters (same unit rows and test projection with these 14). Then join clusters until 7 remain: each time join the pair a,b with the largest mean(S[a,b]) / sqrt(mean(S[a,a]) * mean(S[b,b])), recomputed after every join. Test rows go to the nearest of the 14 centres and take the joined group of that centre.

Why: In rqa one task takes two of the seven groups while two different tasks share one; small pure pieces joined by how often the maps actually put them together can keep cone shuffle and bench jumping apart.

## run_python rqa one seed, timing and group sizes

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans

K = 14


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps = 20
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, K)
    lab, centres = kmeans(unit_rows(U), K, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    te = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    groups = [[j] for j in range(K) if (lab == j).any()]
    while len(groups) > 7:
        M = np.stack([np.isin(lab, g).astype(float) for g in groups])
        n = M.sum(1)
        A = M @ S @ M.T / np.outer(n, n)
        R = A / np.sqrt(np.outer(np.diag(A), np.diag(A)))
        np.fill_diagonal(R, -np.inf)
        i, j = sorted(divmod(int(R.argmax()), len(groups)))
        groups[i] += groups.pop(j)
    to = np.zeros(K, int)
    for g, members in enumerate(groups):
        to[members] = g
    return to[lab], to[te]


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
exit code: 0   time: 4.05 s
--- stdout ---
sizes [49 55 48 51 88 43 50]
sizes [124  31  70  55  13  50  41]
sizes [ 50  86 124  42  53  13  16]
sizes [54 69 40 70 50 22 79]
sizes [48 72 50 41 68 53 52]
sizes [81 50 57 64 40 50 42]
sizes [41 86 92 49 54 53  9]
sizes [ 49  40  54 101  49   7  84]
sizes [41 82 51 71 83  6 50]
{'rqa': 0.7939814814814815, 'mean': 0.7939814814814815} 3.9446492195129395

```

## score 14 small groups joined to 7 by co-activity

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans

K = 14


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps = 20
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, K)
    lab, centres = kmeans(unit_rows(U), K, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    te = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    groups = [[j] for j in range(K) if (lab == j).any()]
    while len(groups) > 7:
        M = np.stack([np.isin(lab, g).astype(float) for g in groups])
        n = M.sum(1)
        A = M @ S @ M.T / np.outer(n, n)
        R = A / np.sqrt(np.outer(np.diag(A), np.diag(A)))
        np.fill_diagonal(R, -np.inf)
        i, j = sorted(divmod(int(R.argmax()), len(groups)))
        groups[i] += groups.pop(j)
    to = np.zeros(K, int)
    for g, members in enumerate(groups):
        to[members] = g
    return to[lab], to[te]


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
mean 0.8724, best so far 0.8872 on the same seeds: -0.0148 (standard error 0.0040; children better / worse: 10 / 35)
  rqa       0.7934  (-0.0174)
  autocorr  0.9514  (-0.0122)
time 16.5 s. Score calls left: 2.
```

## Summary

```
Built: 14 spectral clusters of the vote matrix, joined to 7 by highest normalised mean co-activity. Score: clearly worse, mean -0.0148 (rqa -0.017, autocorr -0.012). Guess: greedy joining builds uneven groups (some very small, some large), so tasks still merge.
```

