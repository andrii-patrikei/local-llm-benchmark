# Average-linkage merge instead of k-means on the embedding

In vote_links, replace the line lab, centres = kmeans(unit_rows(U), GROUPS, seed) with a bottom-up merge. Start with every training row as its own group, with its unit row from unit_rows(U) as its centre. Repeatedly merge the two groups whose mean pairwise distance between their rows is smallest (average linkage, computed from the distance matrix of the rows), until GROUPS groups remain. Use the final group means as centres and keep the test placement line unchanged, so it compares V with these centres.

Why: Average linkage builds the groups from the closest pairs and does not force equal-sized round clusters, so a small cluster such as cone shuffle run can stay apart from the large crawling group, which k-means tends to split badly.

## run_python rqa, seed 1: runs, time, accuracy

```python
import time
import movement_lab as ml
import avg_link

t = time.time()
res = ml.score(avg_link.cluster, sets=("rqa",), seeds=(1,))
print("result:", res)
print("seconds:", round(time.time() - t, 1))

```

```
script: scripts/step01.py
exit code: 0   time: 3.98 s
--- stdout ---
result: {'rqa': 0.7986111111111112, 'mean': 0.7986111111111112}
seconds: 3.9

```

## score average-linkage merge of the spectral rows into 7 groups

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows


def average_linkage(X, k):
    """Bottom-up average linkage: merge the two closest groups until k remain.
    Returns (label of each row, centres)."""
    n = len(X)
    D = np.sqrt(np.maximum(((X[:, None] - X[None]) ** 2).sum(2), 0))
    np.fill_diagonal(D, np.inf)
    size = np.ones(n)
    members = {i: [i] for i in range(n)}
    active = list(range(n))
    while len(active) > k:
        sub = D[np.ix_(active, active)]
        p = np.argmin(sub)
        a, b = active[p // len(active)], active[p % len(active)]
        if a > b:
            a, b = b, a
        # Lance-Williams update for average linkage: new cluster kept at index a
        new = (size[a] * D[a] + size[b] * D[b]) / (size[a] + size[b])
        D[a] = new
        D[:, a] = new
        D[a, a] = np.inf
        D[b] = np.inf
        D[:, b] = np.inf
        size[a] += size[b]
        members[a] += members.pop(b)
        active.remove(b)
    lab = np.zeros(n, dtype=int)
    centres = np.zeros((k, X.shape[1]))
    for g, key in enumerate(active):
        idx = members[key]
        lab[idx] = g
        centres[g] = X[idx].mean(0)
    return lab, centres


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
    w, U, d = top_vectors(S, GROUPS)
    X = unit_rows(U)
    lab, centres = average_linkage(X, GROUPS)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8834, best so far 0.8872 on the same seeds: -0.0038 (standard error 0.0023; children better / worse: 6 / 15)
  rqa       0.8032  (-0.0075)
  autocorr  0.9635  (+0.0000)
time 29.8 s. Score calls left: 2.
```

## Summary

```
Built avg_link.py: vote_links unchanged except the k-means line is replaced by bottom-up average linkage on the unit rows of U (merge the closest pair of groups until 7 remain), with the group means as centres; the test placement is unchanged. Runs in about 4 s per set and seed. Score: mean 0.8834 vs best 0.8872 (-0.0038, standard error 0.0023; rqa 0.8032 -0.0075; autocorr 0.9635 +0.0000; children better/worse 6/15). Clearly worse on rqa, so not rescued. Most likely reason (guess): average linkage on the spectral rows lets one large group absorb neighbours (chaining) and leaves small, tight tasks merged, which k-means avoids by balancing the groups.
```

