# Cut fourteen groups, then merge to seven

In vote_links take the 14 leading vectors of S instead of 7 and let kmeans cut 14 small groups on unit_rows(U); new rows go to the nearest of the 14 centres exactly as now. Then merge small groups until 7 are left, each time the pair (a, b) with the lowest cost n_a*n_b/(n_a+n_b) * (m_a-m_b)' inv(C_ab) (m_a-m_b), where m_a and m_b are the group means of the 27 clipped features of the training rows. C_ab is the scatter inside the pair itself, steadied by the scatter inside all groups: C_ab = (S_a + S_b + 50*P) / (n_a + n_b + 50), with S_a the sum of squares and products of group a around its mean and P the pooled covariance inside all current groups plus 10% of its mean diagonal on the diagonal. After every merge compute n, m, S and P again; training rows and new rows take the number of the merged group in which their small group ends up.

Why: The cut through crawling goes through one broad cloud, so its halves lie close together in units of their own scatter, while cone shuffle run and bench jumping can be told apart in 96% of the cases by a weighted sum of features, which is what this cost measures. So the halves of crawling should be joined before the two tasks are.

## read_file movement_lab.py

```
(14432 characters)
```

## run_python runtime, group sizes, rqa seed 1

```python
import sys, time
import numpy as np
sys.path.insert(0, "/home/claude/desks/sonnet_builds/idea_105")
import movement_lab as ml
from merge import cluster

X, y, child = ml.load("rqa")
te = ml.folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
A, B = ml.standardize(X[tr], X[te])
t = time.time()
g, h = cluster(A, B, 1)
print("one fold s", round(time.time() - t, 1), "groups", len(set(g)), np.bincount(g))
for k in range(7):
    print(k, np.bincount(y[tr][g == k], minlength=8)[1:])
t = time.time()
print(ml.score(cluster, sets=("rqa",), seeds=(1,)), "s", round(time.time() - t))

```

```
script: scripts/step01.py
exit code: 0   time: 4.29 s
--- stdout ---
one fold s 0.4 groups 7 [49 55 91 51 31 57 50]
0 [ 0  3  0  1  0 45  0]
1 [ 0  0  5 47  0  3  0]
2 [ 0 90  1  0  0  0  0]
3 [44  0  0  0  0  0  7]
4 [ 1  0  0  0  0  0 30]
5 [ 3  1 42  0  0  0 11]
6 [ 0  2  0  0 48  0  0]
{'rqa': 0.8379629629629629, 'mean': 0.8379629629629629} s 4

```

## score 14 spectral groups merged to 7 by steadied pairwise Mahalanobis Ward cost

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans

SMALL, FINAL, STEADY = 14, 7, 50.0


def merge_small(X, small, k):
    """Merge the small groups of the rows X until FINAL are left. Returns the final number
    of each of the k small groups (-1 for a small group without rows)."""
    group = small.copy()
    owner = np.arange(k)
    owner[np.bincount(small, minlength=k) == 0] = -1
    while len(np.unique(group)) > FINAL:
        ids = np.unique(group)
        n = {g: (group == g).sum() for g in ids}
        m = {g: X[group == g].mean(0) for g in ids}
        S = {g: (X[group == g] - m[g]).T @ (X[group == g] - m[g]) for g in ids}
        P = sum(S.values()) / (len(X) - len(ids))
        P = P + 0.1 * np.mean(np.diag(P)) * np.eye(X.shape[1])
        best = None
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                C = (S[a] + S[b] + STEADY * P) / (n[a] + n[b] + STEADY)
                d = m[a] - m[b]
                cost = n[a] * n[b] / (n[a] + n[b]) * (d @ np.linalg.solve(C, d))
                if best is None or cost < best[0]:
                    best = (cost, a, b)
        _, a, b = best
        group[group == b] = a
        owner[owner == b] = a
    ids = np.unique(group)
    return np.where(owner >= 0, np.searchsorted(ids, owner), -1)


def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, SMALL)
    lab, centres = kmeans(unit_rows(U), SMALL, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    final = merge_small(Ztr, lab, SMALL)
    empty = np.where(final < 0)[0]
    if len(empty):
        full = np.where(final >= 0)[0]
        final[empty] = final[full[dist(centres[empty], centres[full], False).argmin(1)]]
    return final[lab], final[((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)]

```

```
mean 0.8996, best so far 0.8872 on the same seeds: +0.0124 (standard error 0.0037; children better / worse: 34 / 9)
  rqa       0.8449  (+0.0341)
  autocorr  0.9543  (-0.0093)
time 30.9 s. Score calls left: 2.
```

## Summary

```
Built vote_links (20 maps, size 7, 200 passes, clip 2) with 14 spectral vectors and 14 k-means groups, merged to 7 by the steadied pairwise Mahalanobis Ward cost (50 pseudo-counts of pooled covariance); one score call, no tuning. Mean 0.8996 vs 0.8872 (+0.0124, SE 0.0037, children 34 better / 9 worse): rqa +0.034, autocorr -0.009. On one rqa fold crawling ended in a single group and cone shuffle run and bench jumping in separate ones, which fits the idea's reason (one fold only). Guess, untested: autocorr loses because its groups were already good and the finer cut plus merging moves some boundary rows.
```

