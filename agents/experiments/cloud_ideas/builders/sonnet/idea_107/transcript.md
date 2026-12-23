# Second round of maps in fluctuation units

Run the current method as it is, but stop merging at 12 groups. Compute P, the pooled covariance of the 27 clipped features inside these 12 groups (plus 1% of its mean diagonal on the diagonal), and T, the covariance of all training rows, and find the directions v_j and ratios r_j with T v = r P v, scaled so that v'Pv = 1. Every training row and every new row z gets the new coordinates y_j = sqrt(max(0, 1 - 1/r_j)) * v_j'z, so each direction is measured in units of its own fluctuation and directions that only fluctuate disappear. Then train the 20 maps a second time, on y instead of z, and do votes, cut and merge to 7 on y exactly as now; the groups of this second round are the result for training rows and new rows.

Why: In rqa the inner variance of a task is up to 6 in its longest direction and far below 1 in most others, and cone shuffle run and bench jumping differ by small steps across that direction, which a Manhattan distance in the raw features drowns. In units of the fluctuation the clouds become round, so the same maps can separate and place them; where the tasks are already far apart (the other sets) the votes stay as clear as they are.

## run_python runtime, group sizes, rqa seed 1, size of new axes

```python
import sys, time
import numpy as np
sys.path.insert(0, "/home/claude/desks/sonnet_builds/idea_107")
import movement_lab as ml
import second as r

X, y, child = ml.load("rqa")
te = ml.folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
A, B = ml.standardize(X[tr], X[te])
g, h = r.cluster(A, B, 1)
print("groups", len(set(g)), np.bincount(g))
for k in range(7):
    print(k, np.bincount(y[tr][g == k], minlength=8)[1:])
t = time.time()
print(ml.score(r.cluster, sets=("rqa",), seeds=(1,)), "s", round(time.time() - t))
a, _ = r.cut(*r.votes(np.clip(A,-2,2), np.clip(B,-2,2), 1), 1)
M = r.fluctuation_axes(np.clip(A,-2,2), r.merge(np.clip(A,-2,2), a, k=12)[a])
print("column norms kept (nonzero directions):", int((np.linalg.norm(M,axis=0)>0).sum()), "sd of y:", np.round(np.sort((np.clip(A,-2,2)@M).std(0))[::-1][:10],2))

```

```
script: scripts/step01.py
exit code: 0   time: 9.78 s
--- stdout ---
groups 7 [43 50 92 46 44 48 61]
0 [ 0  1 39  0  0  0  3]
1 [44  0  0  0  0  0  6]
2 [ 0 91  1  0  0  0  0]
3 [ 4  0  3  0  0  0 39]
4 [ 0  3  0  0  0 41  0]
5 [ 0  1  0  0 47  0  0]
6 [ 0  0  5 48  1  7  0]
{'rqa': 0.9004629629629629, 'mean': 0.9004629629629629} s 8
column norms kept (nonzero directions): 11 sd of y: [5.16 2.95 2.18 1.93 1.17 1.   0.69 0.51 0.45 0.27]

```

## score second round of maps, cut and merge on fluctuation-unit coordinates from 12 groups

```python
import numpy as np
from movement_lab import dist, kmeans, links, top_vectors, train_map, unit_rows

GROUPS, SMALL, VECTORS = 7, 28, 20


def votes(Ztr, Zte, seed, maps=20, size=7, passes=200):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T


def cut(S, T, seed, k=SMALL, vectors=VECTORS):
    w, U, d = top_vectors(S, vectors)
    lab, centres = kmeans(unit_rows(U), k, seed, starts=10)
    used = np.unique(lab)                                             # no empty groups
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return np.searchsorted(used, lab), ((V[:, None] - centres[used][None]) ** 2).sum(2).argmin(1)


def merge(Z, lab, k=GROUPS, ridge=0.1):
    G = lab.max() + 1
    member = [[g] for g in range(G)]
    n = np.bincount(lab).astype(float)
    m = np.stack([Z[lab == g].mean(0) for g in range(G)])
    inside = (Z - m[lab]).T @ (Z - m[lab])
    while len(n) > k:
        P = inside / (len(Z) - len(n))
        P = P + ridge * np.trace(P) / len(P) * np.eye(len(P))
        a, b = np.triu_indices(len(n), 1)
        e, h = m[a] - m[b], n[a] * n[b] / (n[a] + n[b])
        i = (h * (e @ np.linalg.inv(P) * e).sum(1)).argmin()
        a, b, e, h = a[i], b[i], e[i], h[i]
        inside = inside + h * np.outer(e, e)
        m[a], n[a] = (n[a] * m[a] + n[b] * m[b]) / (n[a] + n[b]), n[a] + n[b]
        m, n = np.delete(m, b, 0), np.delete(n, b)
        member[a] += member.pop(b)
    final = np.zeros(G, int)
    for g, small in enumerate(member):
        final[small] = g
    return final


def fluctuation_axes(X, lab, ridge=0.01):
    """Matrix A: X @ A are coordinates in units of the fluctuation inside the groups lab,
    each shrunk by the share of its variance that is only fluctuation."""
    G = lab.max() + 1
    m = np.stack([X[lab == g].mean(0) for g in range(G)])
    E = X - m[lab]
    P = E.T @ E / (len(X) - G)
    P = P + ridge * np.trace(P) / len(P) * np.eye(len(P))
    L = np.linalg.cholesky(P)
    R = np.linalg.solve(L, np.linalg.solve(L, np.cov(X.T)).T)
    r, Q = np.linalg.eigh((R + R.T) / 2)
    V = np.linalg.solve(L.T, Q)
    return V * np.sqrt(np.maximum(0, 1 - 1 / np.maximum(r, 1e-12)))


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    a, _ = cut(*votes(Ztr, Zte, seed), seed)
    A = fluctuation_axes(Ztr, merge(Ztr, a, k=12)[a])
    Ytr = np.ascontiguousarray(Ztr @ A)
    Yte = np.stack([z @ A for z in Zte])                              # one row at a time
    a, b = cut(*votes(Ytr, Yte, seed), seed)
    final = merge(Ytr, a)
    return final[a], final[b]

```

```
mean 0.9337, best so far 0.9280 on the same seeds: +0.0058 (standard error 0.0053; children better / worse: 20 / 16)
  rqa       0.8999  (+0.0052)
  autocorr  0.9676  (+0.0064)
time 66.6 s. Score calls left: 2.
```

## Summary

```
Built as described: first round stops at 12 groups, generalised eigenvectors of total vs pooled inside covariance (1% ridge), weights sqrt(max(0,1-1/r)), then maps, votes, cut and merge again on the new coordinates (11 of 27 directions stay nonzero on one rqa fold). Mean 0.9337 vs 0.9280 (+0.0058, SE 0.0053, children 20 better / 16 worse): rqa +0.005, autocorr +0.006. This is a small gain at about the noise level, not a clear win. Guess, untested: the second round helps little in rqa because its axes are set by first-round groups that already contain the mistakes.
```

