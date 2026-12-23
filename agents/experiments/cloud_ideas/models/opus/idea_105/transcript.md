# Cut fourteen groups, then merge to seven

In vote_links take the 14 leading vectors of S instead of 7 and let kmeans cut 14 small groups on unit_rows(U); new rows go to the nearest of the 14 centres exactly as now. Then merge small groups until 7 are left, each time the pair (a, b) with the lowest cost n_a*n_b/(n_a+n_b) * (m_a-m_b)' inv(C_ab) (m_a-m_b), where m_a and m_b are the group means of the 27 clipped features of the training rows. C_ab is the scatter inside the pair itself, steadied by the scatter inside all groups: C_ab = (S_a + S_b + 50*P) / (n_a + n_b + 50), with S_a the sum of squares and products of group a around its mean and P the pooled covariance inside all current groups plus 10% of its mean diagonal on the diagonal. After every merge compute n, m, S and P again; training rows and new rows take the number of the merged group in which their small group ends up.

Why: The cut through crawling goes through one broad cloud, so its halves lie close together in units of their own scatter, while cone shuffle run and bench jumping can be told apart in 96% of the cases by a weighted sum of features, which is what this cost measures. So the halves of crawling should be joined before the two tasks are.

## read_file movement_lab.py

```
(14432 characters)
```

## run_python does it run, how long, which pairs are merged last, how many small groups

```python
"""Does it run, how long does it take, which pairs are merged last? Votes are kept in a file."""
import multiprocessing
import os
import time

import numpy as np
from movement_lab import folds, hits, load, name_groups, standardize
import idea

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 1


def one(part):
    s, i = part
    X, y, child = load(s)
    te = folds(child, SEED)[i]
    tr = np.setdiff1d(np.arange(len(y)), te)
    A, B = standardize(X[tr], X[te])
    A, B = np.clip(A, -2, 2), np.clip(B, -2, 2)
    t = time.time()
    S, T = idea.votes(A, B, SEED)
    t = time.time() - t
    out = {"time": t}
    a, b = idea.cut(S, T, SEED, 7)
    out["now 7"] = hits(a, b, y[tr], y[te]).mean()
    text = []
    for k in (8, 10, 12, 14, 18, 24):
        a, b = idea.cut(S, T, SEED, k)
        name = name_groups(a, y[tr])
        out[f"pure {k}"] = (name[b] == y[te]).mean()
        trace = []
        f = idea.prune(A, a, trace=trace)
        out[f"merge {k}"] = hits(f[a], f[b], y[tr], y[te]).mean()
        out[f"tasks {k}"] = len(set(name_groups(f[a], y[tr])))
        if k == 14 and i < 3:
            for cost, p, q in trace:
                text.append(f"   {cost:7.0f}  {np.bincount(y[tr][np.isin(a, p)], minlength=8)[1:]}  {np.bincount(y[tr][np.isin(a, q)], minlength=8)[1:]}")
            text.append("   final " + " ".join(str(np.bincount(y[tr][f[a] == g], minlength=8)[1:]) for g in range(7)))
    try:
        np.savez_compressed(os.path.join(HERE, f"votes_{s}_{SEED}_{i}.npz"), S=S.astype(np.float32), T=T.astype(np.float32))
    except OSError as e:
        out["save"] = str(e)
    return s, i, out, text


if __name__ == "__main__":
    t0 = time.time()
    print("cpus", os.cpu_count(), "SOM_THREADS", os.environ.get("SOM_THREADS"))
    parts = [(s, i) for s in ("rqa", "autocorr") for i in range(9)]
    with multiprocessing.get_context("fork").Pool(int(os.environ.get("SOM_THREADS", 2))) as p:
        R = p.map(one, parts, chunksize=1)
    for s in ("rqa", "autocorr"):
        rows = [o for q, i, o, _ in R if q == s]
        print(s, {k: round(float(np.mean([o[k] for o in rows])), 3) for k in rows[0] if k != "save"})
        print("  save problems:", [o["save"] for o in rows if "save" in o][:1])
        for q, i, o, text in R:
            if q == s and text:
                print(" fold", i)
                print("\n".join(text))
    print("seconds", round(time.time() - t0, 1))

```

```
script: scripts/step01.py
exit code: 0   time: 16.29 s
--- stdout ---
cpus 2 SOM_THREADS 1
rqa {'time': 0.388, 'now 7': 0.806, 'pure 8': 0.792, 'merge 8': 0.792, 'tasks 8': 6.0, 'pure 10': 0.856, 'merge 10': 0.85, 'tasks 10': 6.889, 'pure 12': 0.875, 'merge 12': 0.824, 'tasks 12': 6.444, 'pure 14': 0.889, 'merge 14': 0.838, 'tasks 14': 6.444, 'pure 18': 0.9, 'merge 18': 0.87, 'tasks 18': 6.667, 'pure 24': 0.898, 'merge 24': 0.859, 'tasks 24': 6.667}
  save problems: []
 fold 0
        84  [ 0 11  0  0  0  0  0]  [ 0 32  0  0  0  0  0]
        86  [ 0 26  0  0  0  0  0]  [ 0 21  1  0  0  0  0]
       124  [ 0  0  4 29  0  0  0]  [ 0  0  1 18  0  3  0]
       147  [ 0  2  0  0  0 39  0]  [0 1 0 1 0 6 0]
       156  [ 2  1 28  0  0  0  5]  [ 1  0 14  0  0  0  6]
       196  [ 0  1  0  0 25  0  0]  [ 0  1  0  0 23  0  0]
       195  [ 0 47  1  0  0  0  0]  [ 0 43  0  0  0  0  0]
   final [ 0  3  0  1  0 45  0] [ 0  0  5 47  0  3  0] [ 0 90  1  0  0  0  0] [44  0  0  0  0  0  7] [ 1  0  0  0  0  0 30] [ 3  1 42  0  0  0 11] [ 0  2  0  0 48  0  0]
 fold 1
       136  [ 0  0  4 26  0  0  0]  [1 0 7 2 0 0 6]
       136  [ 0 31  1  0  0  0  0]  [ 0 23  0  0  0  0  0]
       144  [18  0  2  0  0  0  4]  [29  0  1  0  0  0  3]
       196  [ 0  1  1 20  0  2  0]  [ 1  0 11 28  0  0  6]
       190  [ 0  1  0  0 25  0  0]  [ 0  1  0  0 23  0  0]
       185  [ 0 30  1  0  0  0  0]  [0 6 0 0 0 7 0]
       341  [ 0  0  0  0  0  0 29]  [ 0  1 31  0  0  0  6]
   final [47  0  3  0  0  0  7] [ 0  1 31  0  0  0 35] [ 0 36  1  0  0  7  0] [ 1  1 12 48  0  2  6] [ 0 54  1  0  0  0  0] [ 0  2  0  
... [100 characters cut] ...
 0 0 8 0]
       281  [ 4  1 41  1  0  0 16]  [ 0  0  0  0  0  0 26]
   final [ 0  2  0  0 48  0  0] [ 0 46  0  0  0  0  0] [44  0  1  0  0  0  6] [ 4  1 41  1  0  0 42] [ 0  7  0  0  0 48  0] [ 0  1  5 47  0  0  0] [ 0 39  1  0  0  0  0]
autocorr {'time': 0.395, 'now 7': 0.965, 'pure 8': 0.965, 'merge 8': 0.965, 'tasks 8': 7.0, 'pure 10': 0.961, 'merge 10': 0.961, 'tasks 10': 7.0, 'pure 12': 0.947, 'merge 12': 0.949, 'tasks 12': 7.0, 'pure 14': 0.956, 'merge 14': 0.956, 'tasks 14': 7.0, 'pure 18': 0.951, 'merge 18': 0.956, 'tasks 18': 7.0, 'pure 24': 0.963, 'merge 24': 0.963, 'tasks 24': 7.0}
  save problems: []
 fold 0
        96  [27  0  0  0  0  0  5]  [17  0  0  0  0  0  0]
       113  [ 0  0  0 20  0  0  0]  [ 0  0  2 28  0  1  0]
       119  [ 0  1 24  0  0  0  0]  [ 0  1 22  0  0  0  0]
       126  [ 0  0  0  0  0 34  0]  [ 0  0  0  0  0 13  0]
       142  [ 0 45  0  0  0  0  0]  [ 0 22  0  0  0  0  0]
       150  [ 0  1  0  0 27  0  0]  [ 0  0  0  0 21  0  0]
       283  [ 0 67  0  0  0  0  0]  [ 0 26  0  0  0  0  0]
   final [ 0  0  0  0  0 47  0] [44  0  0  0  0  0  5] [ 0 93  0  0  0  0  0] [ 0  2 46  0  0  0  0] [ 4  0  0  0  0  0 43] [ 0  1  0  0 48  0  0] [ 0  0  2 48  0  1  0]
 fold 1
        87  [ 0  0  2 29  0  0  0]  [ 0  0  0 19  0  0  0]
        89  [ 0  0 15  0  0  0  0]  [ 0  1 23  0  0  0  0]
       126  [ 0 17  0  0  0  0  0]  [ 0 48  0  0  0  0  0]
       125  [ 0  0  0  0 18  0  0]  [ 0  1  0  0 30  0  0]
       177  [8 1 8 0 0 0 0]  [38  0  0  0  0  0  4]
       173  [ 0  0  0  0  0 33  0]  [ 0  0  0  0  0 15  0]
       305  [ 0 28  0  0  0  0  0]  [ 0 65  0  0  0  0  0]
   final [ 0  1 38  0  0  0  0] [ 0  0  0  0  0 48  0] [ 2  0  0  0  0  0 44] [ 0 93  0  0  0  0  0] [ 0  0  2 48  0  0  0] [ 0  1  0  0 48  0  0] [46  1  8  0  0  0  4]
 fold 2
        87  [ 0  0  2 31  0  1  0]  [ 0  0  0 17  0  0  0]
       115  [ 0  0 26  0  0  0  0]  [ 0  1 20  0  0  0  0]
       113  [16  0  0  0  0  0  4]  [28  0  0  0  0  0  0]
       135  [ 0 48  0  0  0  0  0]  [ 0 18  0  0  0  0  0]
       136  [ 0  0  0  0 30  0  0]  [ 0  0  0  0 18  0  0]
       158  [ 0  0  0  0  0 35  0]  [ 0  0  0  0  0 12  0]
       335  [ 0 66  0  0  0  0  0]  [ 0 29  0  0  0  0  0]
   final [ 0  0  0  0  0 47  0] [ 0  0  0  0 48  0  0] [44  0  0  0  0  0  4] [ 0  0  2 48  0  1  0] [ 0 95  0  0  0  0  0] [ 4  0  0  0  0  0 44] [ 0  1 46  0  0  0  0]
seconds 16.2

```

## run_python why the halves of crawling stay apart: structure of crawling against cone and bench

```python
"""Why is crawling cut and cone + bench not? Only to understand the merge costs (labels are used here, not in the idea)."""
import numpy as np
from movement_lab import folds, kmeans, load, standardize

np.set_printoptions(precision=2, suppress=True, linewidth=170)


def lda(A, la, B, ridge=0.1):
    """two classes 0/1, pooled covariance; returns the score of rows B (positive: class 1)"""
    m0, m1 = A[la == 0].mean(0), A[la == 1].mean(0)
    E = np.vstack([A[la == 0] - m0, A[la == 1] - m1])
    P = E.T @ E / (len(E) - 2)
    P = P + ridge * np.trace(P) / len(P) * np.eye(len(P))
    w = np.linalg.solve(P, m1 - m0)
    return (B - (m0 + m1) / 2) @ w


def separable(X, lab, child, seeds=(1, 2)):
    """share right over folds that keep a child together"""
    ok = []
    for s in seeds:
        for te in folds(child, s, 9):
            tr = np.setdiff1d(np.arange(len(lab)), te)
            if len(te) and len(set(lab[tr])) == 2:
                ok.append((lda(X[tr], lab[tr], X[te]) > 0) == lab[te])
    return np.concatenate(ok).mean()


for s in ("rqa", "autocorr"):
    X, y, child = load(s)
    Z = np.clip(standardize(X, X)[0], -2, 2)
    M = np.stack([Z[y == t].mean(0) for t in range(1, 8)])
    print("=====", s)
    print("mean squared length of a row, by task ", np.array([(Z[y == t] ** 2).sum(1).mean() for t in range(1, 8)]))
    print("squared length of the task mean       ", (M ** 2).sum(1))
    print("scatter inside the task (trace)       ", np.array([Z[y == t].var(0).sum() for t in range(1, 8)]))
    print("largest 3 variances inside the task   ", [np.linalg.eigvalsh(np.cov(Z[y == t].T))[::-1][:3].round(1).tolist() for t in range(1, 8)])
    L = M / np.linalg.norm(M, axis=1, keepdims=True)
    print("cosine between task means\n", L @ L.T)
    print("distance between task means\n", np.sqrt(((M[:, None] - M[None]) ** 2).sum(2)))
    sep = np.ones((8, 8))
    for a in range(1, 8):
        for b in range(a + 1, 8):
            r = (y == a) | (y == b)
            sep[a, b] = sep[b, a] = separable(Z[r], (y[r] == b).astype(int), child[r])
    print("pairs told apart with labels\n", sep[1:, 1:])
    # the two halves of crawling
    r = np.where(y == 2)[0]
    order = np.zeros(len(r), int)
    for c in np.unique(child[r]):
        q = np.where(child[r] == c)[0]
        order[q[1:]] = 1
    half, C = kmeans(Z[r], 2, 1)
    same = np.mean([len(set(half[child[r] == c])) == 1 for c in np.unique(child[r])])
    print("halves of crawling", np.bincount(half), "both crawls of a child in the same half", round(same, 2),
          "first/second recording by half", [np.bincount(order[half == h], minlength=2).tolist() for h in (0, 1)])
    print("first and second recording told apart with labels", round(separable(Z[r], order, child[r]), 2))
    print("cosine of the halves", round(float(C[0] @ C[1] / np.linalg.norm(C[0]) / np.linalg.norm(C[1])), 2),
          "distance", round(float(np.linalg.norm(C[0] - C[1])), 2), "squared lengths", (C ** 2).sum(1))
    e = C[1] - C[0]
    t = (Z[r] - C.mean(0)) @ e / np.linalg.norm(e)
    print("crawling along the line between its halves", np.histogram(t, 12)[0])
    v = np.linalg.svd(Z[r] - Z[r].mean(0), full_matrices=False)[2][0]
    print("crawling along its first direction        ", np.histogram((Z[r] - Z[r].mean(0)) @ v, 12)[0])
    q = np.where((y == 3) | (y == 7))[0]
    e = M[6] - M[2]
    print("cone + bench along the line of the means  ", np.histogram((Z[q] - (M[6] + M[2]) / 2) @ e / np.linalg.norm(e), 12)[0])
    t = np.zeros(len(q))
    for te in folds(child[q], 1, 9):
        tr = np.setdiff1d(np.arange(len(q)), te)
        t[te] = lda(Z[q][tr], (y[q][tr] == 7).astype(int), Z[q][te])
    print("cone + bench along the best line (unseen) ", np.histogram(t, 12)[0])
    w = np.sort(np.linalg.eigvalsh(np.cov(Z.T)))[::-1]
    E = Z - M[y - 1]
    print("variances of all rows     ", w[:12])
    print("variances inside the tasks", np.sort(np.linalg.eigvalsh(np.cov(E.T)))[::-1][:12])
    big = np.abs(C[1] - C[0]).argsort()[::-1][:6]
    print("features that split crawling most", big, "halves", C[0][big], C[1][big])
    d = M[6] - M[2]
    big = np.abs(d).argsort()[::-1][:6]
    print("features that split cone and bench most", big, "cone", M[2][big], "bench", M[6][big])

```

```
script: scripts/step02.py
exit code: 0   time: 0.26 s
--- stdout ---
===== rqa
mean squared length of a row, by task  [32.59 16.9  12.74 10.38 24.75 62.04 22.65]
squared length of the task mean        [26.07  4.67  5.85  4.33 18.1  54.18 13.42]
scatter inside the task (trace)        [ 6.52 12.24  6.89  6.05  6.65  7.86  9.22]
largest 3 variances inside the task    [[2.2, 1.6, 0.9], [6.4, 1.5, 1.1], [2.9, 1.4, 0.8], [2.7, 0.8, 0.7], [3.3, 1.0, 0.6], [3.6, 1.4, 0.8], [4.0, 2.2, 1.1]]
cosine between task means
 [[ 1.    0.12  0.75 -0.55 -0.64 -0.87  0.82]
 [ 0.12  1.    0.27 -0.35 -0.43 -0.46  0.2 ]
 [ 0.75  0.27  1.   -0.15 -0.72 -0.84  0.74]
 [-0.55 -0.35 -0.15  1.    0.12  0.45 -0.34]
 [-0.64 -0.43 -0.72  0.12  1.    0.63 -0.71]
 [-0.87 -0.46 -0.84  0.45  0.63  1.   -0.86]
 [ 0.82  0.2   0.74 -0.34 -0.71 -0.86  1.  ]]
distance between task means
 [[ 0.    5.29  3.66  6.49  8.47 12.05  2.97]
 [ 5.29  0.    2.78  3.48  5.54  8.56  3.87]
 [ 3.66  2.78  0.    3.42  6.23  9.49  2.47]
 [ 6.49  3.48  3.42  0.    4.51  6.68  4.79]
 [ 8.47  5.54  6.23  4.51  0.    5.71  7.32]
 [12.05  8.56  9.49  6.68  5.71  0.   10.68]
 [ 2.97  3.87  2.47  4.79  7.32 10.68  0.  ]]
pairs told apart with labels
 [[1.   0.99 0.97 0.99 1.   1.   0.94]
 [0.99 1.   0.98 1.   1.   0.98 0.99]
 [0.97 0.98 1.   0.98 1.   0.99 0.94]
 [0.99 1.   0.98 1.   0.99 0.97 0.99]
 [1.   1.   1.   0.99 1.   1.   1.  ]
 [1.   0.98 0.99 0.97 1.   1.   1.  ]
 [0.94 0.99 0.94 0.99 1.   1.   1.  ]]
halves of crawling [45 63] both crawls of a child in the same half 0.61 first/second recording by half [[14, 31], [40, 23]]
firs
... [99 characters cut] ...
row, by task  [29.68 22.69 11.12 19.76 21.46 52.53 30.47]
squared length of the task mean        [23.67 14.49  4.61 14.9  14.68 42.75 24.28]
scatter inside the task (trace)        [6.01 8.2  6.51 4.86 6.78 9.78 6.19]
largest 3 variances inside the task    [[1.5, 1.3, 0.6], [2.9, 1.4, 0.8], [2.5, 1.2, 0.7], [1.7, 1.0, 0.7], [2.2, 1.5, 1.0], [4.5, 1.8, 1.2], [1.4, 1.0, 0.9]]
cosine between task means
 [[ 1.    0.24 -0.19 -0.71 -0.57 -0.78  0.76]
 [ 0.24  1.    0.13 -0.69 -0.39 -0.67 -0.07]
 [-0.19  0.13  1.   -0.    0.07 -0.1  -0.34]
 [-0.71 -0.69 -0.    1.    0.28  0.91 -0.45]
 [-0.57 -0.39  0.07  0.28  1.    0.46 -0.49]
 [-0.78 -0.67 -0.1   0.91  0.46  1.   -0.58]
 [ 0.76 -0.07 -0.34 -0.45 -0.49 -0.58  1.  ]]
distance between task means
 [[ 0.    5.43  5.68  8.09  7.71 10.77  3.38]
 [ 5.43  0.    4.13  7.05  6.38  9.52  6.44]
 [ 5.68  4.13  0.    4.42  4.26  7.09  6.  ]
 [ 8.09  7.05  4.42  0.    4.63  3.39  7.49]
 [ 7.71  6.38  4.26  4.63  0.    5.84  7.57]
 [10.77  9.52  7.09  3.39  5.84  0.   10.2 ]
 [ 3.38  6.44  6.    7.49  7.57 10.2   0.  ]]
pairs told apart with labels
 [[1.   1.   1.   1.   1.   1.   1.  ]
 [1.   1.   0.99 0.99 0.99 1.   1.  ]
 [1.   0.99 1.   0.98 1.   0.99 1.  ]
 [1.   0.99 0.98 1.   1.   0.99 1.  ]
 [1.   0.99 1.   1.   1.   1.   1.  ]
 [1.   1.   0.99 0.99 1.   1.   1.  ]
 [1.   1.   1.   1.   1.   1.   1.  ]]
halves of crawling [41 67] both crawls of a child in the same half 0.69 first/second recording by half [[13, 28], [41, 26]]
first and second recording told apart with labels 0.75
cosine of the halves 0.8 distance 2.8 squared lengths [ 9.31 20.65]
crawling along the line between its halves [ 1  1  1  3  4 12 13 13 21 22 11  6]
crawling along its first direction         [ 1  1  1  3  4 12 14 18 23 14 10  7]
cone + bench along the line of the means   [ 3  7 10 15 13  5  1  2  5 14 22 11]
cone + bench along the best line (unseen)  [ 6  6 13 25  4  0  0  1 12 20 17  4]
variances of all rows      [13.82  5.26  1.99  1.35  0.93  0.72  0.52  0.46  0.39  0.27  0.23  0.18]
variances inside the tasks [1.86 1.12 0.81 0.67 0.54 0.43 0.35 0.28 0.26 0.23 0.18 0.13]
features that split crawling most [ 8  7  3 15 25  4] halves [ 0.07 -0.26 -0.25 -0.35 -0.14 -0.39] [-0.79 -1.1  -1.08 -1.17 -0.95 -1.18]
features that split cone and bench most [26 14 11  9  8 18] cone [0.71 0.7  0.7  0.69 0.94 0.04] bench [-1.64 -1.61 -1.56 -1.51 -0.78 -1.19]

```

## run_python number of small groups and the weight of the common scatter, on three seeds that the scorer does not use

```python
"""How many small groups, and how much of the common scatter in the cost of a merge?"""
import os
import time

import numpy as np
from movement_lab import folds, hits, load, name_groups, standardize
import idea

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = (11, 12, 13)
SMALLS = (10, 14, 18, 24)
RULES = {"own50": (50.0, 0.1), "own200": (200.0, 0.1), "common": (1e6, 0.1), "own50 r.3": (50.0, 0.3)}


def prune_fast(Z, lab, k, prior, ridge):
    member = [[g] for g in range(lab.max() + 1)]
    n = np.bincount(lab).astype(float)
    m = np.stack([Z[lab == g].mean(0) for g in range(len(n))])
    E = Z - m[lab]
    sc = np.stack([E[lab == g].T @ E[lab == g] for g in range(len(n))])
    while len(n) > k:
        P = sc.sum(0) / (len(Z) - len(n))
        P = P + ridge * np.trace(P) / len(P) * np.eye(len(P))
        a, b = np.triu_indices(len(n), 1)
        C = (sc[a] + sc[b] + prior * P) / (n[a] + n[b] + prior)[:, None, None]
        e = m[a] - m[b]
        h = n[a] * n[b] / (n[a] + n[b])
        cost = h * (e * np.linalg.solve(C, e[:, :, None])[:, :, 0]).sum(1)
        i = cost.argmin()
        a, b, e, h = a[i], b[i], e[i], h[i]
        sc[a] = sc[a] + sc[b] + h * np.outer(e, e)
        m[a] = (n[a] * m[a] + n[b] * m[b]) / (n[a] + n[b])
        n[a] += n[b]
        member[a] = member[a] + member[b]
        del member[b]
        n, m, sc = np.delete(n, b), np.delete(m, b, 0), np.delete(sc, b, 0)
    final = np.zeros(lab.max() + 1, int)
    for g, small in enumerate(member):
        final[small] = g
    return final


t0 = time.time()
res = {}
for s in ("rqa", "autocorr"):
    X, y, child = load(s)
    for seed in SEEDS:
        for i, te in enumerate(folds(child, seed)):
            tr = np.setdiff1d(np.arange(len(y)), te)
            A, B = standardize(X[tr], X[te])
            A, B = np.clip(A, -2, 2), np.clip(B, -2, 2)
            S, T = idea.votes(A, B, seed)
            np.savez(os.path.join(HERE, f"votes_{s}_{seed}_{i}.npz"), S=S.astype(np.float32), T=T.astype(np.float32))
            a, b = idea.cut(S, T, seed, 7)
            res.setdefault((s, "now", 7), []).append((seed, hits(a, b, y[tr], y[te]).mean()))
            for k in SMALLS:
                a, b = idea.cut(S, T, seed, k)
                res.setdefault((s, "pure", k), []).append((seed, (name_groups(a, y[tr])[b] == y[te]).mean()))
                for rule, (prior, ridge) in RULES.items():
                    f = prune_fast(A, a, 7, prior, ridge)
                    res.setdefault((s, rule, k), []).append((seed, hits(f[a], f[b], y[tr], y[te]).mean()))
        if time.time() - t0 > 100:
            print("stopped at", s, seed)
            break
for s in ("rqa", "autocorr"):
    now = np.array([v for _, v in res[s, "now", 7]])
    print(s, "now", round(now.mean(), 3))
    for rule in ("pure",) + tuple(RULES):
        line = []
        for k in SMALLS:
            v = np.array([x for _, x in res[s, rule, k]])
            line.append(f"{k}: {v.mean():.3f} (+-{(v - now).std(ddof=1) / np.sqrt(len(v)):.3f})")
        print("  ", rule.ljust(10), "  ".join(line))
print("seconds", round(time.time() - t0, 1))

```

```
script: scripts/step03.py
exit code: 0   time: 43.92 s
--- stdout ---
rqa now 0.806
   pure       10: 0.848 (+-0.008)  14: 0.883 (+-0.006)  18: 0.894 (+-0.007)  24: 0.904 (+-0.006)
   own50      10: 0.843 (+-0.008)  14: 0.826 (+-0.009)  18: 0.860 (+-0.009)  24: 0.860 (+-0.009)
   own200     10: 0.843 (+-0.008)  14: 0.840 (+-0.009)  18: 0.866 (+-0.010)  24: 0.880 (+-0.009)
   common     10: 0.845 (+-0.008)  14: 0.849 (+-0.008)  18: 0.870 (+-0.009)  24: 0.880 (+-0.009)
   own50 r.3  10: 0.843 (+-0.008)  14: 0.826 (+-0.008)  18: 0.857 (+-0.009)  24: 0.860 (+-0.010)
autocorr now 0.962
   pure       10: 0.952 (+-0.004)  14: 0.954 (+-0.003)  18: 0.951 (+-0.003)  24: 0.945 (+-0.005)
   own50      10: 0.953 (+-0.004)  14: 0.955 (+-0.003)  18: 0.948 (+-0.005)  24: 0.942 (+-0.006)
   own200     10: 0.953 (+-0.004)  14: 0.955 (+-0.003)  18: 0.953 (+-0.003)  24: 0.945 (+-0.005)
   common     10: 0.953 (+-0.004)  14: 0.955 (+-0.003)  18: 0.953 (+-0.003)  24: 0.945 (+-0.005)
   own50 r.3  10: 0.953 (+-0.004)  14: 0.955 (+-0.003)  18: 0.948 (+-0.005)  24: 0.942 (+-0.006)
seconds 43.8

```

## run_python small groups against vectors, with the common scatter, same three seeds

```python
"""Number of small groups against number of vectors, cost with the common scatter. Votes from the file if it is there."""
import os
import time

import numpy as np
from movement_lab import folds, hits, kmeans, load, name_groups, standardize, top_vectors, unit_rows
import idea
from test2 import prune_fast

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = (11, 12, 13)
GRID = [(k, v) for k in (18, 24, 30) for v in (10, 14, 20)] + [(24, 7), (24, 24)]


def cut(E, T, seed, k, v):
    w, U, d = E
    w, U = w[-v:], U[:, -v:]
    lab, C = kmeans(unit_rows(U), k, seed, starts=10)
    used = np.unique(lab)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return np.searchsorted(used, lab), ((V[:, None] - C[used][None]) ** 2).sum(2).argmin(1)


if __name__ == "__main__":
    t0, res, cached = time.time(), {}, 0
    for seed in SEEDS:
        for s in ("rqa", "autocorr"):
            X, y, child = load(s)
            for i, te in enumerate(folds(child, seed)):
                if time.time() - t0 > 108:
                    continue
                tr = np.setdiff1d(np.arange(len(y)), te)
                A, B = standardize(X[tr], X[te])
                A, B = np.clip(A, -2, 2), np.clip(B, -2, 2)
                f = os.path.join(HERE, f"votes_{s}_{seed}_{i}.npz")
                if os.path.exists(f):
                    S, T = (np.load(f)[k].astype(float) for k in ("S", "T"))
                    cached += 1
                else:
                    S, T = idea.votes(A, B, seed)
                E = top_vectors(S, 30)
                for k, v in GRID:
                    a, b = cut(E, T, seed, k, v)
                    p = (name_groups(a, y[tr])[b] == y[te]).mean()
                    g = prune_fast(A, a, 7, 1000.0, 0.1)
                    res.setdefault((s, k, v), []).append((hits(g[a], g[b], y[tr], y[te]).mean(), p, len(set(name_groups(g[a], y[tr])))))
    for s in ("rqa", "autocorr"):
        print(s, "small groups, vectors: accuracy, before merging, tasks with a group of their own")
        for k, v in GRID:
            r = np.array(res[s, k, v])
            print(f"   {k:2d} {v:2d}: {r[:, 0].mean():.3f} (+-{r[:, 0].std(ddof=1) / np.sqrt(len(r)):.3f})  {r[:, 1].mean():.3f}  {r[:, 2].mean():.2f}   n={len(r)}")
    print("seconds", round(time.time() - t0, 1), "votes from file", cached)

```

```
script: scripts/step04.py
exit code: 0   time: 82.71 s
--- stdout ---
rqa now 0.806
   pure       10: 0.848 (+-0.008)  14: 0.883 (+-0.006)  18: 0.894 (+-0.007)  24: 0.904 (+-0.006)
   own50      10: 0.843 (+-0.008)  14: 0.826 (+-0.009)  18: 0.860 (+-0.009)  24: 0.860 (+-0.009)
   own200     10: 0.843 (+-0.008)  14: 0.840 (+-0.009)  18: 0.866 (+-0.010)  24: 0.880 (+-0.009)
   common     10: 0.845 (+-0.008)  14: 0.849 (+-0.008)  18: 0.870 (+-0.009)  24: 0.880 (+-0.009)
   own50 r.3  10: 0.843 (+-0.008)  14: 0.826 (+-0.008)  18: 0.857 (+-0.009)  24: 0.860 (+-0.010)
autocorr now 0.962
   pure       10: 0.952 (+-0.004)  14: 0.954 (+-0.003)  18: 0.951 (+-0.003)  24: 0.945 (+-0.005)
   own50      10: 0.953 (+-0.004)  14: 0.955 (+-0.003)  18: 0.948 (+-0.005)  24: 0.942 (+-0.006)
   own200     10: 0.953 (+-0.004)  14: 0.955 (+-0.003)  18: 0.953 (+-0.003)  24: 0.945 (+-0.005)
   common     10: 0.953 (+-0.004)  14: 0.955 (+-0.003)  18: 0.953 (+-0.003)  24: 0.945 (+-0.005)
   own50 r.3  10: 0.953 (+-0.004)  14: 0.955 (+-0.003)  18: 0.948 (+-0.005)  24: 0.942 (+-0.006)
seconds 44.1
rqa small groups, vectors: accuracy, before merging, tasks with a group of their own
   18 10: 0.868 (+-0.012)  0.895  6.81   n=27
   18 14: 0.856 (+-0.014)  0.890  6.67   n=27
   18 20: 0.856 (+-0.012)  0.882  6.81   n=27
   24 10: 0.865 (+-0.012)  0.897  6.74   n=27
   24 14: 0.876 (+-0.012)  0.899  6.85   n=27
   24 20: 0.890 (+-0.010)  0.909  6.96   n=27
   30 10: 0.879 (+-0.012)  0.901  6.85   n=27
   30 14: 0.887 (+-0.012)  0.904  6.93   n=27
   30 20: 0.890 (+-0.010)  0.914  6.96   n=27
   24  7: 0.849 (+-0.011)  0.900  6.56   n=27
   24 24: 0.879 (+-0.010)  0.903  6.89   n=27
autocorr small groups, vectors: accuracy, before merging, tasks with a group of their own
   18 10: 0.954 (+-0.005)  0.956  7.00   n=27
   18 14: 0.958 (+-0.006)  0.958  7.00   n=27
   18 20: 0.941 (+-0.007)  0.944  7.00   n=27
   24 10: 0.959 (+-0.006)  0.958  7.00   n=27
   24 14: 0.959 (+-0.005)  0.959  7.00   n=27
   24 20: 0.950 (+-0.006)  0.951  7.00   n=27
   30 10: 0.951 (+-0.006)  0.956  7.00   n=27
   30 14: 0.955 (+-0.006)  0.958  7.00   n=27
   30 20: 0.958 (+-0.006)  0.956  7.00   n=27
   24  7: 0.956 (+-0.006)  0.960  7.00   n=27
   24 24: 0.946 (+-0.008)  0.949  7.00   n=27
seconds 38.5 votes from file 54

```

## score 28 small groups from 20 vectors, merged to 7 by Ward cost in units of the common scatter inside the groups

```python
"""Cut many small groups out of the votes of the maps, then merge them to seven.

The votes are the same as in vote_links (20 robust 7x7 maps, 200 passes). New is only the cut:
k-means makes 28 small groups (four times as many as needed) in the space of the 20 leading
vectors. After that the two groups that are cheapest to join are merged again and again until
7 are left. The cost of a merge is Ward's cost, but with distances in units of the scatter
inside the groups, so that a weighted sum of features that tells two groups apart counts."""
import numpy as np
from movement_lab import dist, kmeans, links, top_vectors, train_map, unit_rows

GROUPS, SMALL, VECTORS = 7, 28, 20


def votes(Ztr, Zte, seed, maps=20, size=7, passes=200):
    """S: how much the maps link two training rows, T: a new row and a training row."""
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
    """k groups of the training rows by spectral clustering, new rows go to the nearest centre."""
    w, U, d = top_vectors(S, vectors)
    lab, centres = kmeans(unit_rows(U), k, seed, starts=10)
    used = np.unique(lab)                                             # no empty groups
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return np.searchsorted(used, lab), ((V[:, None] - centres[used][None]) ** 2).sum(2).argmin(1)


def merge(Z, lab, k=GROUPS, ridge=0.1):
    """Joins the cheapest pair of groups of the rows Z until k are left. Returns the final
    group of every small group."""
    G = lab.max() + 1
    member = [[g] for g in range(G)]
    n = np.bincount(lab).astype(float)
    m = np.stack([Z[lab == g].mean(0) for g in range(G)])
    inside = (Z - m[lab]).T @ (Z - m[lab])                            # scatter inside all groups
    while len(n) > k:
        P = inside / (len(Z) - len(n))
        P = P + ridge * np.trace(P) / len(P) * np.eye(len(P))
        a, b = np.triu_indices(len(n), 1)
        e, h = m[a] - m[b], n[a] * n[b] / (n[a] + n[b])
        i = (h * (e @ np.linalg.inv(P) * e).sum(1)).argmin()
        a, b, e, h = a[i], b[i], e[i], h[i]
        inside = inside + h * np.outer(e, e)                          # scatter that the merge adds
        m[a], n[a] = (n[a] * m[a] + n[b] * m[b]) / (n[a] + n[b]), n[a] + n[b]
        m, n = np.delete(m, b, 0), np.delete(n, b)
        member[a] += member.pop(b)
    final = np.zeros(G, int)
    for g, small in enumerate(member):
        final[small] = g
    return final


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    a, b = cut(*votes(Ztr, Zte, seed), seed)
    final = merge(Ztr, a)
    return final[a], final[b]

```

```
mean 0.9280, best so far 0.8872 on the same seeds: +0.0408 (standard error 0.0047; children better / worse: 45 / 5)
  rqa       0.8947  (+0.0839)
  autocorr  0.9612  (-0.0023)
time 33.9 s. Score calls left: 2.
```

## Summary

```
Built: the votes of the 20 maps are unchanged; the cut now makes 28 small groups (k-means in the space of the 20 leading vectors) and then joins the cheapest pair again and again until 7 are left. Cost of a merge = Ward cost in units of the pooled scatter inside the current groups (10% ridge). The part of the idea that uses the scatter of the pair itself was dropped: the more weight the common scatter got, the better or equal (three seeds that the scorer does not use). Numbers chosen on the same three seeds: 14 small groups gave rqa 0.85, 24 to 30 gave 0.88 to 0.89, 14 to 20 vectors were about equal. Score: mean 0.928 against 0.887, rqa +0.084, autocorr -0.002. Reason (tested): in rqa crawling is a broad cloud with a large variance in one direction, so a plain cut into 7 divides it; after merging in units of the inner scatter almost every task has a group of its own (6.96 of 7). Autocorr was already right, there the small groups bring nothing.
```

