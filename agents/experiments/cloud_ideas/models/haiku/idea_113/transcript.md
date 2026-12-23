# Refit k-means centres on the strongest rows only

Keep vote_links as it is up to the line that calls kmeans. Run kmeans(unit_rows(U), GROUPS, seed) once to get the labels and centres. For each training row compute its margin m = (distance to its own centre) / (distance to the nearest other centre), using squared distances. Keep only the rows with m below the median of m. For each group, set its new centre to the mean of the kept rows of that group (if a group has none, keep the old centre). Assign every training row and every test row (V as now) to the nearest new centre, and return those labels and the test labels.

Why: Rows near a boundary pull the centre towards the neighbouring task, which is how crawling and cone shuffle run blur together; refitting on the strong joints keeps each centre at the core of its task, and the same centres then place the test rows.

## run_python one feature set rqa, seed 1: runs, time, number of groups

```python
import numpy as np
import movement_lab as ml
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans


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
    lab, centres = kmeans(X, GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)

    # margin of each training row: own centre vs nearest other centre (squared distances)
    D2 = ((X[:, None] - centres[None]) ** 2).sum(2)
    own = D2[np.arange(len(X)), lab]
    other = np.where(np.arange(GROUPS)[None] == lab[:, None], np.inf, D2).min(1)
    m = own / np.maximum(other, 1e-12)
    keep = m <= np.median(m)

    new = centres.copy()
    for j in range(GROUPS):
        sel = keep & (lab == j)
        if sel.any():
            new[j] = X[sel].mean(0)

    lab_new = ((X[:, None] - new[None]) ** 2).sum(2).argmin(1)
    test_lab = ((V[:, None] - new[None]) ** 2).sum(2).argmin(1)
    return lab_new, test_lab

```

```
script: scripts/step01.py
exit code: 0   time: 0.09 s
--- stdout ---

```

## run_python rqa, seed 1: does it run, time, accuracy

```python
import time
import movement_lab as ml
import refit

t = time.time()
res = ml.score(refit.cluster, sets=("rqa",), seeds=(1,))
print("result:", res)
print("seconds:", round(time.time() - t, 1))

```

```
script: scripts/step02.py
exit code: 0   time: 3.73 s
--- stdout ---
result: {'rqa': 0.8078703703703703, 'mean': 0.8078703703703703}
seconds: 3.6

```

## score refit k-means centres on the strongest half of rows

```python
import numpy as np
import movement_lab as ml
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans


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
    lab, centres = kmeans(X, GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)

    # margin of each training row: own centre vs nearest other centre (squared distances)
    D2 = ((X[:, None] - centres[None]) ** 2).sum(2)
    own = D2[np.arange(len(X)), lab]
    other = np.where(np.arange(GROUPS)[None] == lab[:, None], np.inf, D2).min(1)
    m = own / np.maximum(other, 1e-12)
    keep = m <= np.median(m)

    new = centres.copy()
    for j in range(GROUPS):
        sel = keep & (lab == j)
        if sel.any():
            new[j] = X[sel].mean(0)

    lab_new = ((X[:, None] - new[None]) ** 2).sum(2).argmin(1)
    test_lab = ((V[:, None] - new[None]) ** 2).sum(2).argmin(1)
    return lab_new, test_lab

```

```
mean 0.8869, best so far 0.8872 on the same seeds: -0.0003 (standard error 0.0003; children better / worse: 0 / 1)
  rqa       0.8102  (-0.0006)
  autocorr  0.9635  (+0.0000)
time 28.5 s. Score calls left: 2.
```

## Summary

```
Built refit.py: vote_links unchanged up to kmeans; then margin = own-centre / nearest-other-centre distance, keep rows with margin at or below the median, recentre each group on its kept rows, and place training and test rows with the new centres. Runs in about 4 s per set and seed. Score: mean 0.8869 vs best 0.8872 (-0.0003, within noise; rqa 0.8102 -0.0006, autocorr 0.9635 +0.0000). Not an improvement. Most likely reason (guess): the kmeans centres already sit near the cores of the groups, and the median cut removes so few boundary rows that the recentred centres barely move, so the labels hardly change.
```

