# Each map decides its groups, then maps vote

In vote_links, for every map i build its own similarity Qi = Q[a][:, a] as now, and cut it into 7 groups: w, U, d = top_vectors(Qi + 1e-9, 7); g, _ = kmeans(unit_rows(U), 7, 1000*seed+i). Replace S by the mean over the 20 maps of the 0/1 matrix (g[:, None] == g[None]). Replace T (test by training) by the mean of H[b], where H[n, r] = share of the training rows r's group among the rows of map i that fall in the same group as node n: that is, give each test row the group of its nearest training row in Q terms, gt = g[Q[np.ix_(b, a)].argmax(1)], and add (gt[:, None] == g[None]) / 20. The final spectral cut and test placing stay unchanged.

Why: Each map's grouping is one stable end state; voting on who belongs together counts clear decisions instead of blurring node similarities, so a split that only some maps make (crawling) is outvoted by the others.

## run_python rqa one seed, runtime

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, score

def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        _, U, _ = top_vectors(Q[np.ix_(a, a)] + 1e-9, 7)
        g, _ = kmeans(unit_rows(U), 7, 1000 * seed + i)
        gt = g[Q[np.ix_(b, a)].argmax(1)]
        S += (g[:, None] == g[None]) / maps
        T += (gt[:, None] == g[None]) / maps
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
exit code: 0   time: 7.02 s
--- stdout ---
{'rqa': 0.7986111111111112, 'mean': 0.7986111111111112} 6.924316644668579

```

## score each map cuts into 7 groups, co-membership voting

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, score

def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        _, U, _ = top_vectors(Q[np.ix_(a, a)] + 1e-9, 7)
        g, _ = kmeans(unit_rows(U), 7, 1000 * seed + i)
        gt = g[Q[np.ix_(b, a)].argmax(1)]
        S += (g[:, None] == g[None]) / maps
        T += (gt[:, None] == g[None]) / maps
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
mean 0.8863, best so far 0.8872 on the same seeds: -0.0009 (standard error 0.0015; children better / worse: 7 / 9)
  rqa       0.8056  (-0.0052)
  autocorr  0.9670  (+0.0035)
time 54.1 s. Score calls left: 2.
```

## Summary

```
Built as written: each of the 20 maps cuts its own similarity into 7 groups; co-membership votes replace S and T; final cut unchanged. Score: mean -0.0009 (se 0.0015), rqa -0.005, autocorr +0.004; no gain. Guess: most maps make the same crawling split, so hard votes do not outvote it, and in rqa hard decisions lose the graded information.
```

