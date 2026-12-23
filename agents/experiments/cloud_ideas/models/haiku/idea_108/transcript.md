# Diffusion-time weighting of the spectral embedding

Keep vote_links as it is, but change how the embedding is built after top_vectors. Use the eigenvalues w and eigenvectors U from top_vectors(S, 7) and replace the unit-row step by U_t = U * (w / w.max()) ** 4, so the slowest modes with the largest eigenvalues keep their size and the faster modes fade. Then do kmeans(unit_rows(U_t), 7, seed) and use U_t in place of U for the test rows as well, with the same division by w as now. Everything else stays the same.

Why: The 7 eigenvectors currently count equally in the k-means space, so the noisy directions have as much say as the directions that separate the tasks. Heat-like weighting with a time of 4 suppresses the directions that come from individual children and noisy links, leaving the broad task structure, which should help the rqa groups that are now merged.

## run_python smoke test: one rqa fold, seed 1, time, 7 groups, repeatability

```python
import sys, time
import numpy as np
sys.path.insert(0, "/home/claude/desks/haiku/idea_108")
import movement_lab as ml
from diffusion import cluster
X, y, child = ml.load("rqa")
f = ml.folds(child, 1)[0]
test_idx = np.array(f)
train_idx = np.setdiff1d(np.arange(len(X)), test_idx)
Ztr, Zte = ml.standardize(X[train_idx], X[test_idx])
t = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
gtr2, gte2 = cluster(Ztr, Zte, 1)
print("time", round(time.time() - t, 1), "s for two runs")
print("groups train", sorted(set(gtr.tolist())), "test", sorted(set(gte.tolist())))
print("repeatable", np.array_equal(gtr, gtr2) and np.array_equal(gte, gte2))

```

```
script: scripts/step01.py
exit code: 0   time: 0.88 s
--- stdout ---
time 0.8 s for two runs
groups train [0, 1, 2, 3, 4, 5, 6] test [0, 1, 2, 3, 4, 5, 6]
repeatable True

```

## score diffusion-time weighting t=4 of the spectral eigenvectors

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    # diffusion-time weighting: slow modes (large eigenvalues) keep their size, fast ones fade
    Ut = U * (w / w.max()) ** 4
    lab, centres = kmeans(unit_rows(Ut), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ Ut / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8845, best so far 0.8872 on the same seeds: -0.0026 (standard error 0.0017; children better / worse: 6 / 11)
  rqa       0.8056  (-0.0052)
  autocorr  0.9635  (+0.0000)
time 28.2 s. Score calls left: 2.
```

## Summary

```
Built a copy of vote_links in which the 7 leading eigenvectors are weighted by (w/max w)^4 before k-means (and for the test rows, with the same division by w as before). Everything else unchanged: maps=20, size=7, passes=200, clip to plus or minus 2. Smoke test on one rqa fold: 7 groups, repeatable, under 1 s per run. Score: mean 0.8845 vs best 0.8872 (-0.0026, SE 0.0017; children better/worse 6/11); rqa 0.8056 (-0.0052), autocorr 0.9635 (0.0000). Slightly worse on rqa and no gain on autocorr; below the 0.005 threshold, so no further checks. Most likely reason (guess, not tested): the eigenvalues are close to each other, so the weighting changes little, and the k-means space loses the small directions that separate cone shuffle run from bench jumping.
```

