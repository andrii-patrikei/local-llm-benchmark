# Keep only the strong principal directions of features

In cluster(), fit a principal component analysis on Ztr only: take the eigenvectors of the covariance matrix of Ztr, sort them by eigenvalue, and keep the first m components where the cumulative share of the eigenvalues first reaches 0.95. Project Ztr and Zte onto these components (no rescaling of the components). Then clip the projected values to -2..2 and call vote_links as now with the same maps, size and passes. The map, the links and the spectral step stay unchanged.

Why: The 27 features contain many small directions that mostly carry noise and the differences in measurement, and Manhattan distance counts those directions as much as the real movement signal. Keeping the directions with most of the variance should make the node distances follow the task structure better, which is where rqa loses crawling against cone shuffle run.

## run_python one feature set, one seed: components kept, time, groups

```python
import sys, time
import numpy as np
sys.path.insert(0, "/home/claude/desks/haiku/idea_124")
import movement_lab as ml
from method import cluster

X, y, child = ml.load("rqa")
folds_ = ml.folds(child, 1)
tr = np.concatenate(folds_[1:])
te = folds_[0]
Ztr, Zte = ml.standardize(X[tr], X[te])
mu = Ztr.mean(0)
vals = np.sort(np.linalg.eigvalsh(np.cov((Ztr - mu).T)))[::-1]
share = np.cumsum(vals) / vals.sum()
print("components kept at 0.95:", int(np.searchsorted(share, 0.95) + 1))
t = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time() - t, 2), "s")
print("groups", sorted(set(int(g) for g in gtr)), sorted(set(int(g) for g in gte)))

```

```
script: scripts/step01.py
exit code: 0   time: 0.3 s
--- stdout ---
components kept at 0.95: 9
time 0.2 s
groups [0, 1, 2, 3, 4, 5, 6] [0, 1, 2, 3, 4, 5, 6]

```

## score PCA on training rows, keep components to 95% variance (9 of 27), then clip and vote_links

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    # principal directions from the training rows only
    mu = Ztr.mean(0)
    C = np.cov((Ztr - mu).T)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    share = np.cumsum(vals) / vals.sum()
    m = int(np.searchsorted(share, 0.95) + 1)
    P = vecs[:, :m]
    Ptr, Pte = (Ztr - mu) @ P, (Zte - mu) @ P
    Ptr, Pte = np.clip(Ptr, -2, 2), np.clip(Pte, -2, 2)
    return vote_links(Ptr, Pte, seed, maps=20, size=7, passes=200)

```

```
mean 0.8348, best so far 0.8872 on the same seeds: -0.0524 (standard error 0.0091; children better / worse: 7 / 40)
  rqa       0.7888  (-0.0220)
  autocorr  0.8808  (-0.0828)
time 13.4 s. Score calls left: 2.
```

## Summary

```
Built: principal components of the training rows (centred), eigenvectors sorted by eigenvalue, kept up to the first point where the cumulative share reaches 0.95 (9 of 27 components). Train and test rows are projected onto them without rescaling, clipped to -2..2, then vote_links runs unchanged. Test: runs in about 0.2 s on one split, 7 groups. Score: mean 0.8348 vs 0.8872 (-0.0524, standard error 0.0091), rqa 0.7888 (-0.0220), autocorr 0.8808 (-0.0828); 7 children better, 40 worse. Clearly worse, so no rescue. Most likely reason (guess): the low-variance directions of the features are where the autocorr task differences sit (shuttle run and bench jumping), and the Manhattan distance on the projected rows loses them, while the projection also mixes the features together and so removes the per-feature meaning that the map relies on.
```

