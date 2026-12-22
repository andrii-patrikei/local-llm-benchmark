# Rank-transform test placement via kNN

After vote_links returns gtr for training rows, compute Manhattan distances from every test row to all 432 training rows in the clipped feature space. For each test row, take the 12 nearest training rows and assign it the majority group among them. This replaces vote_links' spectral centroid placement for test rows only, leaving training groups unchanged.

Why: Distance-weighted kNN already showed a small positive trend (+0.0011 fresh seeds) at k=15. The spectral embedding's k-means centroids can be pulled by outliers in the 7-dim embedding, while a direct local majority vote in the raw clipped space is immune to that. k=12 is between the successful 10 and the neutral 25.

## run_python test kNN placement runs and speed on autocorr seed 1

```python
import time
import numpy as np
from movement_lab import vote_links, load, score

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    # Manhattan distances test -> training
    D = np.abs(Zte[:, None, :] - Ztr[None, :, :]).sum(axis=2)
    idx = np.argpartition(D, 12, axis=1)[:, :12]
    k = 12
    groups = np.zeros(len(Zte), dtype=int)
    for i in range(len(Zte)):
        vals, cnts = np.unique(gtr[idx[i]], return_counts=True)
        # tie-break by smallest group id
        best = vals[np.argmax(cnts)]
        groups[i] = best
    return gtr, groups

t0 = time.time()
gtr, gte = cluster(load("autocorr")[0], load("autocorr")[0], 1)
print("time", time.time()-t0, "n groups tr", len(np.unique(gtr)), "n groups te", len(np.unique(gte)))
X, y, child = load("autocorr")
from movement_lab import standardize, score
Z, _ = standardize(X, X)
print(score(cluster, sets=("autocorr",), seeds=(1,)))
```

```
script: scripts/step01.py
exit code: 0   time: 11.07 s
--- stdout ---
time 2.1789329051971436 n groups tr 7 n groups te 7
{'autocorr': 0.9050925925925926, 'mean': 0.9050925925925926}

```

## score k=12 Manhattan majority-vote placement of test rows, training groups from vote_links unchanged

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = np.abs(Zte[:, None, :] - Ztr[None, :, :]).sum(axis=2)
    idx = np.argpartition(D, 12, axis=1)[:, :12]
    groups = np.zeros(len(Zte), dtype=int)
    for i in range(len(Zte)):
        vals, cnts = np.unique(gtr[idx[i]], return_counts=True)
        groups[i] = vals[np.argmax(cnts)]
    return gtr, groups
```

```
mean 0.8949, best so far 0.8944 on the same seeds: +0.0005 (standard error 0.0020; children better / worse: 11 / 14)
  rqa       0.6493  (+0.0116)
  autocorr  0.8993  (-0.0069)
  spectr    0.9861  (+0.0046)
  mix       0.9769  (-0.0012)
  tsfresh   0.9630  (-0.0058)
time 23.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: training groups from vote_links (unchanged), then test rows placed by majority group of their 12 nearest training rows (Manhattan distance in the clipped 27-dim space), replacing the spectral centroid placement. Scored mean 0.8949 vs best 0.8944 on the same seeds: +0.0005 with standard error 0.0020, and 11 children better / 14 worse — a difference well below the ~0.005 seed-to-seed scale, so the change is neutral. Per set it helped rqa (+0.0116) and spectr (+0.0046) but hurt autocorr (-0.0069) and tsfresh (-0.0058). Most likely reason: vote_links' spectral placement is already robust for most feature sets, and raw-space kNN voting trades away the embedding's global smoothing without gaining enough locally — the net effect averages to zero across sets. (Why rqa improves: guess — the weak, heavy-tailed rqa features may be exactly where outlier-pulled centroids do most damage, so direct local voting helps there.) Not adopted as an improvement; result is within noise.
