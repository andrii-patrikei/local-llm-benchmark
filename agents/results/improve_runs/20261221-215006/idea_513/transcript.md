# Increase ensemble to 35 maps at 85 passes

Keep clipping at ±3 (quantile table, clip=2.5 as in current best), but change from 30 maps × 100 passes to 35 maps × 85 passes (total 2975 passes, slightly under current 3000). Use size=8 grid. The extra 5 maps provide more diverse initializations for the co-association averaging, while 85 passes remains sufficient for convergence based on earlier findings.

Why: Prior attempts at more maps with fewer passes (40×75, 60×50) hurt because too few passes degraded map quality. At 85 passes the maps are likely still near convergence (the best method uses 100), while the modest increase in map count adds ensemble diversity without over-diluting.

## run_python check 35x85 runs and timing on autocorr

```python
import time
import numpy as np
from movement_lab import load, standardize, score

exec(open('best.py').read())

def cluster_new(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    from movement_lab import vote_links
    return vote_links(Ztr, Zte, seed, maps=35, size=8, passes=85)

X, y, child = load('autocorr')
Ztr = X[:300]; Zte = X[300:]
t0 = time.time()
gtr, gte = cluster_new(Ztr, Zte, 1)
print('time', time.time()-t0)
print('groups tr', sorted(set(gtr)), 'groups te', sorted(set(gte)))
```

```
script: scripts/step01.py
exit code: 0   time: 1.7 s
--- stdout ---
time 1.6190834045410156
groups tr [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)] groups te [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)]

```

## score 35 maps x 85 passes (was 30 x 100), clip 2.5 unchanged

```python
import math
import numpy as np
from movement_lab import vote_links


def _quantile_table(N):
    tab = np.empty(N)
    s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p:
                lo = mid
            else:
                hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab


def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float)
    Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=35, size=8, passes=85)
```

```
mean 0.8993, best so far 0.9009 on the same seeds: -0.0016 (standard error 0.0013; children better / worse: 9 / 13)
  rqa       0.6528  (-0.0012)
  autocorr  0.8958  (-0.0035)
  spectr    0.9896  (+0.0000)
  mix       0.9861  (-0.0023)
  tsfresh   0.9722  (-0.0012)
time 28.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed variant: quantile-normalize with clip ±2.5, then vote_links with 35 maps × 85 passes on the 8×8 grid (was 30 × 100). It ran quickly (1.6 s on a 300-row training split, 28 s for the full scorer) and produced exactly 7 groups. The scorer gave mean 0.8993 vs the best 0.9009 (-0.0016 ± 0.0013 SE), with 9 children better and 13 worse — a change within noise but leaning slightly negative, and no set improved meaningfully. The extra map diversity at the cost of slightly fewer passes did not help; the current 30 × 100 configuration already sits near the ensemble's saturation point, so adding maps merely dilutes without gaining stability. Conclusion: the idea is neutral-to-slightly-worse and not adopted.
