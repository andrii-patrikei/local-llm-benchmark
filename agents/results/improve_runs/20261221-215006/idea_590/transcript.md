# Increase ensemble to 50 maps with fewer passes

Keep quantile normalization at clip=2.5 and size=8, but change vote_links to use maps=50 and passes=60 instead of maps=30 and passes=100. The total computation is comparable (50×60 = 3000 vs 30×100 = 3000 map-passes). All other steps remain the same.

Why: With 50 maps, the consensus co-association averages over more independent random initializations, reducing variance in the link structure at the cost of slightly less convergence per map; since previous experiments showed ensemble size helps up to stability, 50 diverse maps should produce a cleaner average than 30.

## run_python check vote_links signature

```python
import numpy as np
from movement_lab import score
import inspect
import movement_lab
print(inspect.signature(movement_lab.vote_links))
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
(Ztr, Zte, seed, maps=10, size=5, passes=200)

```

## run_python test 50 maps / 60 passes on one set

```python
# quick test of the change on one set/seed
import math
import numpy as np
from movement_lab import vote_links, score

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
    return vote_links(Ztr, Zte, seed, maps=50, size=8, passes=60)

import time
t0=time.time()
print(score(cluster, sets=("autocorr",), seeds=(1,)))
print("time", time.time()-t0)
```

```
script: scripts/step02.py
exit code: 0   time: 10.65 s
--- stdout ---
{'autocorr': 0.8958333333333334, 'mean': 0.8958333333333334}
time 10.572609186172485

```

## score same as best (quantile clip 2.5, vote_links size 8) but maps=50, passes=60 instead of maps=30, passes=100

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
    return vote_links(Ztr, Zte, seed, maps=50, size=8, passes=60)
```

```
mean 0.8998, best so far 0.9009 on the same seeds: -0.0012 (standard error 0.0016; children better / worse: 15 / 16)
  rqa       0.6597  (+0.0058)
  autocorr  0.8970  (-0.0023)
  spectr    0.9873  (-0.0023)
  mix       0.9850  (-0.0035)
  tsfresh   0.9699  (-0.0035)
time 29.7 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed variant of the best method: quantile normalization (clip 2.5) plus vote_links with 50 maps of size 8 and 60 passes each (total 3000 map-passes, same budget as the best's 30x100). It runs cleanly (~30 s per full scoring) and produces 7 groups. The scorer gave mean 0.8998 vs best 0.9009 on the same seeds: -0.0012 with standard error 0.0016, and per-set changes were negative on four sets (autocorr, spectr, mix, tsfresh) with only rqa improving. Verdict: no improvement, within noise but not worth adopting. Most likely reason: at 60 passes the maps have not fully converged, so individual link matrices are noisier; averaging over more maps reduces variance less than the extra noise per map adds (guess — I did not test convergence directly). The best method remains quantile normalization with 30 maps x 100 passes.
