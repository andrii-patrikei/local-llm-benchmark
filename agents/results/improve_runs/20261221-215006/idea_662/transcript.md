# Lower quantile clip to 2.2

Replace _qnorm(Ztr, Zte, 2.5) with _qnorm(Ztr, Zte, 2.2). Everything else stays the same: 30 maps, size 8, 100 passes. A clip at 2.2 is intermediate between the failed 2.0 and the current 2.5, trimming the extreme tail of the quantile-normalized distribution more gently than 2.0 while still removing outlier influence.

Why: The 2.0 clip slightly hurt because it removed too much tail information; 2.2 is a small, targeted reduction that might preserve more of the signal in the bulk while still suppressing the heaviest outliers that distort Manhattan distances.

## run_python Check clip=2.2 runs and speed on autocorr, seed 1

```python
import numpy as np, time, math
from movement_lab import score, load, standardize, folds
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = best._qnorm(Ztr, Zte, 2.2)
    from movement_lab import vote_links
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

t0=time.time()
X, y, child = load("autocorr")
folds_list = folds(child, 1, k=9)
tr, te = folds_list[0], folds_list[1]
Ztr, Zte = standardize(X[tr], X[te])
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time()-t0, "groups", len(set(gtr)), len(set(gte)))
acc = movement_lab_hits = None
from movement_lab import hits
print("acc", hits(gtr, gte, y[tr], y[te]))
```

```
script: scripts/step01.py
exit code: 0   time: 0.37 s
--- stdout ---
time 0.28699636459350586 groups 7 7
acc [ True  True  True False  True  True  True  True  True  True False False
  True  True  True False  True  True  True False False  True  True  True
  True  True  True False  True False  True  True  True  True  True False
 False  True  True  True  True  True  True False  True  True  True  True]

```

## score Same as best.py but quantile clip lowered from 2.5 to 2.2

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
    Ztr, Zte = _qnorm(Ztr, Zte, 2.2)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.9012, best so far 0.9009 on the same seeds: +0.0002 (standard error 0.0013; children better / worse: 12 / 9)
  rqa       0.6551  (+0.0012)
  autocorr  0.8981  (-0.0012)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9757  (+0.0023)
time 27.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: identical to the current best method (quantile-normalize + vote_links, 30 maps of size 8, 100 passes) but with the quantile clip lowered from 2.5 to 2.2. Scores: mean 0.9012 vs 0.9009 best (+0.0002, standard error 0.0013) — a difference well below the noise threshold of ~0.005, with children split 12 better / 9 worse. The per-set changes are all within ±0.002. Conclusion: the clip value between 2.0 and 2.5 makes no measurable difference; the 2.2 clip neither recovers the signal lost at 2.0 nor improves on 2.5. Most likely reason (guess): after quantile normalization the mass beyond ±2.2 sd is tiny (a fraction of a percent of rows), so clipping at 2.2 vs 2.5 changes almost nothing in the Manhattan distances the maps use; only a much stronger clip (as at 2.0) or no clip moves the result. Idea rejected; the 2.5-clip best remains unchanged.
