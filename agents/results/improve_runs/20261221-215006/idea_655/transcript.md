# Tighten quantile clip to 3.0

Replace the clip value in _qnorm(Ztr, Zte, 2.5) with _qnorm(Ztr, Zte, 3.0). Everything else stays the same: 30 maps, size 8, 100 passes. The quantile table already maps ranks to roughly N(0,1) values, so clip=3.0 only truncates the extreme tail beyond ~0.15% of each column (about 0–1 rows per column out of 432), preserving a little more of the heavy-tail signal that the 2.5 clip cuts.

Why: The clip at 2.0 hurt and removing the clip entirely also hurt, but 2.5 vs 3.0 is a much finer distinction: it lets the top/bottom ~0.15% of extreme values (up to 16 sd away) retain some information rather than being flattened, which may help the rqa set where tails carry genuine task signal.

## run_python Check clip 3.0 runs on autocorr, seed 1, vs clip 2.5

```python
import time
from movement_lab import score
import best  # current best module? actually best.py has cluster
# Instead: replicate with clip 3.0
import math, numpy as np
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

def cluster30(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 3.0)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def cluster25(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

t0 = time.time()
res = score(cluster30, sets=("autocorr",), seeds=(1,))
print("clip3.0:", res, "time", time.time()-t0)
t0 = time.time()
res2 = score(cluster25, sets=("autocorr",), seeds=(1,))
print("clip2.5:", res2, "time", time.time()-t0)
```

```
script: scripts/step01.py
exit code: 0   time: 21.44 s
--- stdout ---
clip3.0: {'autocorr': 0.8958333333333334, 'mean': 0.8958333333333334} time 10.376718282699585
clip2.5: {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629} time 10.974236488342285

```

## score Clip 2.5 -> 3.0 in quantile normalization, everything else unchanged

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
    Ztr, Zte = _qnorm(Ztr, Zte, 3.0)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8998, best so far 0.9009 on the same seeds: -0.0012 (standard error 0.0012; children better / worse: 8 / 13)
  rqa       0.6493  (-0.0046)
  autocorr  0.8993  (+0.0000)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 26.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: identical to best.py (vote_links, 30 maps, size 8, 100 passes) but with the quantile-normalization clip raised from 2.5 to 3.0. Scores (all five sets, same seeds): mean 0.8998 vs best 0.9009, difference -0.0012 ± 0.0012 — well below the 0.005 noise level. Per set: rqa -0.0046, autocorr 0.0000, spectr -0.0012, mix 0.0000, tsfresh 0.0000; children better/worse 8/13. Conclusion: the idea is clearly not an improvement — the change is neutral. Likely reason: the quantile table already maps all 432 ranks into a smooth Gaussian range, so rows beyond ±2.5 sd are essentially only a handful per column; keeping them (clip 3.0) neither adds usable tail signal nor distorts the map enough to matter, so the winner-node voting is unchanged. Not worth keeping.
