# Feature-wise clip before quantile transform

Before computing _qnorm, clip each column of Ztr and Zte to ±3 MAD from its column median (using median and MAD of the training set for both). Then apply the current _qnorm with clip=2.5 as before. This pre-trims the most extreme outliers (up to 16 sd) before they enter the rank computation, so that the Gaussian quantile mapping is computed from a less contaminated distribution and the quantile ranks of the bulk of data are not distorted.

Why: Values up to 16 sd distort the column sort that underlies _qnorm: one extreme outlier shifts every rank below it by 1, subtly changing the Gaussian mapping for many rows. Pre-clipping at ±3 MAD (roughly the 99th percentile for Gaussian data) limits how many values are extreme without discarding moderate variation.

## run_python Compare old vs MAD-preclipped vote_links on two sets, 3 seeds

```python
import math, time
import numpy as np
from movement_lab import load, folds, standardize, score, vote_links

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

def _mad_preclip(Ztr, Zte):
    med = np.median(Ztr, axis=0)
    mad = np.median(np.abs(Ztr - med), axis=0) * 1.4826
    sd = Ztr.std(axis=0)
    scale = np.where(mad > 1e-12, mad, sd)
    scale = np.where(scale > 1e-12, scale, 1.0)
    lo, hi = med - 3.0 * scale, med + 3.0 * scale
    return np.clip(Ztr, lo, hi), np.clip(Zte, lo, hi)

def old_cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def new_cluster(Ztr, Zte, seed):
    Ztr, Zte = _mad_preclip(Ztr, Zte)
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

for name in ("autocorr", "rqa"):
    X, y, child = load(name)
    for fn, tag in ((old_cluster, "old"), (new_cluster, "new")):
        t0 = time.time()
        r = score(fn, sets=(name,), seeds=(1, 2, 3))
        print(name, tag, {k: round(v, 4) for k, v in r.items()}, "time %.1fs" % (time.time() - t0))
```

```
script: scripts/step01.py
exit code: 0   time: 109.73 s
--- stdout ---
autocorr old {'autocorr': 0.8997, 'mean': 0.8997} time 28.2s
autocorr new {'autocorr': 0.9005, 'mean': 0.9005} time 27.9s
rqa old {'rqa': 0.6543, 'mean': 0.6543} time 27.1s
rqa new {'rqa': 0.6566, 'mean': 0.6566} time 26.4s

```

## score MAD-based ±3-scaled-MAD pre-clip of columns before the Gaussian quantile transform, then unchanged vote_links(30 maps, size 8)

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


def _mad_preclip(Ztr, Zte):
    med = np.median(Ztr, axis=0)
    mad = np.median(np.abs(Ztr - med), axis=0) * 1.4826
    sd = Ztr.std(axis=0)
    scale = np.where(mad > 1e-12, mad, sd)
    scale = np.where(scale > 1e-12, scale, 1.0)
    lo, hi = med - 3.0 * scale, med + 3.0 * scale
    return np.clip(Ztr, lo, hi), np.clip(Zte, lo, hi)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _mad_preclip(Ztr, Zte)
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8988, best so far 0.9009 on the same seeds: -0.0021 (standard error 0.0017; children better / worse: 12 / 16)
  rqa       0.6493  (-0.0046)
  autocorr  0.8970  (-0.0023)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9711  (-0.0023)
time 26.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed method: before the Gaussian quantile transform (_qnorm with clip=2.5), each column of Ztr/Zte is clipped to ±3 scaled-MAD (median ± 3×1.4826×MAD from the training column median, falling back to sd when MAD=0) from the current best (vote_links, 30 maps, size 8), keeping everything else unchanged. Local check on autocorr and rqa showed tiny positive deltas (+0.0008, +0.0023), but the full 5-set score gave mean 0.8988 vs best 0.9009 (-0.0021, se 0.0017), i.e. no improvement — the difference is within seed noise but slightly negative, with rqa and tsfresh a bit worse. Reason: the pre-clip is largely redundant because the rank-based quantile transform is invariant to the order-preserving part of clipping except for ties at the boundary; clipping ~1% of values at ±3 MAD mostly creates tied extreme values at the clip bound, which changes ranks of the outliers (whose exact values barely matter for Manhattan-distance map votes anyway) without changing the bulk mapping. So the "outlier distorts ranks" hypothesis is not the binding issue here. Not adopted; best remains the original best.py.
