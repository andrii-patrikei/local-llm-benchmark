# Train maps with rank-normalized features

Instead of the quantile-table mapping in _qnorm, convert each training column to normalized ranks: r_i = (rank_i + 0.5) / N, then z_i = sqrt(2) * inverse_normal_cdf(2*r_i - 1), computed with scipy-free bisection as in _quantile_table. Apply the same rank positions to test rows, clip both matrices to ±2.0, and run the unchanged 30-map vote_links pipeline.

Why: Rank-to-normal gives a smoother Gaussian-like scale than the discrete quantile table and strongly suppresses the extreme tails. This may improve Manhattan distances and second-best node choices without changing the map architecture.

## run_python check rank-normal + clip 2.0 version runs on one set/seed

```python
import numpy as np, time
import movement_lab as ml

def _quantile_table(N):
    import math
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

def _ranknormal(Ztr, Zte, clip=2.0):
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
    A, B = _ranknormal(Ztr, Zte, 2.0)
    return ml.vote_links(A, B, seed, maps=30, size=8, passes=100)

X, y, child = ml.load("autocorr")
Ztr = X[:400]; Zte = X[400:]; Ztr = (Ztr - Ztr.mean(0)) / Ztr.std(0); Zte = (Zte - Ztr.mean(0))/Ztr.std(0)
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time()-t0,1), "groups", len(set(gtr)), len(set(gte)))
print("acc", ml.hits(np.array(gtr), np.array(gte), y[:400], y[400:]))
```

```
script: scripts/step01.py
exit code: 0   time: 2.26 s
--- stdout ---
time 2.2 groups 7 7
acc [ True  True  True  True  True  True  True False False False  True  True
  True  True  True False False  True  True  True  True  True  True  True
 False  True  True False  True  True  True  True]

```

## score rank-to-normal transform with clip 2.0 instead of quantile clip 2.5, same 30-map vote_links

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


def _ranknormal(Ztr, Zte, clip):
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
    Ztr, Zte = _ranknormal(Ztr, Zte, 2.0)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8993, best so far 0.9009 on the same seeds: -0.0016 (standard error 0.0016; children better / worse: 13 / 16)
  rqa       0.6458  (-0.0081)
  autocorr  0.9016  (+0.0023)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9722  (-0.0012)
time 26.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed rank-to-normal pipeline: each training column converted to normalized ranks r_i=(rank_i+0.5)/N mapped through the inverse normal CDF (bisection, scipy-free), test rows placed at their rank positions, clipped to ±2.0, then the unchanged 30-map vote_links. Scored on all five feature sets: mean 0.8993 vs current best 0.9009 (-0.0016, one standard error; children better/worse 13/16). This is no improvement — a tie or a hair worse, with a small drop on rqa (-0.0081). Most likely reason: the "new" transform is mathematically the same rank-to-normal mapping the current best method (_qnorm) already performs; the only real change is a tighter clip (2.0 instead of 2.5), which slightly truncates the informative tail of heavy-tailed features rather than smoothing them. Guess: the quantile-table/rank-normal mapping already captures the tail-suppression benefit, so further clipping gains nothing.
