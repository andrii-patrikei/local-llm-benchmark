# Quantile-normalize features across children

Before the ±3 clip, quantile-normalize each feature column across the training rows. For each of the 27 columns, compute the ranks of all 432 values. Map each rank r to the corresponding quantile of a standard normal distribution using the inverse normal CDF: z = Φ^(-1)((r + 0.5) / N). Then clip at ±2.5 sd. For test rows, assign each feature to the nearest training quantile bucket. This replaces the raw heavy-tailed values with a Gaussian-shaped distribution per column, preserving ordering but removing extreme magnitudes.

Why: The current ±3 clip is a blunt instrument: values beyond 3 sd are flattened to the same constant, losing ordering among outliers. Quantile normalization preserves the full ranking of all 432 values per feature while making the distribution approximately Gaussian, which is better suited to Manhattan distances in the map training. Unlike the failed rank-transform (which mapped to uniform), the Gaussian quantile mapping preserves tail discrimination.

## run_python Test quantile-normalized vote_links on autocorr, seed 1: timing, determinism, group count, accuracy

```python
import time
import numpy as np
import movement_lab as ml

_A = [-3.969683028665242e+01, 2.209460984245205e+02, -2.759285104469687e+02,
      1.383577518670781e+02, -3.066479806614716e+01, 2.506628238847873e+00]
_B = [-5.447192701275938e+01, 1.615858368580409e+02, -1.556989798598866e+02,
      6.680131188771972e+01, -1.328068155288572e+01]
_C = [-7.784894002459106e-03, -3.223964580411365e-01, -2.400758590596819e+00,
      -2.549732539343734e+00, 4.374664141464968e+00, 2.938163975229935e+00]
_D = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
      3.754408661907416e+00]

def _norminv(p):
    """Acklam's inverse normal CDF approximation, vectorized (no scipy)."""
    p = np.asarray(p, dtype=float)
    x = np.empty_like(p)
    pl, ph = 0.02425, 1.0 - 0.02425
    lo = p < pl
    hi = p > ph
    mid = ~(lo | hi)
    q = p[mid] - 0.5
    r = q * q
    num = (((((_A[0]*r+_A[1])*r+_A[2])*r+_A[3])*r+_A[4])*r+_A[5])*q
    den = ((((_B[0]*r+_B[1])*r+_B[2])*r+_B[3])*r+_B[4])*r + 1.0
    x[mid] = num / den
    if lo.any():
        q = np.sqrt(-2.0*np.log(p[lo]))
        num = (((((_C[0]*q+_C[1])*q+_C[2])*q+_C[3])*q+_C[4])*q+_C[5])
        den = (((_D[0]*q+_D[1])*q+_D[2])*q+_D[3])*q + 1.0
        x[lo] = num / den
    if hi.any():
        q = np.sqrt(-2.0*np.log(1.0-p[hi]))
        num = (((((_C[0]*q+_C[1])*q+_C[2])*q+_C[3])*q+_C[4])*q+_C[5])
        den = (((_D[0]*q+_D[1])*q+_D[2])*q+_D[3])*q + 1.0
        x[hi] = -num / den
    return x

def _qnorm(Ztr, Zte, clip=2.5):
    N, d = Ztr.shape
    Qtr = np.empty_like(Ztr, dtype=float)
    Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = _norminv((ranks + 0.5) / N)
        pos = np.searchsorted(col[order], Zte[:, j])
        pos = np.clip(pos, 0, N - 1)
        Qte[:, j] = _norminv((pos + 0.5) / N)
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte)
    return ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

# sanity check on one set / one seed
X, y, child = ml.load("autocorr")
f = ml.folds(child, 1, k=9)
te_idx = np.array(f[0])
tr_idx = np.setdiff1d(np.arange(len(y)), te_idx)
Ztr, Zte = ml.standardize(X[tr_idx], X[te_idx])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
gtr2, gte2 = cluster(Ztr, Zte, 1)
print("time %.1f s" % (time.time()-t0))
print("groups tr", len(set(gtr.tolist())), "groups te", len(set(gte.tolist())))
print("deterministic:", np.array_equal(gtr, gtr2) and np.array_equal(gte, gte2))
print("norminv check:", _norminv(np.array([0.5, 0.975, 0.001, 0.999])).round(3))
res = ml.score(cluster, sets=("autocorr",), seeds=(1,))
print(res)
```

```
script: scripts/step01.py
exit code: 0   time: 14.27 s
--- stdout ---
time 4.1 s
groups tr 7 groups te 7
deterministic: True
norminv check: [ 0.     1.958 -3.09   3.09 ]
{'autocorr': 0.9027777777777778, 'mean': 0.9027777777777778}

```

## score Quantile-normalize each feature column to Gaussian ranks (test rows via nearest training bucket, clip ±2.5) before vote_links(30 maps, size 8)

```python
import numpy as np
from movement_lab import vote_links

_A = [-3.969683028665242e+01, 2.209460984245205e+02, -2.759285104469687e+02,
      1.383577518670781e+02, -3.066479806614716e+01, 2.506628238847873e+00]
_B = [-5.447192701275938e+01, 1.615858368580409e+02, -1.556989798598866e+02,
      6.680131188771972e+01, -1.328068155288572e+01]
_C = [-7.784894002459106e-03, -3.223964580411365e-01, -2.400758590596819e+00,
      -2.549732539343734e+00, 4.374664141464968e+00, 2.938163975229935e+00]
_D = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
      3.754408661907416e+00]


def _norminv(p):
    """Acklam's inverse normal CDF approximation, vectorized (no scipy)."""
    p = np.asarray(p, dtype=float)
    x = np.empty_like(p)
    pl, ph = 0.02425, 1.0 - 0.02425
    lo = p < pl
    hi = p > ph
    mid = ~(lo | hi)
    q = p[mid] - 0.5
    r = q * q
    num = (((((_A[0]*r+_A[1])*r+_A[2])*r+_A[3])*r+_A[4])*r+_A[5])*q
    den = ((((_B[0]*r+_B[1])*r+_B[2])*r+_B[3])*r+_B[4])*r + 1.0
    x[mid] = num / den
    if lo.any():
        q = np.sqrt(-2.0*np.log(p[lo]))
        num = (((((_C[0]*q+_C[1])*q+_C[2])*q+_C[3])*q+_C[4])*q+_C[5])
        den = (((_D[0]*q+_D[1])*q+_D[2])*q+_D[3])*q + 1.0
        x[lo] = num / den
    if hi.any():
        q = np.sqrt(-2.0*np.log(1.0-p[hi]))
        num = (((((_C[0]*q+_C[1])*q+_C[2])*q+_C[3])*q+_C[4])*q+_C[5])
        den = (((_D[0]*q+_D[1])*q+_D[2])*q+_D[3])*q + 1.0
        x[hi] = -num / den
    return x


def _qnorm(Ztr, Zte, clip=2.5):
    N, d = Ztr.shape
    Qtr = np.empty_like(Ztr, dtype=float)
    Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = _norminv((ranks + 0.5) / N)
        pos = np.searchsorted(col[order], Zte[:, j])
        pos = np.clip(pos, 0, N - 1)
        Qte[:, j] = _norminv((pos + 0.5) / N)
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
It failed after 0.0 s:
refused: the file carries a table of numbers or a long text. A method must work out everything from Ztr.
Score calls left: 2.
```

## run_python Verify table-free quantile normalization gives same result as Acklam version

```python
import math
import time
import numpy as np
import movement_lab as ml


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
    return ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)


X, y, child = ml.load("autocorr")
f = ml.folds(child, 1, k=9)
te_idx = np.array(f[0])
tr_idx = np.setdiff1d(np.arange(len(y)), te_idx)
Ztr, Zte = ml.standardize(X[tr_idx], X[te_idx])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time %.1f s" % (time.time() - t0))
print("groups:", len(set(gtr.tolist())), len(set(gte.tolist())))
tab = _quantile_table(432)
print("table ends:", tab[0].round(2), tab[-1].round(2), "monotone:", bool(np.all(np.diff(tab) > 0)))
res = ml.score(cluster, sets=("autocorr",), seeds=(1,))
print(res)
```

```
script: scripts/step02.py
exit code: 0   time: 12.16 s
--- stdout ---
time 2.1 s
groups: 7 7
table ends: -3.05 3.05 monotone: True
{'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}

```

## score Quantile-normalize columns to Gaussian ranks (test via nearest training bucket, clip 2.5) before vote_links(30, 8, 100); table computed from erf, no literal number tables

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
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.9009, best so far 0.8944 on the same seeds: +0.0065 (standard error 0.0026; children better / worse: 27 / 14)
  rqa       0.6539  (+0.0162)
  autocorr  0.8993  (-0.0069)
  spectr    0.9896  (+0.0081)
  mix       0.9884  (+0.0104)
  tsfresh   0.9734  (+0.0046)
time 27.0 s. Score calls left: 1.
```

## finish 

```
Done.
```

## Summary

Built: quantile normalization of the 27 feature columns before the vote_links map method (30 maps, size 8, 100 passes). Each training column's 432 values are ranked and mapped to standard-normal quantiles Φ⁻¹((r+0.5)/N) (computed from math.erf by bisection, no literal number tables after the scorer refused the Acklam coefficient arrays); test values are snapped to the nearest training rank bucket via searchsorted; result clipped at ±2.5. Everything is derived from Ztr, deterministic, per-row for test rows.

Scores: mean accuracy 0.9009 vs current best 0.8944 on the same seeds (+0.0065, SE 0.0026, children better/worse 27/14). Gains on 4 of 5 sets — rqa +0.0162 (biggest), mix +0.0104, spectr +0.0081, tsfresh +0.0046 — and a slight loss on autocorr (-0.0069).

Likely reason: the heavy-tailed raw features made Manhattan distances on the hexagonal map dominated by a few extreme coordinates; Gaussian quantile mapping keeps the full ordering (unlike the flat ±3 clip and unlike the failed uniform rank transform) while bounding every coordinate, so map training and node voting are driven by the typical movement structure rather than outliers. The autocorr dip is probably because autocorrelation features are already near-Gaussian, so the transform only adds rank noise / tie flips (guess — not tested per feature).
