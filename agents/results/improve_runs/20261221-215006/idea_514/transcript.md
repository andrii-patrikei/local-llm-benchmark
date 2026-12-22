# Add inter-quantile-range spread as feature weight

After quantile normalization and clipping at ±2.5, compute for each of the 27 features the interquartile range (IQR = Q3 - Q1 of the training rows after clipping). Normalize each IQR to sum to 27. Multiply each feature column by its normalized IQR before training maps. This upweights features with wide spread (more discriminative) and downweights near-constant features.

Why: The 27 features likely vary widely in discriminative power across tasks. Scaling by IQR lets the Manhattan distance in map training focus on features that actually vary across children, rather than treating all 27 equally. This is a principled unsupervised feature weighting that complements the existing quantile normalization.

## run_python list working folder

```python
import os
for f in os.listdir('.'):
    print(f)
```

```
script: scripts/step01.py
exit code: 0   time: 0.03 s
--- stdout ---
scripts
som_core.py
libsom_core.so
movement_lab.py
movement_dev.npz
tmp
transcript.md
best.py

```

## read_file best.py

```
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

## run_python test IQR-weighted cluster on two sets, one seed

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import vote_links
exec(open('best.py').read())

def cluster_iqr(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    q1 = np.quantile(Ztr, 0.25, axis=0)
    q3 = np.quantile(Ztr, 0.75, axis=0)
    iqr = q3 - q1
    w = iqr / iqr.sum() * Ztr.shape[1]
    w = np.maximum(w, 1e-6)
    return vote_links(Ztr * w, Zte * w, seed, maps=30, size=8, passes=100)

for s in ("rqa", "autocorr"):
    X, y, child = ml.load(s)
    folds = ml.folds(child, 1)
    t0 = time.time()
    gtr, gte = cluster_iqr(X[:len(X)//2], X[len(X)//2:], 1)
    print(s, "time", round(time.time()-t0,1), "groups", sorted(set(gtr)), "acc", ml.hits(gtr, gte, y[:len(y)//2], y[len(y)//2:]))
```

```
script: scripts/step02.py
exit code: 0   time: 2.61 s
--- stdout ---
rqa time 1.3 groups [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)] acc [ True  True  True False  True False False False  True  True  True False
  True  True False  True  True False False False False  True False False
  True  True  True  True  True  True False False  True  True False  True
  True  True False False  True  True  True  True  True  True False False
  True  True  True  True  True  True False  True  True False  True  True
  True  True False False  True  True False False  True  True False  True
  True False  True False  True  True False False  True False False  True
  True False False False  True  True  True False  True False False False
  True  True False False  True False False  True False False  True  True
  True  True False False  True  True  True False  True False False False
  True  True  True  True  True  True False  True  True  True  True False
  True  True False False  True  True False  True  True  True False  True
  True  True  True False  True  True False False  True  True False False
  True False False False False False  True  True  True  True False False
 False False False False  True  True False False  True False False  True
  True False False False  True  True False  True  True  True False False
 False False  True  True  True  True False False False False False False
  True  True False False False False False False  True  True False  True]
autocorr time 1.3 groups [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)] acc [ True  True  True  True  True False  True  True  True  True  True  True
  True False  True  True  True  True False  True  True False False False
  True  True  True  True  True False  True  True  True  True  True  True
  True False  True  True  True  True  True  True  True False  True  True
  True  True  True  True  True False  True  True  True  True  True  True
  True False  True  True  True  True  True  True  True False  True  True
  True  True  True  True  True False  True  True  True  True  True  True
  True False  True False  True  True  True  True  True False  True  True
  True  True  True False  True False  True  True False  True  True  True
  True False  True  True  True  True  True  True  True False  True  True
  True  True  True  True  True False  True False  True  True False  True
  True False  True  True False  True  True  True  True False  True  True
  True  True  True  True  True False  True  True  True False  True  True
  True False  True False False False  True  True False False  True False
 False False False  True  True False  True False False  True False  True
  True False  True False  True  True  True  True  True False  True  True
 False False  True  True  True False  True False False  True  True  True
  True False  True  True False  True  True  True  True False  True  True]

```

## run_python compare baseline vs IQR weighting on two sets, three seeds

```python
import numpy as np, time
import movement_lab as ml
exec(open('best.py').read())

def cluster_iqr(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    iqr = np.quantile(Ztr,0.75,axis=0) - np.quantile(Ztr,0.25,axis=0)
    w = np.maximum(iqr/iqr.sum()*Ztr.shape[1], 1e-6)
    return ml.vote_links(Ztr*w, Zte*w, seed, maps=30, size=8, passes=100)

r_best = ml.score(cluster, sets=("rqa","autocorr"), seeds=(1,2,3))
t0=time.time()
r_iqr = ml.score(cluster_iqr, sets=("rqa","autocorr"), seeds=(1,2,3))
print("best :", r_best)
print("iqr  :", r_iqr, "time", round(time.time()-t0,1))
```

```
script: scripts/step03.py
exit code: 0   time: 107.63 s
--- stdout ---
best : {'rqa': 0.654320987654321, 'autocorr': 0.8996913580246914, 'mean': 0.7770061728395061}
iqr  : {'rqa': 0.654320987654321, 'autocorr': 0.8996913580246914, 'mean': 0.7770061728395061} time 53.7

```

## run_python IQR weights from raw features, applied after qnorm

```python
import numpy as np, time
import movement_lab as ml
exec(open('best.py').read())

def cluster_iqr_raw(Ztr, Zte, seed):
    iqr_raw = np.quantile(Ztr,0.75,axis=0) - np.quantile(Ztr,0.25,axis=0)
    w = np.maximum(iqr_raw/iqr_raw.sum()*Ztr.shape[1], 1e-6)
    print("weights: min %.2f max %.2f sd %.2f" % (w.min(), w.max(), w.std()))
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    return ml.vote_links(Qtr*w, Qte*w, seed, maps=30, size=8, passes=100)

t0=time.time()
r = ml.score(cluster_iqr_raw, sets=("rqa","autocorr"), seeds=(1,2,3))
print("iqr_raw:", r, "time", round(time.time()-t0,1))
```

```
script: scripts/step04.py
exit code: 0   time: 51.88 s
--- stdout ---
weights: min 0.34 max 1.89 sd 0.38
weights: min 0.40 max 1.81 sd 0.35
weights: min 0.35 max 1.87 sd 0.37
weights: min 0.33 max 1.89 sd 0.39
weights: min 0.34 max 1.88 sd 0.38
weights: min 0.34 max 1.88 sd 0.37
weights: min 0.33 max 1.91 sd 0.39
weights: min 0.35 max 1.84 sd 0.37
weights: min 0.36 max 1.85 sd 0.37
weights: min 0.35 max 1.87 sd 0.37
weights: min 0.36 max 1.85 sd 0.37
weights: min 0.34 max 1.88 sd 0.38
weights: min 0.33 max 1.90 sd 0.39
weights: min 0.35 max 1.87 sd 0.37
weights: min 0.35 max 1.21 sd 0.18
weights: min 0.35 max 1.19 sd 0.17
weights: min 0.35 max 1.19 sd 0.18
weights: min 0.43 max 1.17 sd 0.16
weights: min 0.47 max 1.18 sd 0.16
weights: min 0.35 max 1.18 sd 0.17
weights: min 0.35 max 1.21 sd 0.17
weights: min 0.35 max 1.19 sd 0.18
weights: min 0.44 max 1.19 sd 0.17
weights: min 0.35 max 1.18 sd 0.18
weights: min 0.48 max 1.20 sd 0.16
weights: min 0.34 max 1.19 sd 0.17
weights: min 0.35 max 1.19 sd 0.18
weights: min 0.35 max 1.87 sd 0.37
weights: min 0.39 max 1.81 sd 0.36
weights: min 0.35 max 1.85 sd 0.37
weights: min 0.33 max 1.88 sd 0.39
weights: min 0.34 max 1.89 sd 0.38
weights: min 0.49 max 1.72 sd 0.31
weights: min 0.34 max 1.89 sd 0.39
weights: min 0.34 max 1.86 sd 0.37
weights: min 0.33 max 1.88 sd 0.39
weights: min 0.34 max 1.84 sd 0.38
weights: min 0.36 max 1.85 sd 0.37
weights: min 0.42 max 1.78 sd 0.35
weights: min 0.34 max 1.88 sd 0.38
weights: min 0.34 max 1.21 sd 0.18
weights: min 0.50 max 1.18 sd 0.15
weights: min 0.35 max 1.21 sd 0.18
weights: min 0.34 max 1.20 sd 0.18
weights: min 0.35 max 1.18 sd 0.17
weights: min 0.35 max 1.20 sd 0.17
weights: min 0.35 max 1.19 sd 0.18
weights: min 0.36 max 1.20 sd 0.18
weights: min 0.35 max 1.19 sd 0.18
weights: min 0.35 max 1.19 sd 0.18
weights: min 0.35 max 1.19 sd 0.17
weights: min 0.35 max 1.17 sd 0.18
weights: min 0.42 max 1.20 sd 0.17
weights: min 0.35 max 1.20 sd 0.18
iqr_raw: {'rqa': 0.6851851851851852, 'autocorr': 0.8973765432098766, 'mean': 0.7912808641975309} time 51.8

```

## score IQR feature weights from raw spread, applied after qnorm, vote_links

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
    iqr_raw = np.quantile(Ztr, 0.75, axis=0) - np.quantile(Ztr, 0.25, axis=0)
    w = np.maximum(iqr_raw / iqr_raw.sum() * Ztr.shape[1], 1e-6)
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Qtr * w, Qte * w, seed, maps=30, size=8, passes=100)
```

```
mean 0.8981, best so far 0.9009 on the same seeds: -0.0028 (standard error 0.0025; children better / worse: 16 / 18)
  rqa       0.6829  (+0.0289)
  autocorr  0.8947  (-0.0046)
  spectr    0.9838  (-0.0058)
  mix       0.9757  (-0.0127)
  tsfresh   0.9537  (-0.0197)
time 28.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built IQR-based feature weighting on top of the best method (quantile-normalized vote_links). The literal idea (IQR computed after quantile normalization/clipping) is provably a no-op: rank normalization gives every column the same quantiles, so all IQR weights are equal — verified by identical scores. The corrected variant computes IQR from the raw standardized features and multiplies the quantile-normalized columns by those weights before map training. Scorer: mean 0.8981 vs best 0.9009 (−0.0028, within noise). rqa improved (+0.029) but spectr/mix/tsfresh degraded (−0.006/−0.013/−0.020). Reason: after standardization the raw IQR reflects tail shape, not discriminative power, so heavy-tailed informative features are downweighted. Idea rejected; not rescued further.
