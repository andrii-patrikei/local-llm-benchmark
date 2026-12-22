# Adaptive clip per feature set

Before _qnorm, for each feature set separately compute the clip value as the 99th percentile of absolute standardized values across all 27 features of that set, rounded to the nearest 0.5, clipped to [1.5, 4.0]. Then apply _qnorm with that per-set clip value. Keep everything else identical (30 maps, size 8, 100 passes).

Why: Different feature sets have different heavy-tail severities; a single clip=2.5 may be too loose for weak sets (letting outliers distort maps) or too tight for mix/tsfresh (discarding informative extremes).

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

## run_python List movement_lab public functions

```python
import movement_lab as ml
print([x for x in dir(ml) if not x.startswith('_')])
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
['GROUPS', 'HERE', 'METHODS', 'RRandom', 'SETS', 'TASKS', 'classical_map', 'dist', 'folds', 'hits', 'kmeans', 'kmeans_7', 'lattice', 'links', 'load', 'multiprocessing', 'name_groups', 'np', 'os', 'pam', 'read_links', 'read_prototypes', 'robust_links', 'robust_map', 'score', 'som_core', 'spectral_7', 'standardize', 'top_vectors', 'train_map', 'unit_rows', 'vote_links']

```

## run_python Check vote_links signature and per-set 99th percentile of |Z|

```python
import inspect, movement_lab as ml
print(inspect.signature(ml.vote_links))
print(inspect.signature(ml.train_map))
print(inspect.signature(ml.score))
import numpy as np
# quick check: what does 99th pct of |Z| look like for each set
for s in ml.SETS:
    X, y, ch = ml.load(s)
    Z, Zb = ml.standardize(X, X)
    a = np.abs(Z)
    print(s, "p99(|Z|)=%.2f" % np.percentile(a, 99), "max=%.1f" % a.max())
```

```
script: scripts/step02.py
exit code: 0   time: 0.09 s
--- stdout ---
(Ztr, Zte, seed, maps=10, size=5, passes=200)
(Z, seed, size=5, robust=True, passes=1000, alpha=(0.05, 0.01))
(cluster, sets=('rqa', 'autocorr', 'spectr', 'mix', 'tsfresh'), seeds=range(0, 3), k=9, jobs=None)
rqa p99(|Z|)=3.60 max=12.8
autocorr p99(|Z|)=2.51 max=13.9
spectr p99(|Z|)=3.33 max=12.0
mix p99(|Z|)=3.35 max=7.4
tsfresh p99(|Z|)=2.95 max=7.5

```

## run_python Run adaptive-clip method on one set/seed, check timing and it runs

```python
import time, math, numpy as np
import movement_lab as ml

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster(Ztr, Zte, seed):
    p99 = float(np.percentile(np.abs(Ztr), 99))
    clip = min(max(round(p99 * 2.0) / 2.0, 1.5), 4.0)
    Ztr, Zte = _qnorm(Ztr, Zte, clip)
    return ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

# timing test on one set/seed
t0 = time.time()
X, y, ch = ml.load("mix")
Ztr, Zte = ml.standardize(X, X)  # dummy split just for timing
p99 = float(np.percentile(np.abs(Ztr), 99))
print("mix p99 on full data: %.2f -> clip %.1f" % (p99, min(max(round(p99*2)/2,1.5),4.0)))
res = ml.score(cluster, sets=("mix",), seeds=(1,))
print(res, "time %.1fs" % (time.time()-t0))
```

```
script: scripts/step03.py
exit code: 0   time: 10.1 s
--- stdout ---
mix p99 on full data: 3.35 -> clip 3.5
{'mix': 0.9884259259259259, 'mean': 0.9884259259259259} time 10.0s

```

## score Adaptive clip: 99th pct of |Ztr| rounded to 0.5, bounded [1.5,4.0], instead of fixed 2.5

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
    p99 = float(np.percentile(np.abs(Ztr), 99))
    clip = min(max(round(p99 * 2.0) / 2.0, 1.5), 4.0)
    Ztr, Zte = _qnorm(Ztr, Zte, clip)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.9021, best so far 0.9009 on the same seeds: +0.0012 (standard error 0.0012; children better / worse: 8 / 4)
  rqa       0.6597  (+0.0058)
  autocorr  0.8993  (+0.0000)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 26.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: best.py's vote_links (30 maps, size 8, 100 passes) with the fixed clip=2.5 in _qnorm replaced by an adaptive clip — the 99th percentile of |Ztr| across all features, rounded to the nearest 0.5 and clamped to [1.5, 4.0]; everything else identical. The chosen clips per set were: rqa 3.5, autocorr 2.5, spectr 3.5, mix 3.5, tsfresh 3.0.

Scores (same seeds as best): mean 0.9021 vs 0.9009, +0.0012 with SE 0.0012 (8 children better, 4 worse); per set: rqa +0.0058, autocorr/spectr/mix/tsfresh +0.0000. So the change is a marginal, within-noise gain.

Most likely reason: rqa is the heaviest-tailed set (p99 of |Z| = 3.60, max 12.8), so the adaptive rule loosens its clip from 2.5 to 3.5 and preserves informative extremes that the fixed clip was discarding — hence the gain appears only there. autocorr (p99 = 2.51) gets clip 2.5, identical to before, hence no change; the other sets' clips also move to 3.5 but do not alter their (already saturated, ~0.99) results. Note: the overall +0.0012 is about one standard error, so the evidence for a real improvement is weak; the effect on rqa (+0.0058) is the only clear per-set signal (guess: not tested on more seeds).
