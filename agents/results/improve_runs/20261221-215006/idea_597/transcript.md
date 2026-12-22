# Increase quantile clip to 3.0

Replace _qnorm(Ztr, Zte, 2.5) with _qnorm(Ztr, Zte, 3.0) in the cluster function. Keep everything else identical: 30 maps, size 8, 100 passes, vote_links.

Why: The current clip at 2.5 truncates the top and bottom ~0.6% of each column's quantile scores, discarding genuine extreme values that may distinguish tasks with unusual movement patterns. A clip at 3.0 retains nearly the full quantile range (the table only reaches ~±3.2 for N=432), preserving tail information that helps the maps place boundary segments correctly.

## run_python Check quantile table range and clip effect

```python
import numpy as np, time
from movement_lab import load, standardize, score, SETS

# quick sanity: check quantile table range for N=432
import math
exec(open('best.py').read().replace('def cluster', 'def _old_cluster'))
# recompute table
tab = _quantile_table(432)
print('table min/max:', tab.min(), tab.max())
print('clip 2.5 affects rank below/above:', np.searchsorted(tab, -2.5), np.searchsorted(tab, 2.5), 'of', len(tab))
```

```
script: scripts/step01.py
exit code: 0   time: 0.07 s
--- stdout ---
table min/max: -3.0465532394498425 3.0465532394498
clip 2.5 affects rank below/above: 3 429 of 432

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

## run_python Run modified clip 3.0 on autocorr, one seed

```python
import numpy as np, time
from movement_lab import load, standardize

exec(open('best.py').read())

def cluster_new(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 3.0)
    from movement_lab import vote_links
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, child = load('autocorr')
Z = standardize(X, X)
rng = np.random.RandomState(1)
idx = rng.permutation(len(X))
tr, te = idx[:300], idx[300:]
t0 = time.time()
gtr, gte = cluster_new(Z[tr], Z[te], 1)
print('time', round(time.time()-t0,1), 'groups tr:', len(set(gtr)), 'groups te:', len(set(gte)))
```

```
script: scripts/step02.py
exit code: 1   time: 0.09 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_597/scripts/step02.py", line 17, in <module>
    gtr, gte = cluster_new(Z[tr], Z[te], 1)
                           ~^^^^
TypeError: only integer scalar arrays can be converted to a scalar index

```

## run_python Run modified clip 3.0 on autocorr, one seed (fixed)

```python
import numpy as np, time
from movement_lab import load, standardize

exec(open('best.py').read())
from movement_lab import vote_links

def cluster_new(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 3.0)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, child = load('autocorr')
Za, _ = standardize(X, X)
rng = np.random.RandomState(1)
idx = rng.permutation(len(X))
tr, te = idx[:300], idx[300:]
t0 = time.time()
gtr, gte = cluster_new(Za[tr], Za[te], 1)
print('time', round(time.time()-t0,1), 'groups tr:', len(set(gtr)), 'groups te:', len(set(gte)))
```

```
script: scripts/step03.py
exit code: 0   time: 1.75 s
--- stdout ---
time 1.7 groups tr: 7 groups te: 7

```

## score Quantile clip raised from 2.5 to 3.0; everything else identical to best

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

Built: the current best method (quantile-normalized vote_links, 30 maps of size 8, 100 passes) with the single change of raising the quantile clip from 2.5 to 3.0. Score: mean 0.8998 vs best 0.9009 on the same seeds (difference -0.0012, se 0.0012; 8 children better / 13 worse), with autocorr/mix/tsfresh unchanged and rqa/spectr marginally lower — no meaningful improvement. Most likely reason: the quantile table for N=432 only spans ±3.05, so clip 2.5 truncates only ranks 0–2 and clip 3.0 only rank 0 per column; the two extra retained values per column (0.5% of data) barely change the map training or link votes. The clip is not a sensitive hyperparameter in this range — the conclusion is that tail truncation at 2.5 already removes nearly all extreme values that could affect the grouping, so raising it to 3.0 is a no-op within seed noise.
