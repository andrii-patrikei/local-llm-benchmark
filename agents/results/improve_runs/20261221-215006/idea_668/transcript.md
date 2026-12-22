# Cosine distance instead of Manhattan

After _qnorm(Ztr, Zte, 2.5), unit-normalize every row of Ztr and Zte (divide each row by its L2 norm). Then call vote_links on these unit-normalized rows instead of raw quantile-normalized rows. The map training and link building remain identical (30 maps, size 8, 100 passes). Manhattan distance on unit-normalized vectors is equivalent to a scaled Euclidean that emphasizes direction rather than magnitude.

Why: Manhattan distance on heavy-tailed quantile-normalized features still has magnitude differences across rows (some rows have uniformly larger feature values due to child physiology). Unit-normalizing removes this magnitude component, so links form based on movement pattern shape rather than overall scale.

## run_python inspect data and vote_links signature

```python
import numpy as np
from movement_lab import load
X, y, child = load("autocorr")
print(X.shape, y.min(), y.max())
import inspect
from movement_lab import vote_links
print(inspect.signature(vote_links))
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
(432, 27) 1 7
(Ztr, Zte, seed, maps=10, size=5, passes=200)

```

## run_python test cosine version runs quickly and yields <=7 groups

```python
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

def _unit(Z):
    n = np.linalg.norm(Z, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return Z / n

import time
Ztr, Zte = _qnorm(*__import__('movement_lab').load('autocorr')[0:2][0:1] and (0,0), 2.5) if False else (None,None)

X, y, child = load("autocorr")
from movement_lab import folds
t0 = time.time()
Ztr, Zte = _qnorm(X, X, 2.5)
Ztr = _unit(Ztr); Zte = _unit(Zte)
gtr, gte = vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100)
print("time", time.time()-t0, "groups", sorted(set(gtr.tolist())+set(gte.tolist())))
```

```
script: scripts/step02.py
exit code: 1   time: 0.08 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_668/scripts/step02.py", line 43, in <module>
    X, y, child = load("autocorr")
                  ^^^^
NameError: name 'load' is not defined. Did you mean: 'float'?

```

## run_python run cosine version once on autocorr

```python
import math, time
import numpy as np
from movement_lab import vote_links, load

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

def _unit(Z):
    n = np.linalg.norm(Z, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return Z / n

X, y, child = load("autocorr")
t0 = time.time()
Ztr, Zte = _qnorm(X, X, 2.5)
Ztr = _unit(Ztr); Zte = _unit(Zte)
gtr, gte = vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100)
print("time", round(time.time()-t0,1), "groups", sorted(set(gtr.tolist())+set(gte.tolist())))
```

```
script: scripts/step03.py
exit code: 1   time: 2.41 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_668/scripts/step03.py", line 45, in <module>
    print("time", round(time.time()-t0,1), "groups", sorted(set(gtr.tolist())+set(gte.tolist())))
                                                            ~~~~~~~~~~~~~~~~~^~~~~~~~~~~~~~~~~~
TypeError: unsupported operand type(s) for +: 'set' and 'set'

```

## score cosine: unit-normalize rows after qnorm before vote_links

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


def _unit(Z):
    n = np.linalg.norm(Z, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return Z / n


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    Ztr = _unit(Ztr)
    Zte = _unit(Zte)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8671, best so far 0.9009 on the same seeds: -0.0338 (standard error 0.0053; children better / worse: 7 / 45)
  rqa       0.6574  (+0.0035)
  autocorr  0.7824  (-0.1169)
  spectr    0.9757  (-0.0139)
  mix       0.9479  (-0.0405)
  tsfresh   0.9722  (-0.0012)
time 26.4 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the cosine variant: quantile-normalize (clip 2.5), then unit-normalize every row of Ztr and Zte (L2), then vote_links with 30 maps, size 8, 100 passes. It scored mean 0.8671 vs the best 0.9009 — clearly worse (−0.034, ~6 SE), driven mainly by autocorr (−0.117) and mix (−0.041), with rqa/spectr/tsfresh essentially unchanged. Most likely reason (guess): the quantile-transformed features are already bounded to roughly [-2.5, 2.5], so rows have fairly uniform norms; unit-normalizing then amplifies direction-only differences and amplifies noise in the small-norm rows, destroying the magnitude information the map relied on. The idea of removing per-child scale does not help here — scale appears to carry task-relevant signal rather than nuisance physiology. Not rescued; finishing.
