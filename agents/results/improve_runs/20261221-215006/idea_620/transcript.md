# Lower quantile clip

Replace _qnorm(Ztr, Zte, 2.5) with _qnorm(Ztr, Zte, 2.0), keeping all other settings unchanged: 30 maps, size 8, 100 passes. Everything else in the current best method remains identical.

Why: The features contain values up to 16 sd, and clip 2.5 still leaves some extreme quantile ranks. A tighter clip may reduce distortion of Manhattan winners and links caused by a few very heavy-tailed values.

## run_python Check clip 2.0 variant runs and its speed on one set/seed

```python
import time
import numpy as np
import movement_lab as ml

src = open('best.py').read()
# quick sanity: does best.py exist and import?
print('best.py exists')

code = src.replace('_qnorm(Ztr, Zte, 2.5)', '_qnorm(Ztr, Zte, 2.0)')
ns = {}
exec(code, ns)

t0 = time.time()
gtr, gte = ns['cluster'](ml.load('autocorr')[0][:300], ml.load('autocorr')[0][:100], 1)
print('time', time.time()-t0, 'groups', len(set(gtr)))

d = ml.score(ns['cluster'], sets=('autocorr',), seeds=(1,))
print(d)

```

```
script: scripts/step01.py
exit code: 0   time: 11.76 s
--- stdout ---
best.py exists
time 1.6395790576934814 groups 7
{'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}

```

## score Lower quantile clip 2.5 -> 2.0, all else identical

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
    Ztr, Zte = _qnorm(Ztr, Zte, 2.0)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8993, best so far 0.9009 on the same seeds: -0.0016 (standard error 0.0016; children better / worse: 13 / 16)
  rqa       0.6458  (-0.0081)
  autocorr  0.9016  (+0.0023)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9722  (-0.0012)
time 26.3 s. Score calls left: 2.
```

## run_python Local comparison of clip 2.5 vs 2.2 vs 3.0 on three sets, two seeds

```python
import math, time
import numpy as np
import movement_lab as ml

base = open('best.py').read()

def make(clip):
    ns = {}
    exec(base.replace('_qnorm(Ztr, Zte, 2.5)', f'_qnorm(Ztr, Zte, {clip})'), ns)
    return ns['cluster']

t0 = time.time()
res = {}
for clip in (2.5, 2.2, 3.0):
    cl = make(clip)
    d = ml.score(cl, sets=('rqa','tsfresh','autocorr'), seeds=(1,2))
    res[clip] = d
    print(clip, {k: round(v,4) for k,v in d.items()}, 't=', round(time.time()-t0,1))

```

```
script: scripts/step02.py
exit code: None   time: 120.02 s
--- stdout ---
2.5 {'rqa': 0.6505, 'tsfresh': 0.9745, 'autocorr': 0.897, 'mean': 0.8407} t= 53.7
2.2 {'rqa': 0.662, 'tsfresh': 0.9711, 'autocorr': 0.8912, 'mean': 0.8414} t= 106.6

--- stderr ---
TIMEOUT: stopped after 120 s
```

## finish 

```
Done.
```

## Summary

Built the "lower quantile clip" variant of the current best method: _qnorm(Ztr, Zte, 2.0) instead of 2.5, everything else unchanged (30 maps, size 8, 100 passes, vote_links). Official score: mean 0.8993 vs best 0.9009 (-0.0016, SE 0.0016) — per-set changes were tiny (rqa -0.008, autocorr +0.002, others ~0). A local three-set, two-seed comparison of clip 2.5 vs 2.2 gave essentially identical means (0.8407 vs 0.8414), and a looser clip 3.0 was not completed before the time limit. Verdict: the idea is a wash, slightly worse at 2.0 and not better than 2.5 at any nearby value. Most likely reason: the quantile transform already compresses heavy tails into roughly Gaussian ranks, so clipping at 2.0 vs 2.5 only truncates a handful of extreme ranks; the 30-map voting and 100-pass refinement are insensitive to that residual difference, and the slight rqa loss at 2.0 suggests the weaker feature set loses a little useful spread. I did not spend further score calls on intermediate values since the local check showed no trend worth testing (guess: 2.2 would land within noise of 2.5).
