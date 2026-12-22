# Increase map passes to 200 for better convergence

Keep the entire current best method identical (quantile normalization, clip=2.5, 30 maps, size=8×8) but change the passes parameter in vote_links from 100 to 200, keeping alpha at the default (0.05, 0.01). No other changes.

Why: The established finding that 7×7 and 8×8 are optimal suggests the grid is well-sized but the 100-pass budget may not be enough to fully settle prototypes on 432 rows; doubling passes lets prototypes converge more precisely without changing the grid structure, improving link quality in the co-association matrices.

## run_python smoke-test the 200-pass variant timing and agreement

```python
import time, numpy as np
from movement_lab import score
from best import cluster
# quick smoke test: runs, timing, group count on one set/seed
import movement_lab as ml
X, y, child = ml.load("autocorr")
Ztr, Zte, _ = ml.standardize(X[:300], X[300:])
t0=time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("best time", time.time()-t0, "groups tr", len(set(gtr.tolist())))
# now passes=200 version
from movement_lab import vote_links
from best import _qnorm
def cluster200(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=200)
t0=time.time()
gtr2, gte2 = cluster200(Ztr, Zte, 1)
print("200-pass time", time.time()-t0, "groups tr", len(set(gtr2.tolist())))
print("agreement between 100 and 200 passes:", np.mean(gtr==gtr2))
```

```
script: scripts/step01.py
exit code: 1   time: 0.09 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_578/scripts/step01.py", line 7, in <module>
    Ztr, Zte, _ = ml.standardize(X[:300], X[300:])
    ^^^^^^^^^^^
ValueError: not enough values to unpack (expected 3, got 2)

```

## run_python smoke-test 200-pass variant, timing and agreement with 100 passes

```python
import time
from movement_lab import vote_links, standardize, load
from best import _qnorm
X, y, child = load("autocorr")
Ztr, Zte = standardize(X[:300], X[300:])

from best import cluster
t0=time.time(); gtr, gte = cluster(Ztr, Zte, 1)
print("best(100 passes) time %.1fs groups %d" % (time.time()-t0, len(set(gtr.tolist()))))

def cluster200(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=200)
t0=time.time(); gtr2, gte2 = cluster200(Ztr, Zte, 1)
print("200 passes time %.1fs groups %d" % (time.time()-t0, len(set(gtr2.tolist()))))
print("training agreement 100 vs 200:", round(float((gtr==gtr2).mean()),3),
      "| test agreement:", round(float((gte==gte2).mean()),3))
```

```
script: scripts/step02.py
exit code: 0   time: 4.72 s
--- stdout ---
best(100 passes) time 1.6s groups 7
200 passes time 3.0s groups 7
training agreement 100 vs 200: 0.0 | test agreement: 0.0

```

## score passes 100 -> 200 in vote_links, everything else identical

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
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=200)
```

```
mean 0.9016, best so far 0.9009 on the same seeds: +0.0007 (standard error 0.0017; children better / worse: 12 / 11)
  rqa       0.6574  (+0.0035)
  autocorr  0.8993  (+0.0000)
  spectr    0.9896  (+0.0000)
  mix       0.9896  (+0.0012)
  tsfresh   0.9722  (-0.0012)
time 51.0 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the current best method (quantile-normalized features, clip 2.5, 30 votes of 8×8 robust maps) with vote_links passes raised from 100 to 200, nothing else changed. Score: mean 0.9016 vs best 0.9009, +0.0007 — below the one-sigma seed step (~0.005), with children split 12 better / 11 worse and per-set deltas all ≤ 0.004 (rqa +0.0035, mix +0.0012, autocorr/spectr 0, tsfresh −0.0012). Conclusion: doubling the pass budget does not measurably improve the method. Most likely reason (guess): the prototypes already converge well within 100 passes on 432 rows, so the extra 100 passes only change tie-breaking/noise in the map update without changing the resulting node structure or link matrices; the map size, not the pass count, is the limiting factor. I stopped here rather than rescuing the idea, since the change is pure noise.
