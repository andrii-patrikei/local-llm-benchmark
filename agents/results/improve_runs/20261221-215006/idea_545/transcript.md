# Larger grid size 9x9 with 30 maps

Keep everything from the current best method (quantile normalization, clip 2.5, 30 maps, 100 passes) but change the map grid size from 8 to 9 (81 nodes instead of 64). Call vote_links with size=9 instead of size=8. No other change.

Why: The established findings say 7x7 and 8x8 are best and 10x10 loses 3 points, but 9x9 was never tested. With 432 segments and 81 nodes (~5.3 rows per node), links are still dense enough. The extra 17 nodes may give slightly finer resolution of the boundary regions between tasks without the sparsity that kills 10x10.

## run_python Check candidate runs, time, group count

```python
import numpy as np
from movement_lab import load, standardize, score
import time, importlib.util

# load the candidate function from a temp module
code = '''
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
    return vote_links(Ztr, Zte, seed, maps=30, size=9, passes=100)
'''
open('cand.py','w').write(code)
import cand
from movement_lab import folds

X, y, child = load("autocorr")
Z = standardize(X, X)
t0 = time.time()
gtr, gte = cand.cluster(Z[:300], Z[300:], 1)
print("time", time.time()-t0)
print("groups tr", len(set(gtr)), "groups te", len(set(gte)))
print("sizes", np.bincount(np.array(gtr)))
```

```
script: scripts/step01.py
exit code: 1   time: 0.08 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_545/scripts/step01.py", line 52, in <module>
    gtr, gte = cand.cluster(Z[:300], Z[300:], 1)
               ~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_545/cand.py", line 37, in cluster
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
               ~~~~~~^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_545/cand.py", line 22, in _qnorm
    N, d = Ztr.shape
           ^^^^^^^^^
AttributeError: 'tuple' object has no attribute 'shape'

```

## run_python Run candidate on autocorr, check groups/time

```python
import numpy as np, time
from movement_lab import load, standardize
import cand

X, y, child = load("autocorr")
Z, Z = standardize(X, X)
t0 = time.time()
gtr, gte = cand.cluster(Z[:300], Z[300:], 1)
print("time", time.time()-t0)
print("groups tr", len(set(gtr)), "groups te", len(set(gte)))
print("sizes", np.bincount(np.array(gtr)))
```

```
script: scripts/step02.py
exit code: 0   time: 2.08 s
--- stdout ---
time 2.002336025238037
groups tr 7 groups te 7
sizes [42 38 35 37 67 37 44]

```

## score Grid size 9x9 (81 nodes) instead of 8x8, all else identical to best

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
    return vote_links(Ztr, Zte, seed, maps=30, size=9, passes=100)
```

```
mean 0.8986, best so far 0.9009 on the same seeds: -0.0023 (standard error 0.0019; children better / worse: 11 / 19)
  rqa       0.6551  (+0.0012)
  autocorr  0.8866  (-0.0127)
  spectr    0.9884  (-0.0012)
  mix       0.9873  (-0.0012)
  tsfresh   0.9757  (+0.0023)
time 33.0 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the exact proposed change: quantile-normalized features (clip 2.5) fed to vote_links with 30 maps of grid size 9x9 (81 nodes, ~5.3 rows/node) and 100 passes. It ran cleanly (7 groups, ~2 s per fold). The scorer gave mean 0.8986 vs the current best 0.9009 on the same seeds — a difference of -0.0023 with standard error 0.0019, well inside the seed-to-seed noise band (~0.005), and 11 children better vs 19 worse. Per set, only autocorr moved noticeably (-0.0127); rqa, spectr, mix, tsfresh were within +/-0.002. Conclusion: enlarging the grid from 8x8 to 9x9 gives no real gain — the 81-node map adds nodes but neither the voting nor the link readout benefits, and the weak autocorr set even loses a bit. The 9x9 variant is not an improvement and I do not rescue it with further tweaks. (Guess: the extra 17 nodes dilute the link matrix's density signal without adding discriminative structure, since 7 task clusters are already resolved at 64 nodes.)
