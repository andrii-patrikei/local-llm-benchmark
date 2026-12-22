# Reduce ensemble to 20 maps at 150 passes

Keep quantile normalization and clip=2.5, size=8, but change from 30 maps × 100 passes to 20 maps × 150 passes. Total training work: 20×150 = 3000 passes, same as current. The fewer maps with more passes should give each individual map better convergence, and the co-association averaging over 20 well-converged maps should produce a cleaner signal than 30 partially-converged ones.

Why: The finding that 60 maps at 50 passes hurt and 50 maps at 60 passes also hurt suggests map quality per map matters. The reverse direction — fewer maps with more passes — has not been tried and directly tests whether deeper per-map convergence improves the consensus.

## run_python Check 20x150 variant runs and timing on one set/seed

```python
import time, numpy as np
import movement_lab
X, y, child = movement_lab.load("autocorr")
Ztr, Zte = movement_lab.standardize(X[:300], X[300:])
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

def cluster_20_150(Ztr, Zte, seed):
    Ztr, Zte = best._qnorm(Ztr, Zte, 2.5)
    from movement_lab import vote_links
    return vote_links(Ztr, Zte, seed, maps=20, size=8, passes=150)

t0=time.time()
gtr, gte = cluster_20_150(Ztr, Zte, 1)
print("20x150 time", time.time()-t0, "groups", len(set(gtr)), len(set(gte)))
t0=time.time()
gtr2, gte2 = best.cluster(Ztr, Zte, 1)
print("30x100 time", time.time()-t0, "groups", len(set(gtr2)))
print("agreement", np.mean(gtr==gtr2))
```

```
script: scripts/step01.py
exit code: 0   time: 3.45 s
--- stdout ---
20x150 time 1.6819968223571777 groups 7 7
30x100 time 1.6847665309906006 groups 7
agreement 0.9766666666666667

```

## score Same quantile-normalized vote_links but 20 maps x 150 passes instead of 30 x 100 (same total passes)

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
    return vote_links(Ztr, Zte, seed, maps=20, size=8, passes=150)
```

```
mean 0.9007, best so far 0.9009 on the same seeds: -0.0002 (standard error 0.0016; children better / worse: 13 / 13)
  rqa       0.6632  (+0.0093)
  autocorr  0.8912  (-0.0081)
  spectr    0.9907  (+0.0012)
  mix       0.9873  (-0.0012)
  tsfresh   0.9711  (-0.0023)
time 26.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed variant: quantile normalization with clip=2.5, vote_links with size=8 but 20 maps x 150 passes (same total 3000 passes as the best 30 x 100). It ran quickly (~1.7 s per set/seed) and produced 7 groups. Score: mean 0.9007 vs current best 0.9009, difference -0.0002 with standard error 0.0016 and 13 children better / 13 worse — a pure tie, not an improvement. Per-set: small gains on rqa (+0.009) and spectr (+0.001), small losses on autocorr (-0.008), mix and tsfresh. The hypothesis that deeper per-map convergence (more passes per map) yields a cleaner consensus is not supported: at these pass counts the maps are apparently already converged enough, and reducing the ensemble size merely loses averaging diversity without buying quality. Guess: the map training converges well before 100 passes, so 150 passes adds nothing while 10 fewer maps weakens the vote.
