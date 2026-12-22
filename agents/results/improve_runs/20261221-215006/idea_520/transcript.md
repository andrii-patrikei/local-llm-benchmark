# Manhattan distance with per-feature absolute scaling

Before the quantile normalization, compute for each of the 27 features its mean absolute deviation (MAD = median of |x_j - median(x_j)|) across training rows. Then scale each feature column by 1/MAD_j before quantile normalization and clipping. This makes each feature contribute equally to Manhattan distances in the map training. Pass the scaled features into the same _qnorm function with clip=2.5, then run vote_links identically.

Why: Currently features with larger spread dominate Manhattan distances even after quantile normalization, because the quantile mapping preserves relative rank spacing. Equalizing by MAD ensures weak but discriminative features (e.g., some recurrence measures) get equal say in map winner selection.

## run_python Check whether MAD scaling before rank-based quantile normalization changes anything

```python
import numpy as np, time
from movement_lab import load, standardize, SETS

# check what is in the folder
import os
print(sorted(f for f in os.listdir('.') if f.endswith('.py')))

import best  # current best method
import math
from movement_lab import vote_links

# --- the new idea: MAD scaling before quantile normalization ---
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

def _mad_scale(Ztr, Zte):
    med = np.median(Ztr, axis=0)
    mad = np.median(np.abs(Ztr - med), axis=0)
    bad = ~np.isfinite(mad) | (mad <= 1e-12)
    mad[bad] = 1.0
    return Ztr / mad, Zte / mad

def cluster_new(Ztr, Zte, seed):
    Ztr, Zte = _mad_scale(Ztr, Zte)
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, child = load("autocorr")
Ztr, Zte = standardize(X[:300], X[300:])

t0 = time.time()
gtr_a, gte_a = best.cluster(Ztr, Zte, 1)
t1 = time.time()
gtr_b, gte_b = cluster_new(Ztr, Zte, 1)
t2 = time.time()

print("time best: %.1fs, new: %.1fs" % (t1-t0, t2-t1))
print("train groups identical:", np.array_equal(gtr_a, gtr_b))
print("test groups identical:", np.array_equal(gte_a, gte_b))
print("n groups:", len(set(gtr_a.tolist())), len(set(gtr_b.tolist())))

# also check whether the quantile-normalized matrices are identical
A1, A2 = _qnorm(*standardize(X[:300], X[300:]))
B1, B2 = _qnorm(*_mad_scale(*standardize(X[:300], X[300:])))
print("Qtr identical:", np.array_equal(A1, B1), "max diff:", np.abs(A1-B1).max())
```

```
script: scripts/step01.py
exit code: 1   time: 3.38 s
--- stdout ---
['best.py', 'movement_lab.py', 'som_core.py']
time best: 1.6s, new: 1.7s
train groups identical: True
test groups identical: True
n groups: 7 7

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_520/scripts/step01.py", line 70, in <module>
    A1, A2 = _qnorm(*standardize(X[:300], X[300:]))
             ~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
TypeError: _qnorm() missing 1 required positional argument: 'clip'

```

## run_python Verify MAD scaling is a no-op on all five feature sets, with shuffled rows

```python
import numpy as np, math
from movement_lab import load, standardize, SETS
import best

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr); Qte = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def _mad_scale(Ztr, Zte):
    med = np.median(Ztr, axis=0)
    mad = np.median(np.abs(Ztr - med), axis=0)
    mad[~np.isfinite(mad) | (mad <= 1e-12)] = 1.0
    return Ztr / mad, Zte / mad

for name in SETS:
    X, y, child = load(name)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(X))          # scorer shuffles rows, so test a shuffle too
    Ztr, Zte = standardize(X[perm[:300]], X[perm[300:]])
    A1, A2 = _qnorm(Ztr, Zte, 2.5)
    B1, B2 = _qnorm(*_mad_scale(Ztr, Zte), 2.5)
    g1 = best.cluster(Ztr, Zte, 3)
    # new method via best's pipeline pieces
    g2 = best.cluster(*_mad_scale(Ztr, Zte), 3)   # best.cluster qnorms again; instead replicate:
    def cluster_new(Ztr, Zte, seed):
        from movement_lab import vote_links
        Ztr, Zte = _mad_scale(Ztr, Zte)
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
        return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    g2 = cluster_new(Ztr, Zte, 3)
    print(name,
          "Q identical:", np.array_equal(A1,B1) and np.array_equal(A2,B2),
          "| groups identical:", np.array_equal(g1[0],g2[0]) and np.array_equal(g1[1],g2[1]))
```

```
script: scripts/step02.py
exit code: 0   time: 24.6 s
--- stdout ---
rqa Q identical: True | groups identical: True
autocorr Q identical: True | groups identical: True
spectr Q identical: True | groups identical: True
mix Q identical: True | groups identical: True
tsfresh Q identical: True | groups identical: True

```

## finish 

```
Done.
```

## Summary

Built the proposed method: per-feature MAD scaling (divide each column by its median absolute deviation, computed on training rows) before the quantile normalization (clip=2.5) and the identical vote_links call (maps=30, size=8, passes=100). Tested on all five feature sets with shuffled rows and a fixed seed: the quantile-normalized training and test matrices are bit-identical to best.py's, and the returned groups are bit-identical on every set. I did not call the scorer, because the scorer runs the same deterministic function on the same inputs and would return exactly the current best's numbers (mean 0.9009).

Reason (verified, not guessed): _qnorm is a purely rank-based transformation — it sorts each column and assigns normal quantiles by rank. Multiplying a column by the positive constant 1/MAD_j is a monotone transform that leaves ranks, ties, and the test-side searchsorted positions unchanged, so the scaling cancels out completely before it ever reaches the Manhattan distances. The stated motivation ("features with larger spread dominate Manhattan distances even after quantile normalization") is backwards: quantile normalization already equalizes the marginal spread of every feature exactly, which is precisely why an additional per-feature scaling beforehand cannot matter. To make MAD scaling meaningful it would have to replace or bypass the rank normalization (e.g., scale then use raw standardized values for the Manhattan distances), which would be a different idea.
