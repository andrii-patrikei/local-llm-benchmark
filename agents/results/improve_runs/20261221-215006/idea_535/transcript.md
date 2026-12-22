# Power-transform features before quantile normalization

Before the existing _qnorm call, apply a power transform to each of the 27 feature columns independently. Compute the skewness of each column across training rows. If skewness exceeds 2 in absolute value, apply a signed cube-root transform: x → sign(x) * |x|^(1/3). If skewness exceeds 1 but ≤ 2, use signed square root: x → sign(x) * |x|^0.5. Otherwise leave unchanged. Then proceed with the existing _qnorm and clip=2.5 pipeline. The transform is applied to both Ztr and Zte using the same per-column threshold and exponent computed from Ztr only.

Why: Quantile normalization fixes the distribution shape but the extreme tail values still dominate the initial map training before quantile mapping takes effect. A mild power transform compresses heavy tails before quantile mapping, preserving rank order while reducing the leverage of 16-sd outliers on distance computations in early map passes.

## run_python inspect folder and time current best

```python
import os, numpy as np
print(sorted(os.listdir('.')))
import movement_lab as ml
X, y, ch = ml.load("rqa")
print(X.shape, np.unique(y), len(set(ch)))
# quick timing of current best pipeline
import time, best
t0=time.time()
from movement_lab import standardize
Ztr, Zte = standardize(X[:300], X[300:])
gtr, gte = best.cluster(Ztr, Zte, 1)
print("ok", len(set(gtr)), len(set(gte)), time.time()-t0)
```

```
script: scripts/step01.py
exit code: 0   time: 1.71 s
--- stdout ---
['best.py', 'libsom_core.so', 'movement_dev.npz', 'movement_lab.py', 'scripts', 'som_core.py', 'tmp', 'transcript.md']
(432, 27) [1 2 3 4 5 6 7] 54
ok 7 7 1.6220288276672363

```

## run_python check skew values per set and that power-transform pipeline runs

```python
import numpy as np, time
from movement_lab import standardize, score
import best

def power_transform(Ztr, Zte):
    N, d = Ztr.shape
    mu = Ztr.mean(0)
    c = Ztr - mu
    m2 = (c**2).mean(0)
    m3 = (c**3).mean(0)
    sd = np.sqrt(m2)
    skew = np.where(sd > 1e-12, m3 / sd**3, 0.0)
    exp = np.ones(d)
    exp[np.abs(skew) > 1.0] = 0.5
    exp[np.abs(skew) > 2.0] = 1.0/3.0
    Ztr2 = np.sign(Ztr) * np.abs(Ztr)**exp
    Zte2 = np.sign(Zte) * np.abs(Zte)**exp
    return Ztr2, Zte2, skew, exp

def cluster(Ztr, Zte, seed):
    Ztr, Zte, skew, exp = power_transform(Ztr, Zte)
    return best._wrap(Ztr, Zte, seed) if False else None

# quick check of skew values per set
for s in ("rqa","autocorr","spectr","mix","tsfresh"):
    X,y,ch = ml_load = __import__("movement_lab").load(s)
    Ztr,_ = standardize(X[:300], X[300:])
    _,_,skew,exp = power_transform(Ztr, Ztr)
    print(s, "n>2:", int((np.abs(skew)>2).sum()), "n>1:", int((np.abs(skew)>1).sum()), "max|sk|", round(float(np.abs(skew).max()),1))

t0=time.time()
from movement_lab import vote_links
def cluster2(Ztr, Zte, seed):
    Ztr2, Zte2, _, _ = power_transform(Ztr, Zte)
    Ztr2, Zte2 = best._qnorm(Ztr2, Zte2, 2.5)
    return vote_links(Ztr2, Zte2, seed, maps=30, size=8, passes=100)

X,y,ch = __import__("movement_lab").load("autocorr")
Ztr, Zte = standardize(X[:300], X[300:])
gtr, gte = cluster2(Ztr, Zte, 1)
print("runs, groups:", len(set(gtr)), len(set(gte)), "time", time.time()-t0)
```

```
script: scripts/step02.py
exit code: 0   time: 1.74 s
--- stdout ---
rqa n>2: 17 n>1: 22 max|sk| 5.8
autocorr n>2: 2 n>1: 6 max|sk| 8.7
spectr n>2: 7 n>1: 18 max|sk| 5.3
mix n>2: 7 n>1: 16 max|sk| 3.7
tsfresh n>2: 3 n>1: 12 max|sk| 3.7
runs, groups: 7 7 time 1.6475298404693604

```

## score power transform (signed cube-root/sqrt by skew) before qnorm, then existing vote_links pipeline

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


def _power_transform(Ztr, Zte):
    d = Ztr.shape[1]
    c = Ztr - Ztr.mean(0)
    m2 = (c ** 2).mean(0)
    m3 = (c ** 3).mean(0)
    sd = np.sqrt(m2)
    skew = np.where(sd > 1e-12, m3 / sd ** 3, 0.0)
    a = np.abs(skew)
    exp = np.ones(d)
    exp[a > 1.0] = 0.5
    exp[a > 2.0] = 1.0 / 3.0
    Ztr2 = np.sign(Ztr) * np.abs(Ztr) ** exp
    Zte2 = np.sign(Zte) * np.abs(Zte) ** exp
    return Ztr2, Zte2


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _power_transform(Ztr, Zte)
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.9009, best so far 0.9009 on the same seeds: +0.0000 (standard error 0.0000; children better / worse: 0 / 0)
  rqa       0.6539  (+0.0000)
  autocorr  0.8993  (+0.0000)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 28.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the power-transform-before-qnorm variant: per-column skewness from Ztr, exponent 1/3 if |skew|>2, 0.5 if |skew|>1, else 1, applied as a signed power transform to Ztr and Zte, then the unchanged _qnorm(clip=2.5) + vote_links(30 maps, size 8, 100 passes) pipeline. Result: mean 0.9009, exactly identical to the current best on every feature set (0/0 children changed). Reason: the transform is monotonic and therefore rank-preserving, and _qnorm is rank-based (values replaced by quantile-table entries via argsort ranks), so the quantile-normalized matrices are bit-identical before and after the transform — the change is structurally absorbed. The stated motivation (tails dominating early map training) does not apply because quantile mapping happens before map training in this pipeline. Not worth pursuing; the best method is unchanged.
