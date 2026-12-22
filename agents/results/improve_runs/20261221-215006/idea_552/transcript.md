# Larger clip threshold at ±3.0

Keep the entire current best method (quantile normalization, 30 maps, size 8×8, 100 passes) but change the clipping parameter from ±2.5 to ±3.0 in the _qnorm call. This retains slightly more tail information — the outer ~0.13% of each feature's distribution on each side — giving prototypes and test rows a richer representation of extreme movement patterns without unbounding outliers.

Why: The features are heavy-tailed and carry up to 16 sd; clipping at 2.5 may discard genuine motion-signal in the tails that distinguishes tasks, while 3.0 still bounds any single feature to a moderate range.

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

## run_python check data shape and tasks

```python
import numpy as np, movement_lab
print(movement_lab.SETS)
X,y,ch = movement_lab.load("autocorr")
print(X.shape, np.unique(y, return_counts=True))
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
('rqa', 'autocorr', 'spectr', 'mix', 'tsfresh')
(432, 27) (array([1, 2, 3, 4, 5, 6, 7], dtype=int8), array([ 54, 108,  54,  54,  54,  54,  54]))

```

## run_python test clip 2.5 vs 3.0 on autocorr seed1

```python
import math, numpy as np, movement_lab
from movement_lab import vote_links

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p=(r+0.5)/N; lo,hi=-8.0,8.0
        for _ in range(50):
            mid=0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2))<p: lo=mid
            else: hi=mid
        tab[r]=0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N,d=Ztr.shape; tab=_quantile_table(N)
    Qtr=np.empty_like(Ztr,dtype=float); Qte=np.empty_like(Zte,dtype=float)
    for j in range(d):
        col=Ztr[:,j]; order=np.argsort(col,kind="stable")
        ranks=np.empty(N,dtype=np.int64); ranks[order]=np.arange(N)
        Qtr[:,j]=tab[ranks]
        pos=np.clip(np.searchsorted(col[order],Zte[:,j]),0,N-1)
        Qte[:,j]=tab[pos]
    return np.clip(Qtr,-clip,clip), np.clip(Qte,-clip,clip)

def make(clip):
    def cluster(Ztr,Zte,seed):
        Ztr,Zte=_qnorm(Ztr,Zte,clip)
        return vote_links(Ztr,Zte,seed,maps=30,size=8,passes=100)
    return cluster

for clip in (2.5,3.0):
    c=make(clip)
    res=movement_lab.score(c,sets=("autocorr",),seeds=(1,))
    print(clip,res)
```

```
script: scripts/step02.py
exit code: 0   time: 19.95 s
--- stdout ---
2.5 {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}
3.0 {'autocorr': 0.8958333333333334, 'mean': 0.8958333333333334}

```

## score clip threshold raised from 2.5 to 3.0 in _qnorm; everything else unchanged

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

Built the proposed change: identical vote_links pipeline (quantile normalization, 30 maps, 8x8 grid, 100 passes) but with the _qnorm clip threshold raised from ±2.5 to ±3.0, keeping slightly more tail information from the heavy-tailed features. On a single set/seed test (autocorr, seed 1) the 3.0 version was marginally lower than 2.5 (0.8958 vs 0.9005), and the full scorer over all five feature sets gave mean 0.8998 vs the current best 0.9009 (−0.0012, standard error 0.0012; 8 children better / 13 worse) — a tie, not an improvement. Per set: rqa −0.0046, autocorr 0, spectr −0.0012, mix 0, tsfresh 0. Most likely reason: the quantile transform already maps the extreme ranks to bounded normal quantiles, so raising the clip from 2.5 to 3.0 changes almost nothing for the prototypes and distances except for a few rows in the far tail, where the extra spread adds noise rather than task-distinguishing signal (guess). The method stays at the previous best.
