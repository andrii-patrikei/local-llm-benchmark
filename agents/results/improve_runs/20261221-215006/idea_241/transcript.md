# Two-sided feature winsorization

Before calling vote_links, winsorize every feature column to the 2nd and 98th training-data quantiles for both training and test rows. This is different from symmetric standard-deviation clipping: it preserves the middle 96% of the heavy-tailed distribution while trimming only the extreme tails on both sides.

Why: The features are heavy-tailed and Manhattan-link evidence depends on many columns; two-sided winsorization should reduce outlier dominance without discarding as much real signal as aggressive clipping.

## run_python Test winsorization at 2/98 quantiles with vote_links on two feature sets

```python
import numpy as np
from movement_lab import vote_links, load

def cluster(Ztr, Zte, seed):
    lo = np.quantile(Ztr, 0.02, axis=0)
    hi = np.quantile(Ztr, 0.98, axis=0)
    Ztr = np.clip(Ztr, lo, hi)
    Zte = np.clip(Zte, lo, hi)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

import time
t0 = time.time()
for name in ("rqa", "autocorr"):
    X, y, child = load(name)
    from movement_lab import folds, standardize
    Zs, ys = [], []
    Zt, yt = [], []
    fl = folds(child, 1, k=9)
    for i in range(9):
        tr = np.array(fl[i]); te = np.setdiff1d(np.arange(len(child)), tr)
        A, B = standardize(X[tr], X[te])
        Zs.append(A); Zt.append(B); ys.append(y[tr]); yt.append(y[te])
    # quick accuracy check on fold 0
    Ztr, Zte = Zs[0], Zt[0]
    gtr, gte = cluster(Ztr, Zte, 1)
    from movement_lab import hits
    acc = hits(gtr, gte, ys[0], yt[0])
    print(name, "groups:", len(np.unique(gtr)), "acc fold0:", acc, "time:", time.time()-t0)
```

```
script: scripts/step01.py
exit code: 0   time: 0.69 s
--- stdout ---
rqa groups: 7 acc fold0: [ True False  True False False False False  True False False False False
  True False False False  True False  True False  True False False  True
  True  True False  True  True False False  True False  True False  True
  True False False False  True False  True  True  True  True False False
 False False False  True  True False False False  True False False  True
 False False False False False False  True  True  True False False False
  True  True  True  True  True False False  True  True False  True False
 False  True False False  True  True False  True False False False False
  True False  True  True  True False False  True  True  True False  True
  True  True False  True  True False  True False False  True False False
  True  True  True  True  True False False False  True False  True  True
  True False False False  True False False False False  True False  True
  True False  True False False  True False False  True False  True  True
 False  True False  True False False  True False False  True False  True
  True  True False False False  True False  True  True False  True  True
 False False False False  True False  True False False  True False False
  True False  True  True False False False False  True False False False
  True False False False  True False  True  True  True False False False
  True False False  True  True False False False  True False  True  True
  True  True False  True  True False  True  True  True  True False False
  True False False False False  True False Fal
... [99 characters cut] ...
6862793
autocorr groups: 7 acc fold0: [False  True  True  True  True False  True  True False  True  True  True
 False False  True False  True  True  True  True  True False  True  True
  True  True False  True  True False  True  True False  True  True  True
  True False  True  True  True  True  True  True False False  True  True
  True  True  True  True False False  True False  True  True  True  True
  True False  True  True  True  True  True  True False False  True  True
  True  True False  True False False  True  True  True  True  True  True
 False False  True  True  True  True False  True  True False  True  True
  True  True  True  True  True False  True  True  True  True False  True
  True False False  True  True  True  True  True  True False  True  True
  True  True  True  True  True False  True  True  True  True False  True
  True False  True  True  True  True False  True  True False  True False
  True  True  True  True  True False  True  True  True  True  True  True
  True False  True  True  True  True  True  True False False  True  True
  True  True  True  True  True False  True  True  True  True False  True
  True False  True  True  True  True  True  True  True False  True  True
 False  True  True  True  True False  True  True  True  True False  True
  True False  True False  True  True  True  True  True False  True  True
  True  True False  True  True False  True  True  True  True  True  True
  True False  True  True  True  True False  True  True False  True  True
  True  True False  True  True False  True  True  True  True False  True
 False False  True  True  True  True  True  True False False  True  True
 False  True  True False  True False  True  True  True  True  True  True
  True False  True  True  True  True  True  True False False  True  True
  True  True  True  True False False  True  True False  True False  True
  True False  True  True False  True  True  True False False  True  True
  True  True  True  True  True False  True  True  True  True  True  True
  True False  True False False False  True  True False False  True False
  True False  True  True False False  True False False  True False  True
  True False  True False  True  True  True  True  True False  True  True
 False  True  True  True  True False  True  True  True  True  True  True
 False False  True  True  True  True  True  True  True False  True  True] time: 0.6154794692993164

```

## score Winsorize columns to 2/98 training quantiles before vote_links

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    lo = np.quantile(Ztr, 0.02, axis=0)
    hi = np.quantile(Ztr, 0.98, axis=0)
    Ztr = np.clip(Ztr, lo, hi)
    Zte = np.clip(Zte, lo, hi)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8942, best so far 0.8944 on the same seeds: -0.0002 (standard error 0.0019; children better / worse: 17 / 16)
  rqa       0.6389  (+0.0012)
  autocorr  0.9028  (-0.0035)
  spectr    0.9815  (+0.0000)
  mix       0.9780  (+0.0000)
  tsfresh   0.9699  (+0.0012)
time 33.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built two-sided winsorization: before vote_links (maps=30, size=8, passes=100), clipped every feature column of training and test rows to the 2nd/98th quantiles of the training data. The scorer gave mean accuracy 0.8942 vs the current best 0.8944 (delta -0.0002, SE 0.0019, 17/16 children better/worse) — statistically indistinguishable. The existing symmetric ±3 sd clip already removed enough outlier dominance that 2/98-quantile winsorization adds nothing: per-set changes were all within ±0.004 (rqa +0.0012, autocorr -0.0035, others ~0). Reason: the vote_links ensemble and Manhattan distances are apparently already robust to the remaining tails, so trimming the outer 4% neither helps nor hurts — a guess, not tested further. Since the change is a wash, I did not rescue it with other ideas and finished.
