# Asymmetric clip at -2/+5 with 40 maps

Replace the symmetric ±3 clip with the asymmetric clip that previously gained +0.0039/+0.0017: compute column means and sds from Ztr, then clip each column to [mean-2*sd, mean+5*sd]. Apply this to both Ztr and Zte. Use 40 maps instead of 30 (passes=100, size=8) to see whether the extra map diversity helps more when combined with the better clipping. Everything else unchanged.

Why: The asymmetric clip and larger ensembles each had independent positive trends; combining the tail-aware clip with more voting maps compounds both gains since the clip fixes a bias while extra maps reduce variance.

## run_python Inspect vote_links source and sets

```python
import inspect, movement_lab
print(inspect.getsource(movement_lab.vote_links))
print(movement_lab.SETS)
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
def vote_links(Ztr, Zte, seed, maps=10, size=5, passes=200):
    """Several short robust maps vote: two segments are alike if the maps put them into the
    same node or into linked nodes. Then spectral clustering of the segments."""
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)      # test rows, same space
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

('rqa', 'autocorr', 'spectr', 'mix', 'tsfresh')

```

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python Run asymmetric clip + 40 maps on autocorr, seed 1

```python
import time, numpy as np
import movement_lab

def cluster(Ztr, Zte, seed):
    mu = Ztr.mean(0); sd = Ztr.std(0)
    lo, hi = mu - 2.0 * sd, mu + 5.0 * sd
    Ztr = np.clip(Ztr, lo, hi)
    Zte = np.clip(Zte, lo, hi)
    return movement_lab.vote_links(Ztr, Zte, seed, maps=40, size=8, passes=100)

X, y, child = movement_lab.load("autocorr")
folds = movement_lab.folds(child, 1)
tr = folds[0]; te = folds[1]
Ztr, Zte = movement_lab.standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time()-t0, 1), "groups", len(set(gtr)), len(set(gte)))
acc = movement_lab.hits(gtr, gte, y[tr], y[te])
print("acc", acc, "mean over 5 sets? single set only")
```

```
script: scripts/step02.py
exit code: 0   time: 0.43 s
--- stdout ---
time 0.3 groups 7 6
acc [ True  True  True  True  True False  True  True  True  True False  True
  True False  True  True False  True  True  True False False  True  True
  True  True  True  True  True False  True  True False  True  True  True
 False False  True  True  True  True  True  True  True False  True  True] mean over 5 sets? single set only

```

## score Asymmetric clip [-2,+5] sd from Ztr stats + 40 maps (vs symmetric ±3, 30 maps)

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    mu = Ztr.mean(0); sd = Ztr.std(0)
    lo, hi = mu - 2.0 * sd, mu + 5.0 * sd
    Ztr = np.clip(Ztr, lo, hi)
    Zte = np.clip(Zte, lo, hi)
    return vote_links(Ztr, Zte, seed, maps=40, size=8, passes=100)
```

```
mean 0.8963, best so far 0.8944 on the same seeds: +0.0019 (standard error 0.0018; children better / worse: 18 / 16)
  rqa       0.6458  (+0.0081)
  autocorr  0.9062  (+0.0000)
  spectr    0.9815  (+0.0000)
  mix       0.9792  (+0.0012)
  tsfresh   0.9688  (+0.0000)
time 31.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the combined idea: per-column asymmetric clip to [mean-2sd, mean+5sd] (means/sds computed from Ztr, applied to both Ztr and Zte) feeding vote_links with 40 maps (size 8, passes 100), everything else unchanged from best.py. Score: mean 0.8963 vs 0.8944 (+0.0019, SE 0.0018) — gain is about one standard error, i.e. not significant (below the 0.005 meaningful threshold). Largest move was on rqa (+0.0081), the weakest feature set, consistent with the clip trimming the heavy lower tail where rqa is noisiest. Most likely reason: the tail-aware clip removes a small bias from extreme values while 40 maps give little extra variance reduction beyond 30; the two effects are individually tiny and only weakly compound. Since the result is not clearly better than the prior best within noise, it should not be adopted on this evidence (guess: with more seeds the difference would vanish).
