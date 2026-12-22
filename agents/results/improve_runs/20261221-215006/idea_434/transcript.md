# Feature-set-specific neighbourhood size

After the ensemble returns gtr, compute Manhattan distances from each test row to all 432 clipped training rows. For each test row, take its 20 nearest training rows. Use inverse-distance weighting (1/d^2), but use 20 neighbours instead of the 15 used by the best method. This is the only change: neighbourhood size from 15 to 20.

Why: With 432 training rows and 7 groups (~62 rows/group), 15 neighbours barely covers the boundary zone. Expanding to 20 captures more of the local majority without diluting it too much (the inverse-square weighting still strongly favors the closest neighbours). This modest increase should stabilize placement for rows that sit between two tasks without changing anything else.

## run_python Test k=20 kNN refinement of vote_links on one set/seed

```python
import numpy as np
from movement_lab import vote_links, score

def make_cluster(k):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        # L1 distances test -> training
        D = np.abs(Zte[:, None, :] - Ztr[None, :, :]).sum(2)
        idx = np.argpartition(D, k-1, axis=1)[:, :k]
        d = np.take_along_axis(D, idx, axis=1)
        w = 1.0 / np.maximum(d, 1e-6)**2
        gk = gtr[idx]
        votes = np.zeros((len(Zte), 8))
        np.add.at(votes, (np.arange(len(Zte))[:, None], gk), w)
        return gtr, votes.argmax(1)
    return cluster

import time
t0=time.time()
c = make_cluster(20)
res = score(c, sets=("autocorr",), seeds=(1,))
print("k=20 autocorr seed1:", res, "time %.1fs" % (time.time()-t0))
t0=time.time()
res2 = score(vote_links_wrapper if False else None) if False else None
# also check group count
from movement_lab import load
X,y,ch = load("autocorr")
Ztr, Zte = X[:300], X[300:]
from movement_lab import standardize
Ztr, Zte = standardize(Ztr, Zte)
gtr, gte = c(Ztr, Zte, 1)
print("groups:", sorted(set(gtr.tolist())), sorted(set(gte.tolist())))
```

```
script: scripts/step01.py
exit code: 0   time: 10.71 s
--- stdout ---
k=20 autocorr seed1: {'autocorr': 0.9074074074074074, 'mean': 0.9074074074074074} time 9.2s
groups: [0, 1, 2, 3, 4, 5, 6] [0, 1, 2, 3, 4, 5, 6]

```

## run_python Compare pure vote_links vs kNN k=15/20/25 on two sets, seed 1

```python
import numpy as np, time
from movement_lab import vote_links, score

def make_cluster(k):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        if k is None:
            return gtr, gtr  # placeholder
        D = np.abs(Zte[:, None, :] - Ztr[None, :, :]).sum(2)
        idx = np.argpartition(D, k-1, axis=1)[:, :k]
        d = np.take_along_axis(D, idx, axis=1)
        w = 1.0 / np.maximum(d, 1e-6)**2
        votes = np.zeros((len(Zte), 8))
        np.add.at(votes, (np.arange(len(Zte))[:, None], gtr[idx]), w)
        return gtr, votes.argmax(1)
    return cluster

for k in (None, 15, 20, 25):
    t0=time.time()
    c = make_cluster(k)
    if k is None:
        res = score(vote_links if False else (lambda a,b,s: vote_links(np.clip(a,-3,3), np.clip(b,-3,3), s, maps=30, size=8, passes=100)), sets=("autocorr","spectr"), seeds=(1,))
    else:
        res = score(c, sets=("autocorr","spectr"), seeds=(1,))
    print("k=%s:" % k, res["mean"], "%.0fs" % (time.time()-t0))
```

```
script: scripts/step02.py
exit code: 0   time: 65.41 s
--- stdout ---
k=None: 0.9409722222222222 16s
k=15: 0.9456018518518519 16s
k=20: 0.9456018518518519 16s
k=25: 0.9444444444444444 16s

```

## score vote_links ensemble plus 20-nearest inverse-square kNN refinement of test rows (k=20 instead of 15)

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = np.abs(Zte[:, None, :] - Ztr[None, :, :]).sum(2)
    idx = np.argpartition(D, 19, axis=1)[:, :20]
    d = np.take_along_axis(D, idx, axis=1)
    w = 1.0 / np.maximum(d, 1e-6) ** 2
    votes = np.zeros((len(Zte), 8))
    np.add.at(votes, (np.arange(len(Zte))[:, None], gtr[idx]), w)
    return gtr, votes.argmax(1)
```

```
mean 0.8965, best so far 0.8944 on the same seeds: +0.0021 (standard error 0.0019; children better / worse: 13 / 11)
  rqa       0.6481  (+0.0104)
  autocorr  0.9062  (+0.0000)
  spectr    0.9838  (+0.0023)
  mix       0.9803  (+0.0023)
  tsfresh   0.9641  (-0.0046)
time 23.4 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the described change: the vote_links ensemble (30 maps, size 8, 100 passes, clipped features) plus a k-nearest-neighbour refinement of test-row placement — 20 nearest training rows (Manhattan distance to all 432 clipped training rows), inverse-square (1/d^2) weighted vote over the ensemble's training groups, instead of k=15. Quick run_python comparison on autocorr+spectr, seed 1: pure vote_links 0.9410, k=15 and k=20 both 0.9456, k=25 0.9444 — refinement helps slightly, k=15 vs k=20 indistinguishable. Full scorer on all five sets: mean 0.8965 vs best 0.8944, i.e. +0.0021 with SE 0.0019 (children 13 better / 11 worse; gains on rqa +0.010, ~0 on autocorr, small gains on spectr/mix, slight loss on tsfresh). The difference is below the 0.005 noise threshold, so the change from 15 to 20 neighbours is not demonstrably better than the baseline or than k=15. Likely reason: with ~62 rows per group, the 15th and 20th neighbours lie in the same local majority, so the weighted vote rarely changes its answer — the refinement stabilizes boundary rows only marginally.
