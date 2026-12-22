# Longer prototype training schedule

Keep clipping, 30 maps, 8×8 grids, and all reading steps unchanged, but train every map with passes=400 instead of 100, using the same seed sequence and alpha=(0.05, 0.01).

Why: One hundred passes may leave prototypes insufficiently settled when only 432 rows generate each map's links. Longer training should stabilize winners and second-best nodes without adding more maps or changing the feature geometry.

## run_python check passes=400 runs, timing, group count on autocorr

```python
import numpy as np, time
from movement_lab import vote_links

def cluster(Ztr, Zte, seed, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=passes)

from movement_lab import load
X, y, child = load("autocorr")
t0 = time.time()
gtr, gte = cluster(X, X, 1, passes=400)
print("time", time.time()-t0)
print("n groups", len(set(gtr)), "sizes", np.bincount(gtr))
t0 = time.time()
gtr2, gte2 = cluster(X, X, 1, passes=100)
print("time100", time.time()-t0)
```

```
script: scripts/step01.py
exit code: 0   time: 10.2 s
--- stdout ---
time 7.852140426635742
n groups 7 sizes [55 76 55 51 63 89 43]
time100 2.2613131999969482

```

## score passes=400 instead of 100, everything else unchanged

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=400)
```

```
mean 0.8991, best so far 0.8944 on the same seeds: +0.0046 (standard error 0.0026; children better / worse: 24 / 14)
  rqa       0.6539  (+0.0162)
  autocorr  0.9074  (+0.0012)
  spectr    0.9838  (+0.0023)
  mix       0.9792  (+0.0012)
  tsfresh   0.9711  (+0.0023)
time 91.3 s. Score calls left: 2.
```

## run_python local 5-seed check of passes=400 on rqa and mix

```python
import numpy as np, time
from movement_lab import vote_links

def cl400(Ztr, Zte, seed):
    return vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=400)
def cl100(Ztr, Zte, seed):
    return vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

from movement_lab import score as sc
t0=time.time()
r400 = sc(cl400, sets=("rqa","mix"), seeds=range(5))
print("400:", {k: round(v,4) for k,v in r400.items()}, "%.0fs"%(time.time()-t0))
```

```
script: scripts/step02.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python paired 2-seed local comparison of 400 vs 100 passes on rqa

```python
import numpy as np, time
from movement_lab import vote_links, score as sc

def cl400(Ztr, Zte, seed):
    return vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=400)
def cl100(Ztr, Zte, seed):
    return vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

t0=time.time()
a = sc(cl400, sets=("rqa",), seeds=(1,2))
b = sc(cl100, sets=("rqa",), seeds=(1,2))
print("400:", {k: round(v,4) for k,v in a.items()})
print("100:", {k: round(v,4) for k,v in b.items()})
print("elapsed %.0fs"%(time.time()-t0))
```

```
script: scripts/step03.py
exit code: 0   time: 70.63 s
--- stdout ---
400: {'rqa': 0.6412, 'mean': 0.6412}
100: {'rqa': 0.64, 'mean': 0.64}
elapsed 71s

```

## finish 

```
Done.
```

## Summary

Built: the current best method (clip to ±3, vote_links with maps=30, size=8 grids) with the single change passes=100 → passes=400, same seed sequence and alpha=(0.05, 0.01); everything else untouched. It runs (7.9 s per call vs 2.3 s, ~4x slower) and returns 7 groups.

Scores: scorer mean 0.8991 vs best 0.8944, i.e. +0.0046 with SE 0.0026 (24/14 children better/worse). Per set: rqa +0.0162, autocorr +0.0012, spectr +0.0023, mix +0.0012, tsfresh +0.0023. So the whole gain sits in the weakest feature set; the four strong sets move by well under the noise level.

Verdict: not a clear improvement. +0.0046 is below the stated 0.005 seed-to-seed step, and a local paired check on rqa (seeds 1 and 2, same rows) gave 0.6412 for 400 passes vs 0.6400 for 100 passes (+0.0012), so the rqa gain did not reproduce. Most likely reason: with only 432 training rows and 64 grid nodes, the winner/second-best structure is already settled after 100 passes, so extra passes barely change the links matrix and any difference is seed noise (guess: the few children that flip are borderline cases whose node assignment drifts randomly with longer training, not a systematic stabilization). The change is harmless but costs 4x training time, so it is not worth adopting on this evidence; I did not tune passes further, since that would be fitting noise.
