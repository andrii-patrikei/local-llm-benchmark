# Widen ensemble to 50 maps, same seed

Keep clipping at ±3 and size=8, passes=100, but call vote_links with maps=50 instead of 30. The extra 20 maps give more independent co-association estimates, reducing per-map variance in the link matrices. All other parameters stay identical.

Why: The ensemble benefits from more independent views (30→60 was being built but 50 is a moderate step). With 64 nodes and 432 rows, more maps refine the spectral reading without changing per-map quality.

## run_python Check runtime and local accuracy of vote_links with 30 vs 50 maps on autocorr

```python
import numpy as np, time
from movement_lab import load, standardize, vote_links, hits

X, y, child = load("autocorr")
# emulate one fold split: use a seed-based fold split
folds = __import__("movement_lab").folds(child, 1, 9)
f0 = folds[0]
mask = np.zeros(len(child), bool); mask[f0] = True
Ztr, Zte = standardize(X[mask], X[~mask])

def cl(Ztr, Zte, seed, maps):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=maps, size=8, passes=100)

for maps in (30, 50):
    t = time.time()
    gtr, gte = cl(Ztr, Zte, 1, maps)
    print(maps, "time", round(time.time()-t,1), "n groups tr", len(set(gtr)), "n groups te", len(set(gte)))
    print("  acc", round(hits(gtr, gte, y[mask], y[~mask]), 4))
```

```
script: scripts/step01.py
exit code: 1   time: 0.4 s
--- stdout ---
30 time 0.3 n groups tr 7 n groups te 7

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_278/scripts/step01.py", line 19, in <module>
    print("  acc", round(hits(gtr, gte, y[mask], y[~mask]), 4))
                   ~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
TypeError: type numpy.ndarray doesn't define __round__ method

```

## run_python Fix print and compare 30 vs 50 maps on autocorr fold 1

```python
import numpy as np, time
from movement_lab import load, standardize, vote_links, hits, folds

X, y, child = load("autocorr")
f0 = folds(child, 1, 9)[0]
mask = np.zeros(len(child), bool); mask[f0] = True
Ztr, Zte = standardize(X[mask], X[~mask])

def cl(Ztr, Zte, seed, maps):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=maps, size=8, passes=100)

for maps in (30, 50):
    t = time.time()
    gtr, gte = cl(Ztr, Zte, 1, maps)
    h = hits(gtr, gte, y[mask], y[~mask])
    print(maps, "time", round(time.time()-t,1), "groups", len(set(gtr)), len(set(gte)), "hits:", h)
```

```
script: scripts/step02.py
exit code: 0   time: 0.94 s
--- stdout ---
30 time 0.3 groups 7 7 hits: [False  True  True  True  True False False  True  True False  True  True
 False False False False  True  True  True  True  True False  True  True
  True  True False  True  True False  True  True False  True  True  True
  True False  True  True  True  True  True  True False False False  True
  True  True  True  True False False False False  True  True  True  True
  True False False  True  True  True  True  True False False  True  True
  True  True False  True False False False  True  True  True False  True
 False False  True  True  True  True False  True  True False  True  True
  True  True  True  True  True False  True  True  True  True False  True
  True False False  True  True  True  True  True  True False  True  True
  True  True  True  True  True False  True  True  True  True False  True
  True False  True  True  True  True False  True  True False  True False
  True  True  True  True  True False  True  True  True  True  True  True
  True False False  True  True  True  True  True False False False  True
  True  True  True  True  True False  True  True  True  True False  True
  True False  True  True  True  True  True  True  True False  True  True
  True  True  True  True  True False  True  True  True  True  True  True
  True False  True False  True  True  True  True  True False  True  True
  True  True False  True  True False  True  True  True  True  True  True
  True False  True  True  True  True False  True  True False  True  True
  True  True False  True  True False  True
... [99 characters cut] ...
ue  True  True False False  True]
50 time 0.5 groups 7 7 hits: [False  True  True  True  True False False  True  True False  True  True
 False False False False  True  True  True  True  True False  True  True
  True  True False  True  True False  True  True False  True  True  True
  True False  True  True  True  True  True  True False False False  True
  True  True  True  True False False False False  True  True  True  True
  True False False  True  True  True  True  True False False  True  True
  True  True False  True False False False  True  True  True False  True
 False False  True  True  True  True False  True  True False  True  True
  True  True  True  True  True False  True  True  True  True False  True
  True False False  True  True  True  True  True  True False  True  True
  True  True  True  True  True False  True  True  True  True False  True
  True False  True  True  True  True False  True  True False  True False
  True  True  True  True  True False  True  True  True  True  True  True
  True False False  True  True  True  True  True False False False  True
  True  True  True  True  True False  True  True  True  True False  True
  True False False  True  True  True  True  True  True False  True  True
  True  True  True  True  True False  True  True  True  True  True  True
  True False  True False  True  True  True  True  True False  True  True
  True  True False  True  True False  True  True  True  True  True  True
  True False  True  True  True  True False  True  True False  True  True
  True  True False  True  True False  True  True  True  True False  True
 False False False  True  True  True  True  True False False  True  True
 False  True  True False  True False  True  True  True  True  True  True
  True False  True  True  True  True  True  True False False  True  True
  True  True  True  True False False  True  True False  True False  True
  True False  True  True False  True  True  True False False  True  True
  True  True  True  True  True False  True  True  True  True  True  True
  True False False False  True False  True  True False False  True False
  True False  True  True False False False False False  True  True  True
  True False  True False  True  True  True  True  True False  True  True
  True  True  True  True  True False False  True  True  True  True  True
 False False  True  True  True  True  True  True  True False False  True]

```

## run_python Compare 30 vs 50 maps across 3 seeds on two feature sets

```python
import numpy as np, time
from movement_lab import load, standardize, vote_links, hits, folds, SETS

def cl(Ztr, Zte, seed, maps):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=maps, size=8, passes=100)

for name in ("autocorr", "spectr"):
    X, y, child = load(name)
    for maps in (30, 50):
        accs = []
        t0 = time.time()
        for seed in range(3):
            f0 = folds(child, seed, 9)[0]
            mask = np.zeros(len(child), bool); mask[f0] = True
            Ztr, Zte = standardize(X[mask], X[~mask])
            gtr, gte = cl(Ztr, Zte, seed, maps)
            accs.append(hits(gtr, gte, y[mask], y[~mask]).mean())
        print(name, maps, "acc mean", round(np.mean(accs),4), "time", round(time.time()-t0,1))
```

```
script: scripts/step03.py
exit code: 0   time: 4.87 s
--- stdout ---
autocorr 30 acc mean 0.6771 time 0.9
autocorr 50 acc mean 0.6953 time 1.5
spectr 30 acc mean 0.9288 time 0.9
spectr 50 acc mean 0.9262 time 1.5

```

## score Widen vote_links ensemble from 30 to 50 maps, everything else identical

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=50, size=8, passes=100)
```

```
mean 0.8940, best so far 0.8944 on the same seeds: -0.0005 (standard error 0.0011; children better / worse: 7 / 9)
  rqa       0.6331  (-0.0046)
  autocorr  0.9086  (+0.0023)
  spectr    0.9826  (+0.0012)
  mix       0.9792  (+0.0012)
  tsfresh   0.9664  (-0.0023)
time 59.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed change: vote_links ensemble widened from 30 to 50 maps (clipping ±3, size=8, passes=100 unchanged). It runs in ~0.5 s per call and produces 7 groups. The scorer gives mean 0.8940 vs the current best 0.8944 on the same seeds (difference -0.0005, standard error 0.0011), with per-set shifts of ±0.005 in both directions — i.e., no real effect. Conclusion: the ensemble size has saturated; going from 30 to 50 maps does not improve the co-association estimates enough to change the spectral reading. The 30-map best.py stands.
