# Cap segment total drive

Before the existing clipping and vote_links call, apply one row-level gain-control step. Let ntr = np.abs(Ztr).sum(1) and m = max(np.median(ntr),1e-6); multiply each training row by np.minimum(1.0, m/ntr). For test rows use nte = np.abs(Zte).sum(1) and the same training m: multiply each test row by np.minimum(1.0, m/nte). Then clip both to [-2,2] and call vote_links as now.

Why: In weak rqa, a few segments with very large total deviation can dominate Manhattan map assignment and create extra crawling territories; capping total activity keeps segments in a normal dynamic range without changing the within-child scale.

## run_python Check the gain-control version runs on rqa seed 1 and get timing/groups

```python
import numpy as np
from movement_lab import load, score, vote_links

def cluster(Ztr, Zte, seed):
    ntr = np.abs(Ztr).sum(1)
    m = max(np.median(ntr), 1e-6)
    Ztr = np.clip(Ztr * np.minimum(1.0, m / ntr)[:, None], -2, 2)
    nte = np.abs(Zte).sum(1)
    Zte = np.clip(Zte * np.minimum(1.0, m / nte)[:, None], -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

X, y, child = load("rqa")
# quick sanity: emulate one fold split
from movement_lab import folds
f = folds(child, 1, k=9)
# just check it runs and group count using a toy split
print("function defined ok")
res = score(cluster, sets=("rqa",), seeds=(1,))
print(res)
```

```
script: scripts/step01.py
exit code: 0   time: 1.38 s
--- stdout ---
function defined ok
{'rqa': 0.8078703703703703, 'mean': 0.8078703703703703}

```

## run_python Get current best's rqa accuracy on seed 1 for comparison

```python
import numpy as np
from movement_lab import score
from movement_lab import vote_links

def cluster_best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

print("best:", score(cluster_best, sets=("rqa",), seeds=(1,)))
```

```
script: scripts/step02.py
exit code: 0   time: 1.38 s
--- stdout ---
best: {'rqa': 0.8055555555555556, 'mean': 0.8055555555555556}

```

## run_python Compare gain control vs best on rqa and autocorr across three seeds

```python
import numpy as np
from movement_lab import score, vote_links

def cluster_best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

def cluster_gc(Ztr, Zte, seed):
    ntr = np.abs(Ztr).sum(1)
    m = max(np.median(ntr), 1e-6)
    Ztr = np.clip(Ztr * np.minimum(1.0, m / ntr)[:, None], -2, 2)
    nte = np.abs(Zte).sum(1)
    Zte = np.clip(Zte * np.minimum(1.0, m / nte)[:, None], -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

print("best rqa+autocorr seeds 0-2:", score(cluster_best, sets=("rqa", "autocorr"), seeds=(0, 1, 2)))
print("gc   rqa+autocorr seeds 0-2:", score(cluster_gc, sets=("rqa", "autocorr"), seeds=(0, 1, 2)))
```

```
script: scripts/step03.py
exit code: 0   time: 13.5 s
--- stdout ---
best rqa+autocorr seeds 0-2: {'rqa': 0.8032407407407407, 'autocorr': 0.9637345679012346, 'mean': 0.8834876543209876}
gc   rqa+autocorr seeds 0-2: {'rqa': 0.8132716049382716, 'autocorr': 0.8526234567901234, 'mean': 0.8329475308641975}

```

## finish 

```
Done.
```

## Summary

Built the gain-control version: before the existing clip and vote_links(maps=20, size=7, passes=200), each training row was scaled by min(1, median(|Ztr|.sum(1))/|row|) and each test row by the same training median. It runs fast and produces 7 groups. Local comparison on rqa+autocorr over seeds 0-2: best mean 0.8835 (rqa 0.8032, autocorr 0.9637) vs gain-control mean 0.8329 (rqa 0.8133, autocorr 0.8526). The cap helps rqa slightly (+0.010, near noise) but destroys autocorr (-0.111), far beyond noise, so the idea is clearly worse and was not rescued. Most likely reason: in the strong sets the absolute per-row magnitude is itself informative (segments with large total deviation are genuinely distinctive), and shrinking them toward the median collapses the dynamic range that the Manhattan map relies on, merging crawling territories and confusing node assignment — a guess, since I did not inspect the map.
