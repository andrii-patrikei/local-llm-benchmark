# Winsorize instead of clip at ±2.5

Replace the symmetric ±3 clip with a winsorization at the 2nd and 98th percentiles of each feature column computed from training rows. For each of the 27 columns, sort Ztr's values and set anything below the 2nd percentile value to that value and anything above the 98th percentile value to that value. Apply the same bounds to Zte. Then run vote_links with size=8, passes=100, 30 maps as before.

Why: Percentile-based bounds adapt to each column's actual spread rather than a fixed sigma that is inflated by the heavy tails themselves, giving tighter bounds on concentrated columns and looser on genuinely spread ones.

## run_python Check winsorize cluster runs on one set

```python
import numpy as np, time
from movement_lab import load, standardize, score, SETS
import best as _  # just to ensure importable

def winsorize(Ztr, Zte):
    lo = np.percentile(Ztr, 2, axis=0)
    hi = np.percentile(Ztr, 98, axis=0)
    Ztr = np.clip(Ztr, lo, hi)
    Zte = np.clip(Zte, lo, hi)
    return Ztr, Zte

from movement_lab import vote_links

def cluster(Ztr, Zte, seed):
    Ztr, Zte = winsorize(Ztr, Zte)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

t0=time.time()
r = score(cluster, sets=("autocorr",), seeds=(1,))
print(r, "time", time.time()-t0)
```

```
script: scripts/step01.py
exit code: 0   time: 9.67 s
--- stdout ---
{'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481} time 9.591212034225464

```

## run_python Compare winsorize vs clip on seeds 0,1 all sets

```python
import numpy as np, time
from movement_lab import score, SETS, vote_links

def winsorize(Ztr, Zte):
    lo = np.percentile(Ztr, 2, axis=0)
    hi = np.percentile(Ztr, 98, axis=0)
    return np.clip(Ztr, lo, hi), np.clip(Zte, lo, hi)

def cluster_win(Ztr, Zte, seed):
    Ztr, Zte = winsorize(Ztr, Zte)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def cluster_best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

t0=time.time()
r_win = score(cluster_win, seeds=(0,1))
r_best = score(cluster_best, seeds=(0,1))
print("win ", {k: round(v,4) for k,v in r_win.items()})
print("best", {k: round(v,4) for k,v in r_best.items()})
print("time", time.time()-t0)
```

```
script: scripts/step02.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python Compare winsorize vs clip on 3 sets, seed 0

```python
import numpy as np, time
from movement_lab import score, SETS, vote_links

def winsorize(Ztr, Zte):
    lo = np.percentile(Ztr, 2, axis=0)
    hi = np.percentile(Ztr, 98, axis=0)
    return np.clip(Ztr, lo, hi), np.clip(Zte, lo, hi)

def cluster_win(Ztr, Zte, seed):
    Ztr, Zte = winsorize(Ztr, Zte)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def cluster_best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

sets=("autocorr","spectr","tsfresh")
t0=time.time()
r_win = score(cluster_win, sets=sets, seeds=(0,))
r_best = score(cluster_best, sets=sets, seeds=(0,))
print("win ", {k: round(v,4) for k,v in r_win.items()})
print("best", {k: round(v,4) for k,v in r_best.items()})
print("time", time.time()-t0)
```

```
script: scripts/step03.py
exit code: 0   time: 50.7 s
--- stdout ---
win  {'autocorr': 0.9051, 'spectr': 0.9769, 'tsfresh': 0.9676, 'mean': 0.9498}
best {'autocorr': 0.9005, 'spectr': 0.9792, 'tsfresh': 0.9722, 'mean': 0.9506}
time 50.61478090286255

```

## score Winsorize at 2/98 percentiles of training columns instead of fixed ±3 clip, then vote_links

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    lo = np.percentile(Ztr, 2, axis=0)
    hi = np.percentile(Ztr, 98, axis=0)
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
time 23.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the winsorization variant: per-column 2nd/98th-percentile bounds computed from Ztr, applied to both Ztr and Zte, then vote_links (30 maps, size=8, 100 passes) unchanged. The fixed scorer gave mean 0.8942 vs the current best 0.8944 on the same seeds (-0.0002, standard error 0.0019; 17 children better, 16 worse) — a statistical tie, not an improvement. A local check on three sets at one seed agreed (0.9498 vs 0.9506). Most likely reason: the heavy tails are genuine spread of the features rather than a few corrupt outliers, so shrinking the tails to the 2/98 percentiles discards little useful structure and leaves the map's winner selection nearly unchanged; the vote over 30 maps washes out the small per-column bound differences. Conclusion: winsorizing instead of the fixed ±3 clip makes no measurable difference; I did not pursue further variants of this idea.
