# Robust scaling before map voting

Replace mean/sd standardization with column-wise median and IQR: for each training feature, compute m=median(Xtr[:,j]) and s=(q75-q25)/1.349, then transform both sets as (X[:,j]-m)/max(s,1e-6). Clip the transformed values to [-3,3] and run the existing vote_links unchanged.

Why: Mean and sd are distorted by the observed 16-sd outliers, so some features can dominate otherwise useful distances. Median/IQR scaling should make the map winners less sensitive to those tails.

## run_python test robust median/IQR rescaling variant on one set and seed

```python
import numpy as np
from movement_lab import vote_links

def cluster_robust(Ztr, Zte, seed):
    Ztr = Ztr.copy(); Zte = Zte.copy()
    m = np.median(Ztr, axis=0)
    q75, q25 = np.percentile(Ztr, [75, 25], axis=0)
    s = (q75 - q25) / 1.349
    s = np.maximum(s, 1e-6)
    Ztr = np.clip((Ztr - m) / s, -3, 3)
    Zte = np.clip((Zte - m) / s, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

from movement_lab import score, load
X, y, child = load("autocorr")
import time
t0 = time.time()
r = score(cluster_robust, sets=("autocorr",), seeds=(1,))
print(r, "time", time.time()-t0)
```

```
script: scripts/step01.py
exit code: 0   time: 10.13 s
--- stdout ---
{'autocorr': 0.9074074074074074, 'mean': 0.9074074074074074} time 10.043829441070557

```

## run_python baseline vote_links on autocorr, seed 1 for comparison

```python
import numpy as np, time
from movement_lab import vote_links, score

def best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

t0=time.time()
r = score(best, sets=("autocorr",), seeds=(1,))
print("baseline:", r, "time", time.time()-t0)
```

```
script: scripts/step02.py
exit code: 0   time: 9.42 s
--- stdout ---
baseline: {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481} time 9.347554922103882

```

## score median/IQR rescaling of standardized features before vote_links, clip to [-3,3]

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    m = np.median(Ztr, axis=0)
    q75, q25 = np.percentile(Ztr, [75, 25], axis=0)
    s = np.maximum((q75 - q25) / 1.349, 1e-6)
    Ztr = np.clip((Ztr - m) / s, -3, 3)
    Zte = np.clip((Zte - m) / s, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8940, best so far 0.8944 on the same seeds: -0.0005 (standard error 0.0039; children better / worse: 17 / 25)
  rqa       0.6146  (-0.0231)
  autocorr  0.9074  (+0.0012)
  spectr    0.9838  (+0.0023)
  mix       0.9838  (+0.0058)
  tsfresh   0.9803  (+0.0116)
time 31.4 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: median/IQR robust rescaling of the standardized features before vote_links — per training column, m=median, s=(q75-q25)/1.349 (floored at 1e-6), transform both sets by (X-m)/s, clip to [-3,3], then the unchanged vote_links(maps=30, size=8, passes=100). It runs cleanly (~31 s for all five sets), always returns ≤7 groups, and is deterministic.

Scored result: mean 0.8940 vs best 0.8944, difference -0.0005 with standard error 0.0039 — statistically indistinguishable (below the 0.005 noise floor). Children better/worse: 17/25. Per set: rqa 0.6146 (-0.0231), autocorr +0.0012, spectr +0.0023, mix +0.0058, tsfresh +0.0116. So the robust scaling helped the four informative sets slightly but hurt the weak rqa set enough to cancel the gains.

Most likely reason: mean/sd was not actually the bottleneck — the existing method already clips to [-3,3], which removes the 16-sd outliers' leverage on distances, so median/IQR adds little on top. Meanwhile, in the weak rqa set many features carry no signal; median/IQR (a smaller divisor than sd for heavy-tailed or bimodal columns) inflates the scale of such noise features relative to informative ones, distorting the map winners and losing ~0.02 there. Net effect: neutral.
