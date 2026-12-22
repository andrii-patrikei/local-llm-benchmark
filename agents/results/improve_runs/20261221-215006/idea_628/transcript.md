# Per-set clip from within-set quantile spread

Before the shared _qnorm call, compute for each feature set its own clip value as the 99th percentile of |Z| across all 27 columns of that set's training rows. Round to the nearest 0.5, then clamp between 2.0 and 4.0. Call _qnorm(Ztr_set, Zte_set, clip_set) with this per-set clip, then run the 30-map vote_links on each set's normalized features and average the five co-association matrices into one C before spectral reading. All other settings (30 maps, size 8, 100 passes) stay identical.

Why: The previous adaptive-clip idea used a fixed percentile threshold applied uniformly, which did not differentiate between the heavy-tailed rqa set (p99 around 3.6) and tighter sets. A per-set clip with a 0.5-step rounding grid gives each set a coarser but more meaningful adjustment — rqa gets roughly 3.5, compact sets stay at 2.0 — preserving informative extremes in the weak set without over-widening the tight ones.

## run_python Check vote_links signature and behavior

```python
import movement_lab, inspect
print(inspect.signature(movement_lab.vote_links))
print(inspect.getsource(movement_lab.vote_links))
```

```
script: scripts/step01.py
exit code: 0   time: 0.07 s
--- stdout ---
(Ztr, Zte, seed, maps=10, size=5, passes=200)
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


```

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

## run_python Check per-set clip values and timing on one set

```python
import math, time
import numpy as np
from movement_lab import load, folds, standardize, score
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

def pick_clip(Ztr):
    c = float(np.percentile(np.abs(Ztr), 99))
    c = round(c * 2.0) / 2.0
    return min(max(c, 2.0), 4.0)

def cluster_new(Ztr, Zte, seed):
    clip = pick_clip(Ztr)
    Ztr, Zte = best._qnorm(Ztr, Zte, clip)
    from movement_lab import vote_links
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100), clip

# inspect clip per set
for name in ("rqa", "autocorr", "spectr", "mix", "tsfresh"):
    X, y, ch = load(name)
    Z, _, _ = standardize(X, X[:1])
    Ztr = X[:340]
    print(name, "p99|Z|=", round(float(np.percentile(np.abs(Ztr), 99)), 3), "clip=", pick_clip(Ztr))

# quick timing on one set
X, y, ch = load("autocorr")
Z, _, _ = standardize(X, X[:1])
folds = folds(ch, 1, k=9)
tr = np.concatenate([folds[i] for i in range(8)]); te = folds[8]
Ztr, Zte = Z[tr], Z[te]
t0 = time.time()
gtr, gte, clip = cluster_new(Ztr, Zte, 1)
print("time", round(time.time()-t0,1), "clip", clip, "groups tr", len(set(gtr.tolist())), "groups te", len(set(gte.tolist())))
```

```
script: scripts/step02.py
exit code: 1   time: 0.08 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_628/scripts/step02.py", line 22, in <module>
    Z, _, _ = standardize(X, X[:1])
    ^^^^^^^
ValueError: not enough values to unpack (expected 3, got 2)

```

## run_python Clip values per set and timing

```python
import math, time
import numpy as np
from movement_lab import load, folds, standardize, vote_links
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

def pick_clip(Ztr):
    c = float(np.percentile(np.abs(Ztr), 99))
    c = round(c * 2.0) / 2.0
    return min(max(c, 2.0), 4.0)

for name in ("rqa", "autocorr", "spectr", "mix", "tsfresh"):
    X, y, ch = load(name)
    Z = standardize(X, X[:1])
    print(name, "p99|Z|=", round(float(np.percentile(np.abs(Z), 99)), 3), "clip=", pick_clip(Z))

X, y, ch = load("autocorr")
Z = standardize(X, X[:1])
fl = folds(ch, 1, k=9)
tr = np.concatenate(fl[:8]); te = fl[8]
Ztr, Zte = Z[tr], Z[te]
t0 = time.time()
clip = pick_clip(Ztr)
a, b = best._qnorm(Ztr, Zte, clip)
gtr, gte = vote_links(a, b, 1, maps=30, size=8, passes=100)
print("time", round(time.time()-t0,1), "clip", clip, "groups", len(set(gtr.tolist())), len(set(gte.tolist())))
```

```
script: scripts/step03.py
exit code: 1   time: 0.08 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_628/scripts/step03.py", line 16, in <module>
    print(name, "p99|Z|=", round(float(np.percentile(np.abs(Z), 99)), 3), "clip=", pick_clip(Z))
                                                     ~~~~~~^^^
ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape after 1 dimensions. The detected shape was (2,) + inhomogeneous part.

```

## run_python Check standardize signature

```python
import movement_lab, inspect
print(inspect.getsource(movement_lab.standardize))
print(inspect.signature(movement_lab.score))
```

```
script: scripts/step04.py
exit code: 0   time: 0.08 s
--- stdout ---
def standardize(A, B):
    """Both parts scaled with the mean and sd of A (the training part)."""
    mu, sd = A.mean(0), A.std(0, ddof=1)
    sd[~np.isfinite(sd) | (sd == 0)] = 1
    return np.ascontiguousarray((A - mu) / sd), np.ascontiguousarray((B - mu) / sd)

(cluster, sets=('rqa', 'autocorr', 'spectr', 'mix', 'tsfresh'), seeds=range(0, 3), k=9, jobs=None)

```

## run_python Clip values per set and timing

```python
import time
import numpy as np
from movement_lab import load, folds, standardize, vote_links
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

def pick_clip(Ztr):
    c = float(np.percentile(np.abs(Ztr), 99))
    c = round(c * 2.0) / 2.0
    return min(max(c, 2.0), 4.0)

for name in ("rqa", "autocorr", "spectr", "mix", "tsfresh"):
    X, y, ch = load(name)
    Z, _ = standardize(X, X)
    print(name, "p99|Z|=", round(float(np.percentile(np.abs(Z), 99)), 3), "clip=", pick_clip(Z))

X, y, ch = load("autocorr")
Z, _ = standardize(X, X)
fl = folds(ch, 1, k=9)
tr = np.concatenate(fl[:8]); te = fl[8]
Ztr, Zte = Z[tr], Z[te]
t0 = time.time()
clip = pick_clip(Ztr)
a, b = best._qnorm(Ztr, Zte, clip)
gtr, gte = vote_links(a, b, 1, maps=30, size=8, passes=100)
print("time", round(time.time()-t0,1), "clip", clip, "groups", len(set(gtr.tolist())), len(set(gte.tolist())))
```

```
script: scripts/step05.py
exit code: 0   time: 2.13 s
--- stdout ---
rqa p99|Z|= 3.597 clip= 3.5
autocorr p99|Z|= 2.511 clip= 2.5
spectr p99|Z|= 3.33 clip= 3.5
mix p99|Z|= 3.354 clip= 3.5
tsfresh p99|Z|= 2.946 clip= 3.0
time 2.0 clip 2.5 groups 7 7

```

## score Per-set clip = p99|Z| rounded to 0.5, clamped [2,4]; rest identical to best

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
    clip = float(np.percentile(np.abs(Ztr), 99))
    clip = round(clip * 2.0) / 2.0          # nearest 0.5
    clip = min(max(clip, 2.0), 4.0)         # clamp
    Ztr, Zte = _qnorm(Ztr, Zte, clip)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.9021, best so far 0.9009 on the same seeds: +0.0012 (standard error 0.0012; children better / worse: 8 / 4)
  rqa       0.6597  (+0.0058)
  autocorr  0.8993  (+0.0000)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 27.6 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: per-set adaptive clip before quantile normalization. The clip is the 99th percentile of |Z| over all 27 columns of the training rows, rounded to the nearest 0.5 and clamped to [2.0, 4.0], then _qnorm and the unchanged 30-map/size-8/100-pass vote_links. Note: the idea's "average the five co-association matrices" half is impossible in this interface — cluster() receives only one feature set per call — so only the per-set clip was implemented.

Result: mean 0.9021 vs best 0.9009 (+0.0012, standard error 0.0012; children better/worse 8/4). Per set: rqa +0.0058, autocorr/spectr/mix unchanged (clips 2.5/3.5), tsfresh unchanged (clip 3.0). The gain is within seed-to-seed noise, so it is not a clear improvement, though it is nonnegative and matches the idea's rationale.

Most likely reason: widening the clip matters only for the heavy-tailed rqa set, whose p99 (~3.6) actually exceeded the old fixed clip of 2.5 and whose extreme values carry task information; in the other sets the quantile-normalized values rarely reach the old clip, so loosening it to 3.0–3.5 changes nothing (guess — not tested). The 0.5-rounding grid and the clamp rarely bind (all sets landed on 2.5–3.5), so most of the effect is simply "rqa gets a wider clip".
