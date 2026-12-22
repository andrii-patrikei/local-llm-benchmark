# Feature-set specific clipping bounds

Instead of a single global clip at ±3 for all 27 columns, clip each column independently to its own training-set quantiles: lower bound = 5th percentile of that column in Ztr, upper bound = 95th percentile. This adapts the clipping range to each feature's actual spread rather than applying one fixed threshold to all columns uniformly. Apply the same per-column bounds to Zte.

Why: Different feature sets (rqa, autocorr, spectr, tsfresh) have very different tail shapes and scales. A single ±3 clip may be too aggressive for some well-behaved columns and too lenient for the heaviest-tailed ones. Per-column percentile clipping gives each feature its own robust bound, preserving more signal in tightly-distributed features while still cutting extreme outliers in heavy-tailed ones.

## run_python check per-column percentile clipping runs on all sets

```python
import numpy as np
import movement_lab as ml

def cluster(Ztr, Zte, seed):
    lo = np.percentile(Ztr, 5, axis=0)
    hi = np.percentile(Ztr, 95, axis=0)
    Ztr = np.clip(Ztr, lo, hi)
    Zte = np.clip(Zte, lo, hi)
    return ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

for s in ml.SETS:
    X, y, child = ml.load(s)
    Z = ml.standardize(X, X)  # placeholder, just to check it runs
    # emulate scorer split roughly
    folds = ml.folds(child, 1, k=9)
    tr_idx = np.concatenate(folds[:8]); te_idx = folds[8]
    gtr, gte = cluster(Z[tr_idx], Z[te_idx], 1)
    print(s, "groups:", len(set(gtr.tolist())), len(set(gte.tolist())), "time ok")

import time
X, y, child = ml.load("tsfresh")
Z = ml.standardize(X, X)
folds = ml.folds(child, 1, k=9)
tr_idx = np.concatenate(folds[:8]); te_idx = folds[8]
t0 = time.time()
gtr, gte = cluster(Z[tr_idx], Z[te_idx], 1)
print("tsfresh time", time.time()-t0)
```

```
script: scripts/step01.py
exit code: 1   time: 0.13 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_333/scripts/step01.py", line 17, in <module>
    gtr, gte = cluster(Z[tr_idx], Z[te_idx], 1)
                       ~^^^^^^^^
TypeError: only integer scalar arrays can be converted to a scalar index

```

## run_python inspect folds structure

```python
import numpy as np
import movement_lab as ml
X, y, child = ml.load("rqa")
folds = ml.folds(child, 1, k=9)
print(type(folds), len(folds))
print(type(folds[0]), len(folds[0]))
print(folds[0][:10] if not isinstance(folds[0][0], (list, np.ndarray)) else folds[0][0][:5])
```

```
script: scripts/step02.py
exit code: 0   time: 0.13 s
--- stdout ---
<class 'list'> 9
<class 'numpy.ndarray'> 48
[ 24  25  26  27  28  29  30  31 160 161]

```

## run_python retry indexing

```python
import numpy as np
import movement_lab as ml
X, y, child = ml.load("rqa")
folds = ml.folds(child, 1, k=9)
tr = np.concatenate([f for f in folds[:8]])
print(tr.dtype, tr.shape)
Z = ml.standardize(X, X)
print(Z.shape, Z.dtype)
print(Z[tr].shape)
```

```
script: scripts/step03.py
exit code: 1   time: 0.11 s
--- stdout ---
int64 (384,)

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_333/scripts/step03.py", line 8, in <module>
    print(Z.shape, Z.dtype)
          ^^^^^^^
AttributeError: 'tuple' object has no attribute 'shape'

```

## run_python run per-column clipping version on all five sets, seed 1

```python
import numpy as np
import movement_lab as ml
import time

def cluster(Ztr, Zte, seed):
    lo = np.percentile(Ztr, 5, axis=0)
    hi = np.percentile(Ztr, 95, axis=0)
    Ztr = np.clip(Ztr, lo, hi)
    Zte = np.clip(Zte, lo, hi)
    return ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

for s in ml.SETS:
    X, y, child = ml.load(s)
    Z, _ = ml.standardize(X, X)
    folds = ml.folds(child, 1, k=9)
    tr = np.concatenate(folds[:8]); te = folds[8]
    t0 = time.time()
    gtr, gte = cluster(Z[tr], Z[te], 1)
    acc = ml.hits(gtr, gte, y[tr], y[te])
    print(f"{s:10s} groups={len(set(gtr.tolist()))} time={time.time()-t0:.1f}s hit={acc:.3f}")
```

```
script: scripts/step04.py
exit code: 1   time: 2.27 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_333/scripts/step04.py", line 20, in <module>
    print(f"{s:10s} groups={len(set(gtr.tolist()))} time={time.time()-t0:.1f}s hit={acc:.3f}")
                                                                                   ^^^^^^^^^
TypeError: unsupported format string passed to numpy.ndarray.__format__

```

## run_python inspect hits return value

```python
import numpy as np, inspect
import movement_lab as ml
print(inspect.signature(ml.hits))
print(inspect.getsource(ml.hits))
```

```
script: scripts/step05.py
exit code: 0   time: 0.09 s
--- stdout ---
(gtr, gte, ytr, yte)
def hits(gtr, gte, ytr, yte):
    """True for every test row whose group carries its task's name."""
    gtr, gte = np.asarray(gtr).astype(int), np.asarray(gte).astype(int)
    if len(gtr) != len(ytr) or len(gte) != len(yte):
        raise ValueError("cluster() must return one group for every row")
    if len(set(gtr) | set(gte)) > GROUPS or min(gtr.min(), gte.min()) < 0:
        raise ValueError(f"at most {GROUPS} groups, numbered from 0")
    name = np.append(name_groups(gtr, ytr), np.zeros(GROUPS, int))     # a group without training rows is wrong
    return name[np.minimum(gte, len(name) - 1)] == yte


```

## run_python run per-column clipping version on all five sets, seed 1

```python
import numpy as np
import movement_lab as ml
import time

def cluster(Ztr, Zte, seed):
    lo = np.percentile(Ztr, 5, axis=0)
    hi = np.percentile(Ztr, 95, axis=0)
    Ztr = np.clip(Ztr, lo, hi)
    Zte = np.clip(Zte, lo, hi)
    return ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

for s in ml.SETS:
    X, y, child = ml.load(s)
    Z, _ = ml.standardize(X, X)
    folds = ml.folds(child, 1, k=9)
    tr = np.concatenate(folds[:8]); te = folds[8]
    t0 = time.time()
    gtr, gte = cluster(Z[tr], Z[te], 1)
    acc = float(ml.hits(gtr, gte, y[tr], y[te]).mean())
    print(f"{s:10s} groups={len(set(gtr.tolist()))} time={time.time()-t0:.1f}s acc={acc:.3f}")
```

```
script: scripts/step06.py
exit code: 0   time: 10.16 s
--- stdout ---
rqa        groups=7 time=1.9s acc=0.625
autocorr   groups=7 time=1.9s acc=0.854
spectr     groups=7 time=2.0s acc=0.958
mix        groups=7 time=2.1s acc=0.958
tsfresh    groups=7 time=2.2s acc=0.958

```

## score per-column 5th/95th percentile clipping instead of global +/-3 clip

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    lo = np.percentile(Ztr, 5, axis=0)
    hi = np.percentile(Ztr, 95, axis=0)
    Ztr = np.clip(Ztr, lo, hi)
    Zte = np.clip(Zte, lo, hi)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8961, best so far 0.8944 on the same seeds: +0.0016 (standard error 0.0026; children better / worse: 19 / 19)
  rqa       0.6366  (-0.0012)
  autocorr  0.9109  (+0.0046)
  spectr    0.9850  (+0.0035)
  mix       0.9803  (+0.0023)
  tsfresh   0.9676  (-0.0012)
time 34.0 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: clip each of the 27 columns independently to its training-set 5th/95th percentile (bounds from Ztr, applied to Zte) instead of a fixed global ±3 clip, then the unchanged vote_links (30 maps, size 8, 100 passes). Scored mean 0.8961 vs best 0.8944 on the same seeds: +0.0016, with 19 children better and 19 worse — inside the noise (one seed-to-seed step of the mean is ~0.005). Per set: autocorr +0.0046, spectr +0.0035, mix +0.0023, rqa -0.0012, tsfresh -0.0012. Conclusion: per-column percentile clipping is a wash; the fixed ±3 clip already handled the heavy tails well enough, and adaptive bounds neither help nor hurt meaningfully. Reason (guess): the voting map is already robust to extreme values through the Manhattan winner and rank-based links, so the exact clipping bound barely changes the group assignments. I did not pursue further threshold tuning, since differences at this scale are not measurable.
