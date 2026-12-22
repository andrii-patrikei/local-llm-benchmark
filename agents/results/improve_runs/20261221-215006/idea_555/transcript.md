# Tighter quantile clip at ±2.0

Replace _qnorm(Ztr, Zte, 2.5) with _qnorm(Ztr, Zte, 2.0) in the cluster function. Keep everything else identical: 30 maps, size 8, 100 passes, vote_links. This clips the quantile-normalized features more aggressively, compressing the tails further. The rest of the pipeline is unchanged.

Why: The features are heavy-tailed (up to 16 sd). Clipping at 2.5 still leaves substantial outlier influence on Manhattan distances between rows and prototypes; 2.0 removes more tail distortion without losing the rank ordering that carries the signal.

## run_python List working folder contents

```python
import os
print(os.listdir('.'))
```

```
script: scripts/step01.py
exit code: 0   time: 0.03 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']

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

## read_file movement_lab.py

```
"""movement_lab: the real problem behind this project, small enough for agents.

81 children did 7 movement tasks with a motion sensor on the back (crawling twice): 648
segments. Patrikei et al. (2026), Acta Gymnica 56, e2026.004, described every segment by
27 features, in five versions (feature sets), trained a 5x5 self-organizing map on them
WITHOUT the task labels and cut the map into 7 groups. The better the groups match the
tasks for children the map has never seen, the better the method.

A method is a function that never sees a label:

    cluster(Ztr, Zte, seed) -> (group of each training row, group of each test row)

with at most 7 different groups (whole numbers from 0). score() names each group after its
most frequent task among the TRAINING children and counts the hits on the test children.

Only 54 children are in data/movement_dev.npz. The other 27 are kept apart for a final
test. train_map() draws its random numbers like R, so a seed gives the same map as the R
code of github.com/andrii-patrikei/movement_classification_v2026.

    from movement_lab import score, robust_map
    print(score(robust_map, seeds=range(3)))
"""
import multiprocessing
import os

import numpy as np

import som_core

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = ("rqa", "autocorr", "spectr", "mix", "tsfresh")
TASKS = {1: "shuttle run", 2: "crawling", 3: "cone shuffle run", 4: "ring collection run",
         5: "position change drill", 6: "hoops passing", 7: "bench jumping"}
GROUPS = 7


# data ---------------------------------------------------------------------------------

... [9929 characters cut] ...
e).argmin(1)]


METHODS = {f.__name__: f for f in (classical_map, robust_map, robust_links, vote_links, kmeans_7, spectral_7)}


# scoring ------------------------------------------------------------------------------
def name_groups(groups, y):
    """The most frequent task of every group (ties: the lower number)."""
    T = np.zeros((int(max(groups)) + 1, 8), int)
    np.add.at(T, (groups, y), 1)
    return T[:, 1:].argmax(1) + 1


def hits(gtr, gte, ytr, yte):
    """True for every test row whose group carries its task's name."""
    gtr, gte = np.asarray(gtr).astype(int), np.asarray(gte).astype(int)
    if len(gtr) != len(ytr) or len(gte) != len(yte):
        raise ValueError("cluster() must return one group for every row")
    if len(set(gtr) | set(gte)) > GROUPS or min(gtr.min(), gte.min()) < 0:
        raise ValueError(f"at most {GROUPS} groups, numbered from 0")
    name = np.append(name_groups(gtr, ytr), np.zeros(GROUPS, int))     # a group without training rows is wrong
    return name[np.minimum(gte, len(name) - 1)] == yte


def score(cluster, sets=SETS, seeds=range(3), k=9, jobs=None):
    """Share of segments of unseen children that get the right task, one value per set and
    the mean. Every seed deals the 54 children to k new folds. Uses `jobs` processes
    (default: the environment variable SOM_THREADS, else 1). The rows lie in task order:
    a method must never use row numbers."""
    global _work
    data = {s: load(s) for s in sets}

    def work(part):
        s, seed, te = part
        X, y, _ = data[s]
        tr = np.setdiff1d(np.arange(len(y)), te)
        return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
    parts = [(s, seed, te) for s in sets for seed in seeds for te in folds(data[s][2], seed, k)]
    jobs = min(jobs or int(os.environ.get("SOM_THREADS", 1)), len(parts))
    if jobs > 1 and hasattr(os, "fork"):
        _work = work                                 # a forked process finds it without pickling
        with multiprocessing.get_context("fork").Pool(jobs) as pool:
            ok = pool.map(_run_part, parts, chunksize=1)
    else:
        ok = [work(p) for p in parts]
    out = {s: float(np.concatenate([h for h, p in zip(ok, parts) if p[0] == s]).mean()) for s in sets}
    out["mean"] = float(np.mean([out[s] for s in sets]))
    return out


_work = None


def _run_part(part):
    return _work(part)

```

## run_python Sanity check clip 2.0 vs 2.5 on autocorr seed 1 fold 0

```python
import numpy as np, time, math
from movement_lab import score

# Build the candidate cluster (clip 2.0) and the baseline (clip 2.5) for a quick sanity check.
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster20(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.0)
    from movement_lab import vote_links
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

# quick: one set, one seed
from movement_lab import load, standardize, folds, hits
X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
t0 = time.time()
gtr, gte = cluster20(*standardize(X[tr], X[te]), 1)
print("clip2.0 time", round(time.time()-t0,1), "n_groups", len(set(gtr)|set(gte)))
print("acc2.0", hits(gtr, gte, y[tr], y[te]).mean())
t0 = time.time()
gtr, gte = best.cluster(*standardize(X[tr], X[te]), 1)
print("clip2.5 time", round(time.time()-t0,1), "n_groups", len(set(gtr)|set(gte)))
print("acc2.5", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step02.py
exit code: 0   time: 4.18 s
--- stdout ---
clip2.0 time 2.1 n_groups 7
acc2.0 0.9375
clip2.5 time 2.0 n_groups 7
acc2.5 0.9375

```

## run_python Compare clip 2.0 vs 2.5 over 5 seeds on autocorr and mix

```python
import numpy as np, time, math
from movement_lab import score
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

from movement_lab import vote_links
def cluster20(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.0)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

for s in ("autocorr", "mix"):
    a = score(cluster20, sets=(s,), seeds=range(5))
    b = score(best.cluster, sets=(s,), seeds=range(5))
    print(s, "clip2.0", round(a[s],4), "clip2.5", round(b[s],4))
```

```
script: scripts/step03.py
exit code: None   time: 120.04 s
--- stdout ---
autocorr clip2.0 0.8986 clip2.5 0.8986

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python Check number of cores available for parallel scoring

```python
import os
print("cpus:", os.cpu_count())
```

```
script: scripts/step04.py
exit code: 0   time: 0.02 s
--- stdout ---
cpus: 32

```

## run_python Compare clips on tsfresh, mix, rqa with 5 seeds, parallel jobs

```python
import numpy as np, math
from movement_lab import score, vote_links
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster20(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.0)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

for s in ("tsfresh", "mix", "rqa"):
    a = score(cluster20, sets=(s,), seeds=range(5), jobs=16)
    b = score(best.cluster, sets=(s,), seeds=range(5), jobs=16)
    print(s, "clip2.0", round(a[s],4), "clip2.5", round(b[s],4))
```

```
script: scripts/step05.py
exit code: 0   time: 49.15 s
--- stdout ---
tsfresh clip2.0 0.9722 clip2.5 0.9685
mix clip2.0 0.9866 clip2.5 0.9875
rqa clip2.0 0.6542 clip2.5 0.6569

```

## score Tighter quantile clip at ±2.0 instead of ±2.5, everything else identical (30 maps, size 8, 100 passes)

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
    Ztr, Zte = _qnorm(Ztr, Zte, 2.0)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8993, best so far 0.9009 on the same seeds: -0.0016 (standard error 0.0016; children better / worse: 13 / 16)
  rqa       0.6458  (-0.0081)
  autocorr  0.9016  (+0.0023)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9722  (-0.0012)
time 26.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed change: quantile-normalized features clipped at ±2.0 instead of ±2.5, with everything else identical (30 voting maps, size 8, 100 passes, vote_links).

Pre-check on 5 seeds per set (run_python): autocorr identical (0.8986 both), tsfresh +0.004, mix -0.001, rqa -0.003 — all within seed noise and in different directions.

Official scorer: mean 0.8993 vs best 0.9009, i.e. -0.0016 with standard error 0.0016; 13 children better, 16 worse. Per set: rqa -0.008, autocorr +0.002, spectr -0.001, mix 0.000, tsfresh -0.001. The tighter clip is, at best, neutral and slightly worse overall.

Most likely reason: with N=432 training rows the quantile table only reaches ~±3.2, so clipping at 2.0 vs 2.5 touches only the outermost ~10 rows per column (~2% of rows); the rank ordering that carries the signal is unchanged, so the Manhattan distances between rows and prototypes barely change. The heavy-tail distortion that 2.5 left behind is apparently already harmless, and the small negative delta is mostly noise (guess: the few clipped rows in rqa, the weakest set, may occasionally lose a discriminative tail value).

Verdict: not an improvement; keep the original ±2.5 clip.
