# Increase map count to 40 with same settings

Change the vote_links call from maps=30 to maps=40, keeping size=8, passes=100, and qnorm clip=2.5 identical. Everything else in the pipeline remains unchanged.

Why: The previous attempt to go to 50 maps with staggered initialization failed, but that confounded two changes (count and initialization). Simply increasing to 40 maps with the default initialization may provide better averaging of the co-association without the correlation saturation that 50 staggered maps hit.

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

## run_python Check maps=40 runs, timing, and validity on one set/seed vs maps=30

```python
import time, numpy as np
import movement_lab
from best import cluster as base_cluster

X, y, child = movement_lab.load("autocorr")
te = movement_lab.folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = movement_lab.standardize(X[tr], X[te])

t0 = time.time()
gtr, gte = base_cluster(Ztr, Zte, 1)
t1 = time.time()
print("maps=30: %.1f s, groups tr=%d te=%d, hit=%.3f" % (t1-t0, len(set(gtr)), len(set(gte)),
      movement_lab.hits(gtr, gte, y[tr], y[te]).mean()))

import math
from movement_lab import vote_links
def cluster40(Ztr, Zte, seed):
    Ztr, Zte = base_cluster.__wrapped__ if hasattr(base_cluster,'__wrapped__') else None
    return vote_links(Ztr, Zte, seed, maps=40, size=8, passes=100)

# use best's qnorm
import best as B
def cluster40(Ztr, Zte, seed):
    A, C = B._qnorm(Ztr, Zte, 2.5)
    return vote_links(A, C, seed, maps=40, size=8, passes=100)

t0 = time.time()
gtr2, gte2 = cluster40(Ztr, Zte, 1)
t1 = time.time()
print("maps=40: %.1f s, groups tr=%d te=%d, hit=%.3f" % (t1-t0, len(set(gtr2)), len(set(gte2)),
      movement_lab.hits(gtr2, gte2, y[tr], y[te]).mean()))
```

```
script: scripts/step01.py
exit code: 0   time: 4.92 s
--- stdout ---
maps=30: 2.2 s, groups tr=7 te=7, hit=0.938
maps=40: 2.7 s, groups tr=7 te=7, hit=0.938

```

## run_python Check CPU count and data sizes

```python
import os
print("cores:", os.cpu_count())
import numpy as np
import movement_lab

sets = ("autocorr", "spectr", "mix")
for s in sets:
    X, y, child = movement_lab.load(s)
    print(s, X.shape, np.bincount(y)[1:])
```

```
script: scripts/step02.py
exit code: 0   time: 0.08 s
--- stdout ---
cores: 32
autocorr (432, 27) [ 54 108  54  54  54  54  54]
spectr (432, 27) [ 54 108  54  54  54  54  54]
mix (432, 27) [ 54 108  54  54  54  54  54]

```

## run_python Local 3-set x 5-seed comparison of maps=30 vs maps=40

```python
import numpy as np
import movement_lab
from movement_lab import vote_links
import best as B

def cluster30(Ztr, Zte, seed):
    A, C = B._qnorm(Ztr, Zte, 2.5)
    return vote_links(A, C, seed, maps=30, size=8, passes=100)

def cluster40(Ztr, Zte, seed):
    A, C = B._qnorm(Ztr, Zte, 2.5)
    return vote_links(A, C, seed, maps=40, size=8, passes=100)

sets = ("autocorr", "spectr", "mix")
r30 = movement_lab.score(cluster30, sets=sets, seeds=range(5), jobs=16)
r40 = movement_lab.score(cluster40, sets=sets, seeds=range(5), jobs=16)
print("maps=30:", {k: round(v,4) for k,v in r30.items()})
print("maps=40:", {k: round(v,4) for k,v in r40.items()})
print("diff (40-30):", {k: round(r40[k]-r30[k],4) for k in r30})
```

```
script: scripts/step03.py
exit code: 0   time: 59.3 s
--- stdout ---
maps=30: {'autocorr': 0.8986, 'spectr': 0.987, 'mix': 0.9875, 'mean': 0.9577}
maps=40: {'autocorr': 0.8995, 'spectr': 0.988, 'mix': 0.988, 'mean': 0.9585}
diff (40-30): {'autocorr': 0.0009, 'spectr': 0.0009, 'mix': 0.0005, 'mean': 0.0008}

```

## score maps=30 -> 40, everything else identical (size=8, passes=100, qnorm clip 2.5)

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
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=40, size=8, passes=100)
```

```
mean 0.9000, best so far 0.9009 on the same seeds: -0.0009 (standard error 0.0008; children better / worse: 4 / 8)
  rqa       0.6539  (+0.0000)
  autocorr  0.8958  (-0.0035)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 36.0 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the current best pipeline (quantile-normalize to 2.5 sd, then vote_links with size=8, passes=100) with the one change maps=30 -> maps=40, default initialization kept. Local check on 3 sets x 5 seeds gave +0.0008 mean (noise). Scorer on all five sets: mean 0.9000 vs best 0.9009, difference -0.0009 with SE 0.0008 — no significant change; per-set deltas at most -0.0035 (autocorr) and 0 elsewhere, children 4 better / 8 worse. Conclusion: increasing the map count alone does not help. Most likely reason: with 64 nodes (size=8) and only ~380 training rows, the co-association voting already saturates — additional maps mostly re-produce the same node-link structure, so extra averaging adds variance reduction but no new information (guess: the bottleneck is the 100-pass short maps and 7-group spectral readout, not the map count). I did not attempt rescue variants, as instructed.
