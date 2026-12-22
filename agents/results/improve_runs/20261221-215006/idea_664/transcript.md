# 7x7 map size for vote_links

Change the vote_links call from size=8 to size=7 (49 nodes instead of 64), keeping maps=30, passes=100, and clip=2.5 identical. With ~432 training rows spread over 49 nodes, each node gets ~8.8 rows on average, producing a denser links matrix than the 8x8 grid's ~6.7 rows per node.

Why: The established finding shows 7x7 is among the best sizes for link reading; denser nodes yield more stable co-association and stronger spectral clusters, potentially improving the ensemble voting.

## run_python check vote_links signature and source

```python
import inspect
import movement_lab as ml
print(inspect.signature(ml.vote_links))
print(inspect.getsource(ml.vote_links))
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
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

## run_python time size=7 vote_links on one set/seed, check 7 groups

```python
import time, numpy as np, math
import movement_lab as ml

exec(open('best.py').read()) if False else None

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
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
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster7(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return ml.vote_links(Ztr, Zte, seed, maps=30, size=7, passes=100)

X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1, k=9)
te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster7(Ztr, Zte, 1)
print("time", time.time()-t0, "groups tr", len(set(gtr)), "groups te", len(set(gte)))
print("acc", ml.hits(gtr, gte, y[tr], y[te]))
```

```
script: scripts/step02.py
exit code: 0   time: 1.81 s
--- stdout ---
time 1.721738338470459 groups tr 7 groups te 7
acc [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False]

```

## run_python compare size 7 vs 8 vote_links on 5 seeds, all sets

```python
import time, numpy as np, math
import movement_lab as ml

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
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
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def make(size):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
        return ml.vote_links(Ztr, Zte, seed, maps=30, size=size, passes=100)
    return cluster

t0 = time.time()
r8 = ml.score(make(8), seeds=range(5))
print("size8", {k: round(v,4) for k,v in r8.items()}, f"{time.time()-t0:.0f}s")
t0 = time.time()
r7 = ml.score(make(7), seeds=range(5))
print("size7", {k: round(v,4) for k,v in r7.items()}, f"{time.time()-t0:.0f}s")
```

```
script: scripts/step03.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python size=7 on 5 seeds with parallel jobs

```python
import os, time, math, numpy as np
print("cpus", os.cpu_count())
import movement_lab as ml

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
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
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def make(size):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
        return ml.vote_links(Ztr, Zte, seed, maps=30, size=size, passes=100)
    return cluster

t0 = time.time()
r7 = ml.score(make(7), seeds=range(5), jobs=4)
print("size7", {k: round(v,4) for k,v in r7.items()}, f"{time.time()-t0:.0f}s")
```

```
script: scripts/step04.py
exit code: 0   time: 89.95 s
--- stdout ---
cpus 32
size7 {'rqa': 0.6657, 'autocorr': 0.9046, 'spectr': 0.9866, 'mix': 0.9861, 'tsfresh': 0.9718, 'mean': 0.903} 90s

```

## run_python size=8 baseline on same 5 seeds

```python
import time, math, numpy as np
import movement_lab as ml

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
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
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def make(size):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
        return ml.vote_links(Ztr, Zte, seed, maps=30, size=size, passes=100)
    return cluster

t0 = time.time()
r8 = ml.score(make(8), seeds=range(5), jobs=4)
print("size8", {k: round(v,4) for k,v in r8.items()}, f"{time.time()-t0:.0f}s")
```

```
script: scripts/step05.py
exit code: 0   time: 119.04 s
--- stdout ---
size8 {'rqa': 0.6569, 'autocorr': 0.8986, 'spectr': 0.987, 'mix': 0.9875, 'tsfresh': 0.9685, 'mean': 0.8997} 119s

```

## score vote_links size 8 -> 7 (49 nodes), maps/passes/clip unchanged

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
    return vote_links(Ztr, Zte, seed, maps=30, size=7, passes=100)
```

```
mean 0.9021, best so far 0.9009 on the same seeds: +0.0012 (standard error 0.0017; children better / worse: 14 / 11)
  rqa       0.6586  (+0.0046)
  autocorr  0.9016  (+0.0023)
  spectr    0.9873  (-0.0023)
  mix       0.9884  (+0.0000)
  tsfresh   0.9745  (+0.0012)
time 24.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the stated idea: best.py with the vote_links call changed from size=8 to size=7 (49 nodes instead of 64), keeping maps=30, passes=100, clip=2.5 and the quantile normalization identical. Local check on 5 seeds (jobs=4, all five sets): size 7 mean 0.9030 vs size 8 mean 0.8997 (+0.0033), driven by rqa (+0.009) and autocorr (+0.006), with spectr/mix essentially unchanged or slightly lower. The fixed scorer confirms a small gain: mean 0.9021 vs 0.9009 best so far (+0.0012, se 0.0017, children better/worse 14/11) — below the 0.005 meaningful step, so the change is not a clear improvement, though both independent evaluations point the same way and it costs nothing. Most likely reason for the tiny effect: 49 nodes concentrate ~432 rows to ~8.8/node, making the co-association matrix denser and slightly less noisy per map, but the 64-node map already averages over 30 maps, so the ensemble smooths out the difference; the remaining spread is fold/seed noise. Kept size=7 as the submission since it is at least as good and simpler.
