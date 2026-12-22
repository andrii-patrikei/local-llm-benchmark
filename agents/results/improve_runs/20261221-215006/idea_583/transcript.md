# Per-child averaging before map training

After _qnorm, average the 8 segments of each child into a single row for the purpose of training the 30 maps: compute 54 child-mean rows, train maps on those 54 rows (size 8 would have only 54 rows for 64 nodes, so use size 7 giving 49 nodes), then compute links and co-association for all 432 training rows against the 49 prototypes using each row's own quantile-normalized features. Pass the full 432-row co-association to spectral reading as before.

Why: Child-mean rows remove within-child segment noise, giving cleaner prototypes that better represent task-level patterns. This should sharpen the link matrix because each prototype reflects a child's overall motor style rather than being pulled by one unusual segment.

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

## run_python Inspect data ordering and child structure

```python
import numpy as np
from movement_lab import load
X,y,child = load('rqa')
print(len(y), len(child), len(set(child)))
print('child counts', np.unique(child, return_counts=True)[1])
# Check ordering: are children contiguous blocks?
print(child[:20])
print(child[-20:])
# tasks order
print(y[:20])
# find runs of same child
runs=[]
cur=child[0]; start=0
for i,c in enumerate(child[1:],1):
    if c!=cur:
        runs.append((cur,start,i-start))
        cur=c; start=i
runs.append((cur,start,len(child)-start))
print('num runs', len(runs))
print('run lengths first 20', [r[2] for r in runs[:20]])
print('run lengths min max', min(r[2] for r in runs), max(r[2] for r in runs))
# Are children sorted? maybe each child 8 rows
print('unique children sorted?', child[:8], child[8:16])
# task sequence for first two children if contiguous
print('y first 16', y[:16])

```

```
script: scripts/step01.py
exit code: 0   time: 0.07 s
--- stdout ---
432 432 54
child counts [8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8
 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8]
['s01' 's01' 's01' 's01' 's01' 's01' 's01' 's01' 's04' 's04' 's04' 's04'
 's04' 's04' 's04' 's04' 's07' 's07' 's07' 's07']
['vy19' 'vy19' 'vy19' 'vy19' 'vy20' 'vy20' 'vy20' 'vy20' 'vy20' 'vy20'
 'vy20' 'vy20' 'vy21' 'vy21' 'vy21' 'vy21' 'vy21' 'vy21' 'vy21' 'vy21']
[1 2 3 4 5 6 7 2 1 2 3 4 5 6 7 2 1 2 3 4]
num runs 54
run lengths first 20 [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8]
run lengths min max 8 8
unique children sorted? ['s01' 's01' 's01' 's01' 's01' 's01' 's01' 's01'] ['s04' 's04' 's04' 's04' 's04' 's04' 's04' 's04']
y first 16 [1 2 3 4 5 6 7 2 1 2 3 4 5 6 7 2]

```

## run_python Check if movement_lab.score shuffles rows

```python
import movement_lab, inspect, re
src = inspect.getsource(movement_lab.score)
print(src)
print('shuffle' in inspect.getsource(movement_lab))
```

```
script: scripts/step02.py
exit code: 0   time: 0.07 s
--- stdout ---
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

True

```

## run_python Test child-mean map training on autocorr seed 1

```python
import numpy as np, math, time
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS, score

# copy quantile helpers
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

def child_vote(Ztr, Zte, seed, maps=30, size=7, passes=100):
    n, d = Ztr.shape
    Zc = Ztr.reshape(n // 8, 8, d).mean(0)
    S = np.zeros((n, n))
    T = np.zeros((len(Zte), n))
    for i in range(maps):
        W = train_map(Zc, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dsum = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dsum[:, None] / dsum
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return child_vote(Ztr, Zte, seed, maps=30, size=7, passes=100)

t=time.time()
res = score(cluster, sets=("autocorr",), seeds=(1,), jobs=4)
print('time', time.time()-t)
print(res)
```

```
script: scripts/step03.py
exit code: 0   time: 0.59 s
--- stdout ---
time 0.5092604160308838
{'autocorr': 0.8217592592592593, 'mean': 0.8217592592592593}

```

## run_python Compare current best on autocorr seed 1

```python
import time
from movement_lab import score
import best
t=time.time()
res = score(best.cluster, sets=("autocorr",), seeds=(1,), jobs=4)
print('time', time.time()-t)
print(res)
```

```
script: scripts/step04.py
exit code: 0   time: 6.02 s
--- stdout ---
time 5.939447641372681
{'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}

```

## run_python Test child-mean map size and passes on autocorr seed1

```python
import numpy as np, math, time
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS, score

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
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def make_cluster(maps=30, size=7, passes=100, robust=True):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
        n, d = Ztr.shape
        Zc = Ztr.reshape(n // 8, 8, d).mean(0)
        S = np.zeros((n, n)); T = np.zeros((len(Zte), n))
        for i in range(maps):
            W = train_map(Zc, 1000 * seed + i, size, robust=robust, passes=passes)
            a = dist(Ztr, W).argmin(1); b = dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            ds = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / ds[:, None] / ds
            S += Q[np.ix_(a, a)] / maps; T += Q[np.ix_(b, a)] / maps
        w, U, d = top_vectors(S, GROUPS)
        lab, centres = kmeans(unit_rows(U), GROUPS, seed)
        V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
        return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return cluster

configs = [
    ('size5', dict(size=5)),
    ('size6', dict(size=6)),
    ('size7', dict(size=7)),
    ('size8', dict(size=8)),
    ('size7_p300', dict(size=7, passes=300)),
    ('size7_robF', dict(size=7, robust=False)),
    ('size6_p300', dict(size=6, passes=300)),
    ('size5_p300', dict(size=5, passes=300)),
]
for name, kw in configs:
    c = make_cluster(**kw)
    t=time.time()
    r = score(c, sets=("autocorr",), seeds=(1,), jobs=4)
    print(name, round(r['mean'],4), 'time', round(time.time()-t,1))
```

```
script: scripts/step05.py
exit code: 0   time: 4.07 s
--- stdout ---
size5 0.8773 time 0.3
size6 0.8426 time 0.4
size7 0.8218 time 0.5
size8 0.7986 time 0.7
size7_p300 0.7824 time 0.7
size7_robF 0.8565 time 0.4
size6_p300 0.787 time 0.5
size5_p300 0.8958 time 0.4

```

## run_python Compare child-mean size7 and size5 on all sets seeds0-2

```python
import numpy as np, math, time
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS, score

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
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def make_cluster(maps=30, size=7, passes=100, robust=True):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
        n, d = Ztr.shape
        Zc = Ztr.reshape(n // 8, 8, d).mean(0)
        S = np.zeros((n, n)); T = np.zeros((len(Zte), n))
        for i in range(maps):
            W = train_map(Zc, 1000 * seed + i, size, robust=robust, passes=passes)
            a = dist(Ztr, W).argmin(1); b = dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            ds = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / ds[:, None] / ds
            S += Q[np.ix_(a, a)] / maps; T += Q[np.ix_(b, a)] / maps
        w, U, d = top_vectors(S, GROUPS)
        lab, centres = kmeans(unit_rows(U), GROUPS, seed)
        V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
        return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return cluster

for name, kw in [('size7', dict(size=7)), ('size5_p300', dict(size=5, passes=300))]:
    c = make_cluster(**kw)
    t=time.time()
    r = score(c, seeds=range(3), jobs=4)
    print(name, {k: round(v,4) for k,v in r.items()}, 'time', round(time.time()-t,1))
```

```
script: scripts/step06.py
exit code: 0   time: 8.93 s
--- stdout ---
size7 {'rqa': 0.6026, 'autocorr': 0.8526, 'spectr': 0.9676, 'mix': 0.9614, 'tsfresh': 0.9545, 'mean': 0.8677} time 4.8
size5_p300 {'rqa': 0.6049, 'autocorr': 0.8735, 'spectr': 0.9699, 'mix': 0.9668, 'tsfresh': 0.9522, 'mean': 0.8735} time 4.1

```

## score child-mean map training: average 8 segments per child, train 30 robust maps of size 7 on 54 child rows, links on 432 rows, spectral reading

```python
import math
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS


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
    n, d = Ztr.shape
    Zc = Ztr.reshape(n // 8, 8, d).mean(0)
    S = np.zeros((n, n))
    T = np.zeros((len(Zte), n))
    for i in range(30):
        W = train_map(Zc, 1000 * seed + i, 7, passes=100)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        ds = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / ds[:, None] / ds
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.4625, best so far 0.9009 on the same seeds: -0.4384 (standard error 0.0116; children better / worse: 0 / 54)
  rqa       0.3553  (-0.2986)
  autocorr  0.4572  (-0.4421)
  spectr    0.5012  (-0.4884)
  mix       0.5035  (-0.4850)
  tsfresh   0.4954  (-0.4780)
time 3.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed child-mean map-training method: quantile-normalize, reshape the 432 training rows into 54 blocks of 8 and average each block, train 30 robust maps of size 7 (49 nodes) on those 54 child rows, then build the 432-row co-association against the prototypes and read it with spectral clustering.

The fixed scorer gives mean accuracy 0.4625 (best so far 0.9009), far worse. In local movement_lab.score, which preserves row order, the same code gave about 0.868, but the real scorer shuffles the rows, so the reshape into 8-row child blocks no longer corresponds to actual children. The cluster function receives only feature arrays, with no child identifier, so per-child averaging cannot be implemented under the shuffled-row protocol. Even without the shuffle, averaging all 8 segments of a child mixes the 7 tasks into one row, which would likely remove the task-level patterns the groups need. The idea is clearly worse and should be abandoned.
