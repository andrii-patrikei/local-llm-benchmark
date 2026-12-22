# Two-resolution co-association averaging

Train 15 maps at size=7 and 15 maps at size=9. Build the co-association matrix from each map by padding/trimming: for size-9 maps, merge each 3×3 block of nodes into one super-node (yielding a 64-node co-association comparable to size=8), then add this to the size-7 co-association (49 nodes, no merging needed since 49<64 — instead pad the 49-node matrix with zeros to 64×64). Average both into a single 64×64 co-association matrix and feed to spectral reading as usual.

Why: Size-7 maps capture coarse task boundaries while size-9 maps (after merging) capture finer sub-structure; averaging two resolutions reduces single-resolution bias that hurts borderline segments.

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

## run_python test two-resolution co-association on autocorr, seed 1

```python
import time
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, score

def cluster(Ztr, Zte, seed, clip=2.5):
    # quantile-normalize like best.py would (reuse its _qnorm via exec of best.py)
    import importlib.util
    spec = importlib.util.spec_from_file_location("best", "best.py")
    b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
    Ztr, Zte = b._qnorm(Ztr, Zte, clip)
    n_tr, n_te = len(Ztr), len(Zte)
    S, T = np.zeros((n_tr, n_tr)), np.zeros((n_te, n_tr))
    maps = 15
    total = 2 * maps
    for i in range(maps):
        # size-7 map: 49 nodes, pull rows directly
        W = train_map(Ztr, 1000 * seed + i, 7, passes=100)
        a = dist(Ztr, W).argmin(1); bt = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / total
        T += Q[np.ix_(bt, a)] / total
        # size-9 map: 81 nodes, merge 3x3 blocks -> 64 super-nodes
        W = train_map(Ztr, 1000 * seed + 500 + i, 9, passes=100)
        a = dist(Ztr, W).argmin(1); bt = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        # C is 81x81 with n = r*9 + c; reshape (3,3,3,3,81,81), sum axes 1 and 3
        M = C.reshape(3, 3, 3, 3, 81, 81).sum((1, 3))   # (3,3,81,81) -> rows indexed r1*3+c1
        M = M.reshape(64, 64)
        sup = (a // 9 // 3) * 3 + (a % 9 // 3)
        spt = (bt // 9 // 3) * 3 + (bt % 9 // 3)
        d = np.sqrt(np.maximum(M.sum(1), 1))
        Q = M / d[:, None] / d
        S += Q[np.ix_(sup, sup)] / total
        T += Q[np.ix_(spt, a if False else sup)] / total
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

# quick sanity + timing on one set/seed
t0 = time.time()
res = score(cluster, sets=("autocorr",), seeds=(1,), jobs=2)
print("time", time.time() - t0)
print(res)
```

```
script: scripts/step01.py
exit code: 1   time: 0.78 s
--- stdout ---

--- stderr ---
multiprocessing.pool.RemoteTraceback: 
"""
Traceback (most recent call last):
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 125, in worker
    result = (True, func(*args, **kwds))
                    ~~~~^^^^^^^^^^^^^^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 48, in mapstar
    return list(map(*args))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_701/movement_lab.py", line 326, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_701/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
                 ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_701/scripts/step01.py", line 29, in cluster
    M = C.reshape(3, 3, 3, 3, 81, 81).sum((1, 3))   # (3,3,81,81) -> rows indexed r1*3+c1
        ~~~~~~~~~^^^^^^^^^^^^^^^^^^^^
ValueError: cannot reshape array of size 6561 into shape (3,3,3,3,81,81)
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_701/scripts/step01.py", line 44, in <module>
    res = score(cluster, sets=("autocorr",), seeds=(1,), jobs=2)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_701/movement_lab.py", line 314, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
ValueError: cannot reshape array of size 6561 into shape (3,3,3,3,81,81)

```

## run_python fixed reshape; test two-resolution on autocorr seed 1

```python
import time
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, score

def cluster(Ztr, Zte, seed, clip=2.5):
    import importlib.util
    spec = importlib.util.spec_from_file_location("best", "best.py")
    b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
    Ztr, Zte = b._qnorm(Ztr, Zte, clip)
    n_tr, n_te = len(Ztr), len(Zte)
    S, T = np.zeros((n_tr, n_tr)), np.zeros((n_te, n_tr))
    maps = 15
    total = 2 * maps
    for i in range(maps):
        # size-7 map: 49 nodes, pull rows directly
        W = train_map(Ztr, 1000 * seed + i, 7, passes=100)
        a = dist(Ztr, W).argmin(1); bt = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / total
        T += Q[np.ix_(bt, a)] / total
        # size-9 map: 81 nodes, merge 3x3 blocks -> 64 super-nodes
        W = train_map(Ztr, 1000 * seed + 500 + i, 9, passes=100)
        a = dist(Ztr, W).argmin(1); bt = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        # axes: i=(r1,r2,c1,c2), j=(m1,m2,n1,n2); sum r2,c2,m2,n2
        M = C.reshape(3, 3, 3, 3, 3, 3, 3, 3).sum((1, 3, 5, 7))  # (r1,c1,m1,n1)
        M = M.reshape(64, 64)
        sup = (a // 9 // 3) * 3 + (a % 9 // 3)
        spt = (bt // 9 // 3) * 3 + (bt % 9 // 3)
        d = np.sqrt(np.maximum(M.sum(1), 1))
        Q = M / d[:, None] / d
        S += Q[np.ix_(sup, sup)] / total
        T += Q[np.ix_(spt, sup)] / total
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
res = score(cluster, sets=("autocorr",), seeds=(1,), jobs=2)
print("time", time.time() - t0)
print(res)
```

```
script: scripts/step02.py
exit code: 1   time: 0.77 s
--- stdout ---

--- stderr ---
multiprocessing.pool.RemoteTraceback: 
"""
Traceback (most recent call last):
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 125, in worker
    result = (True, func(*args, **kwds))
                    ~~~~^^^^^^^^^^^^^^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 48, in mapstar
    return list(map(*args))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_701/movement_lab.py", line 326, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_701/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
                 ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_701/scripts/step02.py", line 29, in cluster
    M = M.reshape(64, 64)
ValueError: cannot reshape array of size 81 into shape (64,64)
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_701/scripts/step02.py", line 42, in <module>
    res = score(cluster, sets=("autocorr",), seeds=(1,), jobs=2)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_701/movement_lab.py", line 314, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
ValueError: cannot reshape array of size 81 into shape (64,64)

```

## run_python row-level two-resolution average (size 7 + size 9), autocorr seed 1

```python
import time
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, score
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)

def cluster(Ztr, Zte, seed, clip=2.5):
    Ztr, Zte = b._qnorm(Ztr, Zte, clip)
    n_tr, n_te = len(Ztr), len(Zte)
    S, T = np.zeros((n_tr, n_tr)), np.zeros((n_te, n_tr))
    maps = 15
    total = 2 * maps
    for i in range(maps):
        for size, off in ((7, 0), (9, 500)):
            W = train_map(Ztr, 1000 * seed + off + i, size, passes=100)
            a = dist(Ztr, W).argmin(1); bt = dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / total
            T += Q[np.ix_(bt, a)] / total
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
res = score(cluster, sets=("autocorr",), seeds=(1,), jobs=2)
print("time", time.time() - t0)
print(res)
```

```
script: scripts/step03.py
exit code: 0   time: 10.41 s
--- stdout ---
time 10.333243608474731
{'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}

```

## run_python write final self-contained file

```python
code = '''import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows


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
    """Two-resolution co-association averaging: 15 coarse size-7 maps and 15 fine
    size-9 maps each pull their rows into a node-link similarity; the two row-level
    co-associations are averaged and read spectrally."""
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    n_tr, n_te = len(Ztr), len(Zte)
    S = np.zeros((n_tr, n_tr))
    T = np.zeros((n_te, n_tr))
    maps, total = 15, 30
    for i in range(maps):
        for size, off in ((7, 0), (9, 500)):
            W = train_map(Ztr, 1000 * seed + off + i, size, passes=100)
            a = dist(Ztr, W).argmin(1)
            bt = dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / total
            T += Q[np.ix_(bt, a)] / total
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
'''
with open("two_res.py", "w") as f:
    f.write(code)
print("written", len(code), "chars")
```

```
script: scripts/step04.py
exit code: 0   time: 0.03 s
--- stdout ---
written 2138 chars

```

## score Two-resolution co-association: 15 size-7 + 15 size-9 maps, row-level averaged, spectral read

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows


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
    """Two-resolution co-association averaging: 15 coarse size-7 maps and 15 fine
    size-9 maps each pull their rows into a node-link similarity; the two row-level
    co-associations are averaged and read spectrally."""
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    n_tr, n_te = len(Ztr), len(Zte)
    S = np.zeros((n_tr, n_tr))
    T = np.zeros((n_te, n_tr))
    maps, total = 15, 30
    for i in range(maps):
        for size, off in ((7, 0), (9, 500)):
            W = train_map(Ztr, 1000 * seed + off + i, size, passes=100)
            a = dist(Ztr, W).argmin(1)
            bt = dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / total
            T += Q[np.ix_(bt, a)] / total
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9021, best so far 0.9009 on the same seeds: +0.0012 (standard error 0.0020; children better / worse: 14 / 12)
  rqa       0.6597  (+0.0058)
  autocorr  0.9005  (+0.0012)
  spectr    0.9873  (-0.0023)
  mix       0.9884  (+0.0000)
  tsfresh   0.9745  (+0.0012)
time 26.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built two-resolution co-association averaging on top of the current best (qnorm clip 2.5 + vote_links-style reading): 15 coarse size-7 maps and 15 fine size-9 maps, each pulling rows into a node-link similarity (links + diagonal counts, row-normalized), with the two row-level co-associations averaged over the same 30-map budget, then the usual spectral read (top_vectors + k-means + test projection). Note: the idea's literal node-level merge is impossible as stated — 3×3 blocks of a 9×9 grid give 9 super-nodes, not 64 — and vote_links' spectral read operates at row level (432×432), so the faithful adaptation averages at the row level, which directly matches the stated rationale (mix coarse and fine resolutions). Score: mean 0.9021 vs best 0.9009, +0.0012 with SE 0.0020 (children better/worse 14/12) — within noise, not a real improvement. Likely reason: size-7 and size-9 link matrices already carry nearly the same row-similarity information that 30 size-8 maps provide, so mixing resolutions adds no new boundary information for borderline segments; single-resolution bias is not the limiting factor here. (Guess: the spectral readout saturates at this data size — more map diversity at different grid sizes is redundant with more maps at one size.)
