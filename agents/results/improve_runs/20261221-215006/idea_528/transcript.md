# Train maps on random row subsets at 90%

For each of the 30 maps, instead of training on all 432 rows, randomly select 389 rows (90% of 432) without replacement using a seed offset of seed*100+m. Train the 8x8 map on these 389 rows with 100 passes. For the co-association matrix, fill missing rows with zeros, then average across all 30 maps. Use the same spectral reading and test placement as current best. The 90% subsample rate is gentler than the 80% already tried, adding diversity without excessive noise.

Why: A 90% subsample is mild enough to preserve per-map quality while adding ensemble diversity; the 80% trial failed due to too much data loss, so the smaller perturbation may land in the sweet spot between diversity and noise.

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

## run_python smoke test: subsampled vote_links runs, timing, 7 groups

```python
import math, time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS, load, standardize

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

def cluster_sub(Ztr, Zte, seed, maps=30, size=8, passes=100, frac=0.9):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N = len(Ztr); n = int(round(frac * N))
    S = np.zeros((N, N)); T = np.zeros((len(Zte), N))
    for i in range(maps):
        rng = np.random.default_rng(seed * 100 + i)
        idx = rng.choice(N, size=n, replace=False)
        Zs = Ztr[idx]
        W = train_map(Zs, 1000 * seed + i, size, passes=passes)
        a = dist(Zs, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Zs, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        Qs = Q[np.ix_(a, a)]
        S[np.ix_(idx, idx)] += Qs / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
tr = np.arange(len(y))[:400]  # arbitrary split for a smoke test
te = np.arange(400, len(y))
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster_sub(Ztr, Zte, 1)
print("time", time.time() - t0, "groups tr:", len(set(gtr.tolist())), "gte:", len(set(gte.tolist())))
```

```
script: scripts/step01.py
exit code: 1   time: 0.16 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_528/scripts/step01.py", line 54, in <module>
    gtr, gte = cluster_sub(Ztr, Zte, 1)
               ~~~~~~~~~~~^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_528/scripts/step01.py", line 43, in cluster_sub
    T += Q[np.ix_(b, a)] / maps
ValueError: operands could not be broadcast together with shapes (32,400) (32,360) (32,400) 

```

## run_python fixed smoke test of subsampled vote_links

```python
import math, time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS, load, standardize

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

def cluster_sub(Ztr, Zte, seed, maps=30, size=8, passes=100, frac=0.9):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N = len(Ztr); n = int(round(frac * N))
    S = np.zeros((N, N)); T = np.zeros((len(Zte), N))
    for i in range(maps):
        rng = np.random.default_rng(seed * 100 + i)
        idx = rng.choice(N, size=n, replace=False)
        Zs = Ztr[idx]
        W = train_map(Zs, 1000 * seed + i, size, passes=passes)
        a = dist(Zs, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Zs, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S[np.ix_(idx, idx)] += Q[np.ix_(a, a)] / maps
        T[:, idx] += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
tr = np.arange(len(y))[:400]
te = np.arange(400, len(y))
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster_sub(Ztr, Zte, 1)
print("time", round(time.time() - t0, 2), "groups tr:", len(set(gtr.tolist())), "gte:", len(set(gte.tolist())))
# quick accuracy check on this arbitrary split (not a real fold)
name = {}
for g in set(gtr.tolist()):
    rows = np.where(gtr == g)[0]
    name[g] = np.bincount(y[tr][rows], minlength=8)[1:].argmax() + 1
print("acc on arbitrary split:", np.mean([name[g] == y[t] for g, t in zip(gte, te)]))
```

```
script: scripts/step02.py
exit code: 0   time: 2.05 s
--- stdout ---
time 1.97 groups tr: 7 gte: 7
acc on arbitrary split: 0.8125

```

## run_python compare subsampled vs current best on autocorr, seed 1

```python
import time
import numpy as np
from movement_lab import score, vote_links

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

def cluster_sub(Ztr, Zte, seed, maps=30, size=8, passes=100, frac=0.9):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N = len(Ztr); n = int(round(frac * N))
    S = np.zeros((N, N)); T = np.zeros((len(Zte), N))
    for i in range(maps):
        rng = np.random.default_rng(seed * 100 + i)
        idx = rng.choice(N, size=n, replace=False)
        Zs = Ztr[idx]
        W = train_map(Zs, 1000 * seed + i, size, passes=passes)
        a = dist(Zs, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Zs, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S[np.ix_(idx, idx)] += Q[np.ix_(a, a)] / maps
        T[:, idx] += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS

def best_cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

t0 = time.time()
print("sub  :", score(cluster_sub, sets=("autocorr",), seeds=(1,)))
print("best :", score(best_cluster, sets=("autocorr",), seeds=(1,)))
print("total time", round(time.time() - t0, 1))
```

```
script: scripts/step03.py
exit code: 1   time: 0.11 s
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
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_528/movement_lab.py", line 326, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_528/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
                 ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/
... [364 characters cut] ...
~~~~~~~~~~~^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_528/scripts/step03.py", line 6, in _quantile_table
    tab = np.empty(N); s2 = math.sqrt(2.0)
                            ^^^^
NameError: name 'math' is not defined. Did you forget to import 'math'?
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_528/scripts/step03.py", line 55, in <module>
    print("sub  :", score(cluster_sub, sets=("autocorr",), seeds=(1,)))
                    ~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_528/movement_lab.py", line 314, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
NameError: name 'math' is not defined

```

## run_python compare subsampled vs best on autocorr seed 1, jobs=1 to avoid fork issues

```python
import math, time
import numpy as np
from movement_lab import score, vote_links, train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS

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

def cluster_sub(Ztr, Zte, seed, maps=30, size=8, passes=100, frac=0.9):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N = len(Ztr); n = int(round(frac * N))
    S = np.zeros((N, N)); T = np.zeros((len(Zte), N))
    for i in range(maps):
        rng = np.random.default_rng(seed * 100 + i)
        idx = rng.choice(N, size=n, replace=False)
        Zs = Ztr[idx]
        W = train_map(Zs, 1000 * seed + i, size, passes=passes)
        a = dist(Zs, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Zs, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S[np.ix_(idx, idx)] += Q[np.ix_(a, a)] / maps
        T[:, idx] += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def best_cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

t0 = time.time()
print("sub  :", score(cluster_sub, sets=("autocorr",), seeds=(1,), jobs=1))
print("best :", score(best_cluster, sets=("autocorr",), seeds=(1,), jobs=1))
print("total time", round(time.time() - t0, 1))
```

```
script: scripts/step04.py
exit code: 0   time: 34.59 s
--- stdout ---
sub  : {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}
best : {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}
total time 34.5

```

## score vote_links with each of 30 maps trained on a random 90% row subset; co-association zeros for absent rows

```python
import math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS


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
    N = len(Ztr)
    n = int(round(0.9 * N))
    maps, size, passes = 30, 8, 100
    S = np.zeros((N, N))
    T = np.zeros((len(Zte), N))
    for i in range(maps):
        rng = np.random.default_rng(seed * 100 + i)
        idx = rng.choice(N, size=n, replace=False)
        Zs = Ztr[idx]
        W = train_map(Zs, 1000 * seed + i, size, passes=passes)
        a = dist(Zs, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Zs, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S[np.ix_(idx, idx)] += Q[np.ix_(a, a)] / maps
        T[:, idx] += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9007, best so far 0.9009 on the same seeds: -0.0002 (standard error 0.0018; children better / worse: 10 / 13)
  rqa       0.6586  (+0.0046)
  autocorr  0.8970  (-0.0023)
  spectr    0.9873  (-0.0023)
  mix       0.9861  (-0.0023)
  tsfresh   0.9745  (+0.0012)
time 24.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the specified idea: a replica of the current best vote_links ensemble (30 robust 8x8 maps, 100 passes, quantile-normalized features at clip 2.5, spectral co-association reading, per-row test placement) where each map is trained on a random 90% row subset (389 of 432 rows, seed offset seed*100+m); co-association contributions from the 43 excluded rows are zero, and the matrices are averaged over the 30 maps. Smoke-tested on autocorr/seed 1 (runs in ~2 s, 7 groups, identical accuracy to the best there). Full score on 5 seeds, all five sets: mean 0.9007 vs best 0.9009, difference -0.0002 with standard error 0.0018 — pure noise. Per-set changes are all tiny and mixed (rqa +0.0046, tsfresh +0.0012, autocorr/spectr/mix -0.0023). Most likely reason: the co-association ensemble is already highly redundant — 30 maps on the same data agree closely, so the extra diversity from a mild 10% subsample is small, while the lost rows slightly weaken each map's link matrix and the zero-filled entries leave some rows with less evidence; the two effects cancel. The 80% failure was not only about data loss but about ensemble redundancy: subsampling at any rate does not add enough independent information to move the mean. Not pursued further.
