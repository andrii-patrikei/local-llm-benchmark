# Rank-transformed features inside map training only

Replace the ±3 clip in the 30 ensemble maps with the empirical-quantile transform (the one that gained +0.0072/+0.0043 when applied to map training), but keep the original clipped features for the test-placement step that vote_links uses. Concretely: apply the per-column CDF → Φ⁻¹ transform to Ztr before passing it to train_map and to the link computation inside vote_links, but use the clipped (not transformed) Zte for the test-side best/second-best node assignment.

Why: The quantile transform helps map training by removing heavy-tail leverage, but the test placement relies on matching test rows to prototype positions — transformed features may shift the test distribution relative to the training prototypes. Keeping clipped features for test placement preserves the distance scale the ensemble was calibrated on.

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
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python Test quantile-transform variant runs on mix, one fold

```python
import numpy as np, time
from statistics import NormalDist
from movement_lab import load, standardize, folds, train_map, links, dist, top_vectors, unit_rows, kmeans

def _rank_transform(Z):
    n = len(Z)
    Zt = np.empty_like(Z)
    nd = NormalDist()
    for j in range(Z.shape[1]):
        x = Z[:, j]
        uniq, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
        start = np.concatenate([[0.0], np.cumsum(counts)[:-1]])
        r = start[inv] + (counts - 1) / 2.0   # 1-based average ranks
        p = (r - 0.5) / n
        Zt[:, j] = np.array([nd.inv_cdf(v) for v in p])
    return Zt

def cluster(Ztr, Zte, seed):
    Zte = np.clip(Zte, -3, 3)
    Ztr = _rank_transform(Ztr)
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("mix")
tr, te = folds(child, 1)
te = np.concatenate(te[:6]); tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
Zt = _rank_transform(Ztr)
print("transform time", time.time() - t0, "range", Zt.min(), Zt.max())
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("cluster time", time.time() - t0)
print("groups tr", np.bincount(gtr), "groups te", np.bincount(gte))
from movement_lab import hits
print("hits", hits(gtr, gte, y[tr], y[te]))
```

```
script: scripts/step01.py
exit code: 1   time: 0.09 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_451/scripts/step01.py", line 38, in <module>
    tr, te = folds(child, 1)
    ^^^^^^
ValueError: too many values to unpack (expected 2, got 9)

```

## run_python Test quantile-transform variant runs on mix, one fold

```python
import numpy as np, time
from statistics import NormalDist
from movement_lab import load, standardize, folds, train_map, links, dist, top_vectors, unit_rows, kmeans, hits

def _rank_transform(Z):
    n = len(Z)
    Zt = np.empty_like(Z)
    nd = NormalDist()
    for j in range(Z.shape[1]):
        x = Z[:, j]
        uniq, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
        start = np.concatenate([[0.0], np.cumsum(counts)[:-1]])
        r = start[inv] + (counts - 1) / 2.0
        p = (r - 0.5) / n
        Zt[:, j] = np.array([nd.inv_cdf(v) for v in p])
    return Zt

def cluster(Ztr, Zte, seed):
    Zte = np.clip(Zte, -3, 3)
    Ztr = _rank_transform(Ztr)
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("mix")
fs = folds(child, 1)
te = np.concatenate(fs[:6]); tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
Zt = _rank_transform(Ztr)
print("transform time %.2f s, range %.2f..%.2f" % (time.time() - t0, Zt.min(), Zt.max()))
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("cluster time %.1f s" % (time.time() - t0))
print("groups tr", np.bincount(gtr))
print("hits", hits(gtr, gte, y[tr], y[te]))
```

```
script: scripts/step02.py
exit code: 1   time: 0.09 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_451/scripts/step02.py", line 42, in <module>
    Zt = _rank_transform(Ztr)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_451/scripts/step02.py", line 13, in _rank_transform
    r = start[inv] + (counts - 1) / 2.0
        ~~~~~~~~~~~^~~~~~~~~~~~~~~~~~~~
ValueError: operands could not be broadcast together with shapes (144,) (109,) 

```

## run_python Test quantile-transform variant runs on mix, one fold

```python
import numpy as np, time
from statistics import NormalDist
from movement_lab import load, standardize, folds, train_map, links, dist, top_vectors, unit_rows, kmeans, hits

def _rank_transform(Z):
    n = len(Z)
    Zt = np.empty_like(Z)
    nd = NormalDist()
    for j in range(Z.shape[1]):
        x = Z[:, j]
        uniq, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
        start = np.concatenate([[0.0], np.cumsum(counts)[:-1]])
        r = start[inv] + (counts - 1)[inv] / 2.0   # 1-based average ranks per row
        p = (r - 0.5) / n
        Zt[:, j] = np.array([nd.inv_cdf(v) for v in p])
    return Zt

def cluster(Ztr, Zte, seed):
    Zte = np.clip(Zte, -3, 3)
    Ztr = _rank_transform(Ztr)
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("mix")
fs = folds(child, 1)
te = np.concatenate(fs[:6]); tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
Zt = _rank_transform(Ztr)
print("transform time %.2f s, range %.2f..%.2f" % (time.time() - t0, Zt.min(), Zt.max()))
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("cluster time %.1f s" % (time.time() - t0))
print("groups tr", np.bincount(gtr))
print("hits", hits(gtr, gte, y[tr], y[te]))
```

```
script: scripts/step03.py
exit code: 1   time: 0.09 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_451/scripts/step03.py", line 42, in <module>
    Zt = _rank_transform(Ztr)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_451/scripts/step03.py", line 15, in _rank_transform
    Zt[:, j] = np.array([nd.inv_cdf(v) for v in p])
                         ~~~~~~~~~~^^^
  File "/usr/lib/python3.14/statistics.py", line 1283, in inv_cdf
    raise StatisticsError('p must be in the range 0.0 < p < 1.0')
statistics.StatisticsError: p must be in the range 0.0 < p < 1.0

```

## run_python Debug rank transform p range

```python
import numpy as np
from movement_lab import load, standardize, folds
X, y, child = load("mix")
fs = folds(child, 1)
te = np.concatenate(fs[:6]); tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
x = Ztr[:, 0]
uniq, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
print(inv.shape, counts.shape, x.shape)
start = np.concatenate([[0.0], np.cumsum(counts)[:-1]])
r = start[inv] + (counts - 1)[inv] / 2.0
p = (r - 0.5) / len(x)
print(p.min(), p.max(), np.isnan(p).sum())
bad = np.where((p <= 0) | (p >= 1))[0]
print("bad rows", bad[:10], x[bad[:10]])
```

```
script: scripts/step04.py
exit code: 0   time: 0.08 s
--- stdout ---
(144,) (109,) (144,)
0.04513888888888889 0.9895833333333334 0
bad rows [] []

```

## run_python Find which column gives bad p

```python
import numpy as np
from movement_lab import load, standardize, folds
X, y, child = load("mix")
fs = folds(child, 1)
te = np.concatenate(fs[:6]); tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
for j in range(Ztr.shape[1]):
    x = Ztr[:, j]
    uniq, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    start = np.concatenate([[0.0], np.cumsum(counts)[:-1]])
    r = start[inv] + (counts - 1)[inv] / 2.0
    p = (r - 0.5) / len(x)
    if p.min() <= 0 or p.max() >= 1 or np.isnan(p).any():
        print(j, p.min(), p.max(), np.isnan(x).sum(), counts[:5])
print("checked all")
```

```
script: scripts/step05.py
exit code: 0   time: 0.09 s
--- stdout ---
1 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
2 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
3 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
4 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
5 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
6 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
7 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
8 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
9 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
10 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
11 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
12 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
13 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
14 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
15 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
16 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
17 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
18 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
19 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
20 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
21 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
22 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
23 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
24 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
25 -0.003472222222222222 0.9895833333333334 0 [1 1 1 1 1]
26 -0.003472222222222222 0.9895833333333334 0 [ 1  8  9 13  1]
checked all

```

## run_python Test fixed rank transform variant on mix, one fold

```python
import numpy as np, time
from statistics import NormalDist
from movement_lab import load, standardize, folds, train_map, links, dist, top_vectors, unit_rows, kmeans, hits

def _rank_transform(Z):
    n = len(Z)
    Zt = np.empty_like(Z)
    nd = NormalDist()
    for j in range(Z.shape[1]):
        x = Z[:, j]
        uniq, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
        start = np.concatenate([[0.0], np.cumsum(counts)[:-1]])
        r = start[inv] + (counts + 1)[inv] / 2.0   # 1-based average ranks
        p = (r - 0.5) / n
        Zt[:, j] = np.array([nd.inv_cdf(v) for v in p])
    return Zt

def cluster(Ztr, Zte, seed):
    Zte = np.clip(Zte, -3, 3)
    Ztr = _rank_transform(Ztr)
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("mix")
fs = folds(child, 1)
te = np.concatenate(fs[:6]); tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
Zt = _rank_transform(Ztr)
print("transform time %.2f s, range %.2f..%.2f" % (time.time() - t0, Zt.min(), Zt.max()))
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("cluster time %.1f s" % (time.time() - t0))
print("groups tr", np.bincount(gtr))
print("hits", hits(gtr, gte, y[tr], y[te]))
```

```
script: scripts/step06.py
exit code: 0   time: 0.92 s
--- stdout ---
transform time 0.00 s, range -2.70..2.70
cluster time 0.8 s
groups tr [23 15 28 13 19 27 19]
hits [ True  True False  True  True  True  True  True  True  True False  True
  True  True  True  True  True  True False  True  True  True  True  True
  True  True False  True  True  True  True  True  True  True False  True
  True  True  True  True  True  True False  True  True  True  True  True
  True  True False  True  True  True  True  True  True  True False  True
  True  True  True  True  True  True False  True  True  True  True  True
  True  True False  True  True False  True  True  True  True False  True
  True  True  True  True  True  True False  True  True  True  True  True
  True  True False  True  True  True  True  True  True  True False  True
  True  True  True  True  True  True False  True  True  True False False
  True  True False  True  True  True  True  True  True  True False  True
  True False  True  True  True  True False  True  True  True  True  True
  True  True False  True False  True  True  True  True  True False  True
  True  True  True  True  True  True False  True  True False  True  True
  True  True False  True  True  True  True  True  True  True False  True
  True  True  True  True  True  True False  True  True  True  True  True
  True  True False  True  True  True  True  True  True  True False  True
  True  True  True  True  True  True False  True  True  True  True  True
  True  True False  True  True False  True  True  True  True False  True
  True  True  True  True  True  True False  True  True  True  True  True
  True  True False  True  True  True  True  True  True  True False  True
  True  True  True  True  True  True False  True  True  True  True  True
  True  True False  True  True  True  True  True  True  True False  True
  True  True  True  True  True  True False  True  True  True  True  True]

```

## score Rank-transformed Ztr inside the 30-map ensemble training and link computation; clipped Zte kept for test placement

```python
import numpy as np
from statistics import NormalDist
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans


def _rank_transform(Z):
    """Per-column empirical CDF -> normal quantiles (average ranks for ties)."""
    n = len(Z)
    Zt = np.empty_like(Z)
    nd = NormalDist()
    for j in range(Z.shape[1]):
        x = Z[:, j]
        uniq, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
        start = np.concatenate([[0.0], np.cumsum(counts)[:-1]])
        r = start[inv] + (counts + 1)[inv] / 2.0      # 1-based average ranks
        p = (r - 0.5) / n
        Zt[:, j] = np.array([nd.inv_cdf(v) for v in p])
    return Zt


def cluster(Ztr, Zte, seed):
    Zte = np.clip(Zte, -3, 3)
    Ztr = _rank_transform(Ztr)
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8847, best so far 0.8944 on the same seeds: -0.0097 (standard error 0.0041; children better / worse: 14 / 32)
  rqa       0.5845  (-0.0532)
  autocorr  0.9062  (+0.0000)
  spectr    0.9838  (+0.0023)
  mix       0.9803  (+0.0023)
  tsfresh   0.9688  (+0.0000)
time 28.0 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the idea: replaced the ±3 clip of Ztr with a per-column empirical-quantile (rank → Φ⁻¹, average ranks for ties) transform applied only inside the 30-map ensemble — map training, link computation, and the S/T similarity matrices — while keeping the clipped Zte for the test-side best-node assignment and the final test placement. Re-implemented vote_links' loop since the module function cannot be split. Scored on 5 seeds, all five sets: mean 0.8847 vs best 0.8944, i.e. −0.0097 (SE 0.0041; better on 14 children, worse on 32). Per set: rqa −0.0532, autocorr 0.000, spectr +0.002, mix +0.002, tsfresh 0.000. Clearly worse overall, so stopped without rescue. Most likely reason: the transform removes heavy-tail leverage that the map/prototype distances relied on, and the mismatch between transformed training prototypes and clipped test rows distorts the test placement; on the weak, coarse/discrete rqa features (many ties) the quantile mapping changes the distance scale most and loses the most accuracy (guess — not tested directly). The small gains on spectr/mix suggest the transform does help training slightly, but not enough to offset the rqa damage.
