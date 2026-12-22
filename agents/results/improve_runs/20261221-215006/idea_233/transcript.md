# Euclidean winners inside robust maps

Build the same 30-map, size=8, passes=100 ensemble, but replace only the winner rule dist(Z, W).argmin(1) with an Euclidean-distance argmin; retain Manhattan distances, the clipped pull, link construction, and voting. Use the resulting maps with read_links and the existing flat vote.

Why: Euclidean winners respond to several moderately discrepant coordinates together, whereas Manhattan winners can be dominated by one coordinate. The robust pull remains unchanged, so this tests the winner without reintroducing outlier sensitivity.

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

## run_python inspect vote_links internals and shapes

```python
import numpy as np
from movement_lab import load, standardize, vote_links, train_map, links, dist

X, y, child = load("autocorr")
tr = np.arange(len(y)) % 7 != 0
te = np.setdiff1d(np.arange(len(y)), tr)
Ztr, Zte = standardize(X[tr], X[te])

# small vote_links to see shapes
import types
src_maps = 2
S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
for i in range(SRC := 2):
    W = train_map(Ztr, 1000 + i, 5, passes=50)
    a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
    print("W", W.shape, "a", a.shape, "b", b.shape, "nuniq", len(np.unique(a)))
    C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1), 1))
    Q = C / d[:, None] / d
    S += Q[np.ix_(a, a)] / SRC
    T += Q[np.ix_(b, a)] / SRC
print("S", S.shape, "T", T.shape)
```

```
script: scripts/step01.py
exit code: 0   time: 0.2 s
--- stdout ---
W (25, 27) a (370,) b (430,) nuniq 25
W (25, 27) a (370,) b (430,) nuniq 25
S (370, 370) T (430, 370)

```

## run_python confirm best method runs and time it

```python
import numpy as np, time
from movement_lab import load, standardize, vote_links

X, y, child = load("autocorr")
tr = np.arange(len(y)) % 7 != 0
te = np.setdiff1d(np.arange(len(y)), tr)
Ztr, Zte = standardize(X[tr], X[te])

t0 = time.time()
gtr, gte = vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100)
print("vote_links ok", time.time()-t0, "s; groups:", len(set(gtr)|set(gte)))
```

```
script: scripts/step02.py
exit code: 0   time: 2.11 s
--- stdout ---
vote_links ok 2.0106194019317627 s; groups: 7

```

## run_python check exact vote_links source lines

```python
import inspect
from movement_lab import vote_links
src = inspect.getsource(vote_links)
print(src)
```

```
script: scripts/step03.py
exit code: 0   time: 0.14 s
--- stdout ---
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

## run_python compare Euclidean-winner ensemble vs best on autocorr, seed 1

```python
import numpy as np, time
from movement_lab import (load, standardize, vote_links, train_map, links,
                          top_vectors, kmeans, unit_rows, GROUPS, dist, score)

def euclid_vote(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W, manhattan=False).argmin(1)   # Euclidean winner
        b = dist(Zte, W, manhattan=False).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def euclid(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return euclid_vote(Ztr, Zte, seed)

t0 = time.time()
r1 = score(best, sets=("autocorr",), seeds=(1,))
r2 = score(euclid, sets=("autocorr",), seeds=(1,))
print("best    autocorr seed1:", r1["autocorr"], "time", time.time()-t0)
print("euclid  autocorr seed1:", r2["autocorr"])
```

```
script: scripts/step04.py
exit code: 0   time: 19.57 s
--- stdout ---
best    autocorr seed1: 0.8981481481481481 time 19.475746154785156
euclid  autocorr seed1: 0.8981481481481481

```

## run_python measure Manhattan vs Euclidean winner agreement across sets

```python
import numpy as np
from movement_lab import load, standardize, train_map, dist, folds

for s in ("rqa", "autocorr", "spectr", "mix", "tsfresh"):
    X, y, child = load(s)
    te = folds(child, 1, 9)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    W = train_map(Ztr, 1001, 8, passes=100)
    am = dist(Ztr, W).argmin(1)
    ae = dist(Ztr, W, manhattan=False).argmin(1)
    agree_tr = (am == ae).mean()
    bm = dist(Zte, W).argmin(1)
    be = dist(Zte, W, manhattan=False).argmin(1)
    agree_te = (bm == be).mean()
    print(f"{s:9s} winner agreement tr={agree_tr:.3f} te={agree_te:.3f}")
```

```
script: scripts/step05.py
exit code: 0   time: 0.4 s
--- stdout ---
rqa       winner agreement tr=0.857 te=0.625
autocorr  winner agreement tr=0.909 te=0.792
spectr    winner agreement tr=0.904 te=0.896
mix       winner agreement tr=0.872 te=0.750
tsfresh   winner agreement tr=0.924 te=0.833

```

## run_python compare on rqa and tsfresh, seed 1

```python
import numpy as np, time
from movement_lab import (vote_links, train_map, links, top_vectors, kmeans,
                          unit_rows, GROUPS, dist, score)

def euclid_vote(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W, manhattan=False).argmin(1)
        b = dist(Zte, W, manhattan=False).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def euclid(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return euclid_vote(Ztr, Zte, seed)

for s in ("rqa", "tsfresh"):
    t0 = time.time()
    r1 = score(best, sets=(s,), seeds=(1,))
    r2 = score(euclid, sets=(s,), seeds=(1,))
    print(f"{s:8s} best={r1[s]:.4f}  euclid={r2[s]:.4f}  ({time.time()-t0:.0f}s)")
```

```
script: scripts/step06.py
exit code: 0   time: 41.45 s
--- stdout ---
rqa      best=0.6319  euclid=0.6412  (18s)
tsfresh  best=0.9699  euclid=0.9722  (23s)

```

## score 30-map size-8 ensemble with Euclidean row-to-node winners, Manhattan links, same flat vote

```python
import numpy as np
from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, GROUPS, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W, manhattan=False).argmin(1)   # Euclidean winner
        b = dist(Zte, W, manhattan=False).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8894, best so far 0.8944 on the same seeds: -0.0051 (standard error 0.0033; children better / worse: 14 / 28)
  rqa       0.6250  (-0.0127)
  autocorr  0.8993  (-0.0069)
  spectr    0.9803  (-0.0012)
  mix       0.9711  (-0.0069)
  tsfresh   0.9711  (+0.0023)
time 26.4 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the same 30-map, size=8, passes=100 robust-map ensemble as the current best (vote_links), with only the row-to-node winner rule changed from Manhattan argmin to Euclidean argmin; Manhattan links, clipped pull, link construction, node-count diagonal and the flat spectral vote kept identical. Result: scorer mean 0.8894 vs best 0.8944 (difference -0.0051, SE 0.0033; 14 children better / 28 worse), i.e. neutral-to-slightly-worse, with rqa clearly down (-0.0127) and tsfresh flat/up (+0.0023). A local seed-1 check had shown tiny gains on rqa/tsfresh, so the sign is seed-noise dominated. Likely reason: after clipping features to ±3 sd the two winner rules disagree on only 10-40% of rows, and the ensemble's spectral voting smooths those assignment differences away; on heavy-tailed data the Manhattan winner is at least as robust, so Euclidean winners add no signal. (Guess: the slight rqa drop comes from Euclidean winners letting a few large coordinates pull test rows to wrong nodes on the weakest feature set.) Conclusion: the idea does not improve the method; keep the Manhattan-winner ensemble.
