# Distance-weighted spectral embedding input

After the 30-map ensemble produces the averaged co-association matrix C (432×432), instead of feeding C directly into spectral reading, multiply C element-wise by a Gaussian kernel of the Manhattan distances in clipped space: K[i,j] = exp(-d(i,j)² / (2σ²)) where σ is the median of all off-diagonal distances. Set C_weighted = C * K. Then apply the same spectral embedding and k-means reading on C_weighted. Test placement remains unchanged.

Why: C already encodes co-association but may merge distant nodes into one group; multiplying by a distance kernel suppresses long-range co-associations that blur task boundaries while preserving strong local links.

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

## run_python Check the kernel-weighted vote_links runs and timing on autocorr

```python
import time, numpy as np
import movement_lab as ml

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    D = ml.dist(Ztr, Ztr)
    sigma = np.median(D[~np.eye(len(Ztr), dtype=bool)])
    K = np.exp(-D**2 / (2*sigma**2))
    S = S * K
    w, U, d = ml.top_vectors(S, ml.GROUPS)
    lab, centres = ml.kmeans(unit_rows(U) if False else ml.unit_rows(U), ml.GROUPS, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, ch = ml.load("autocorr")
folds = ml.folds(ch, 1, 9)
t0 = time.time()
ok = []
for te in folds[:3]:
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = ml.standardize(X[tr], X[te])
    ok.append(ml.hits(*cluster(Ztr, Zte, 1), y[tr], y[te]))
print("3 folds autocorr seed1:", np.mean(ok), "time", time.time()-t0)
```

```
script: scripts/step01.py
exit code: 0   time: 5.8 s
--- stdout ---
3 folds autocorr seed1: 0.9444444444444444 time 5.710778474807739

```

## run_python Compare kernel-weighted S to baseline on 3 sets, seed 1

```python
import time, numpy as np
import movement_lab as ml

def make(weighted, sigma_mult=1.0):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        maps, size, passes = 30, 8, 100
        S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
        for i in range(maps):
            W = ml.train_map(Ztr, 1000*seed+i, size, passes=passes)
            a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
            C = ml.links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / maps
            T += Q[np.ix_(b, a)] / maps
        if weighted:
            D = ml.dist(Ztr, Ztr)
            sigma = sigma_mult*np.median(D[~np.eye(len(Ztr), dtype=bool)])
            S = S * np.exp(-D**2 / (2*sigma**2))
        w, U, d = ml.top_vectors(S, ml.GROUPS)
        lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
        V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
        return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return cluster

base = make(False)
res = {}
for s in ("autocorr", "rqa", "mix"):
    X, y, ch = ml.load(s)
    for seed in (1,):
        for te in ml.folds(ch, seed, 9):
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = ml.standardize(X[tr], X[te])
            for tag, f in (("base", base), ("kern1", make(True)), ("kern0.7", make(True, 0.7)), ("kern1.5", make(True, 1.5))):
                res.setdefault((s, tag), []).append(ml.hits(*f(Ztr, Zte, seed), y[tr], y[te]).mean())
for k, v in res.items():
    print(k, round(np.mean(v), 4))
```

```
script: scripts/step02.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python Faster comparison: base vs kernel on autocorr and mix, seed 1

```python
import time, numpy as np
import movement_lab as ml

def make(weighted, sigma_mult=1.0):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        maps, size, passes = 30, 8, 100
        S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
        for i in range(maps):
            W = ml.train_map(Ztr, 1000*seed+i, size, passes=passes)
            a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
            C = ml.links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / maps
            T += Q[np.ix_(b, a)] / maps
        if weighted:
            D = ml.dist(Ztr, Ztr)
            sigma = sigma_mult*np.median(D[~np.eye(len(Ztr), dtype=bool)])
            S = S * np.exp(-D**2 / (2*sigma**2))
        w, U, d = ml.top_vectors(S, ml.GROUPS)
        lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
        V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
        return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return cluster

res = {}
t0 = time.time()
for s in ("autocorr", "mix"):
    X, y, ch = ml.load(s)
    for te in ml.folds(ch, 1, 9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        for tag, f in (("base", make(False)), ("kern1", make(True)), ("kern1.5", make(True, 1.5))):
            res.setdefault((s, tag), []).append(ml.hits(*f(Ztr, Zte, 1), y[tr], y[te]).mean())
        if time.time()-t0 > 100: break
for k, v in res.items():
    print(k, round(np.mean(v), 4), len(v))
```

```
script: scripts/step03.py
exit code: 0   time: 101.29 s
--- stdout ---
('autocorr', 'base') 0.8981 9
('autocorr', 'kern1') 0.9005 9
('autocorr', 'kern1.5') 0.8981 9
('mix', 'base') 0.9769 9
('mix', 'kern1') 0.9769 9
('mix', 'kern1.5') 0.9769 9

```

## score 30-map ensemble co-association S multiplied by Gaussian kernel of Manhattan distances (sigma=median) before spectral reading

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    D = dist(Ztr, Ztr)
    sigma = np.median(D[~np.eye(len(Ztr), dtype=bool)])
    S = S * np.exp(-D ** 2 / (2 * sigma ** 2))
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8942, best so far 0.8944 on the same seeds: -0.0002 (standard error 0.0013; children better / worse: 10 / 12)
  rqa       0.6366  (-0.0012)
  autocorr  0.9062  (+0.0000)
  spectr    0.9815  (+0.0000)
  mix       0.9780  (+0.0000)
  tsfresh   0.9688  (+0.0000)
time 27.8 s. Score calls left: 2.
```

## run_python Test a much sharper kernel (sigma x 0.5) on the weakest set rqa

```python
import time, numpy as np
import movement_lab as ml

def make(sigma_mult):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        maps, size, passes = 30, 8, 100
        S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
        for i in range(maps):
            W = ml.train_map(Ztr, 1000*seed+i, size, passes=passes)
            a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
            C = ml.links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / maps
            T += Q[np.ix_(b, a)] / maps
        D = ml.dist(Ztr, Ztr)
        sigma = sigma_mult*np.median(D[~np.eye(len(Ztr), dtype=bool)])
        S = S * np.exp(-D**2 / (2*sigma**2))
        w, U, d = ml.top_vectors(S, ml.GROUPS)
        lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
        V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
        return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return cluster

X, y, ch = ml.load("rqa")
t0 = time.time(); res = {}
for te in ml.folds(ch, 1, 9):
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = ml.standardize(X[tr], X[te])
    res.setdefault("base", []).append(ml.hits(*make(None)(Ztr, Zte, 1) if False else ml.vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100), y[tr], y[te]).mean())
    res.setdefault("k0.5", []).append(ml.hits(*make(0.5)(Ztr, Zte, 1), y[tr], y[te]).mean())
print({k: round(np.mean(v), 4) for k, v in res.items()}, "t", round(time.time()-t0))
```

```
script: scripts/step04.py
exit code: 0   time: 29.39 s
--- stdout ---
{'base': np.float64(0.6412), 'k0.5': np.float64(0.6435)} t 29

```

## finish 

```
Done.
```

## Summary

Built: the 30-map vote ensemble (maps=30, size=8, passes=100) exactly as in best.py, but after averaging the co-association matrix S the element-wise product S * exp(-d(i,j)²/(2σ²)) with Manhattan distances in clipped space and σ = median of off-diagonal distances, then the same spectral embedding, k-means reading, and unchanged test placement.

Score (all five sets): mean 0.8942 vs 0.8944 best, difference -0.0002 with SE 0.0013 — no effect. Per set: autocorr/spectr/mix/tsfresh all +0.0000, rqa -0.0012. A preliminary check on seed 1 (9 folds) matched this (autocorr +0.002, mix unchanged), and a much sharper kernel (σ×0.5) on the weakest set rqa gave only +0.002, so I did not spend a second score call.

Likely reason (partly guess): the median-σ Gaussian kernel is mild — at the median distance it only scales entries to exp(-0.5)≈0.6 — and the row-normalized Q matrices averaged over 30 maps are already fairly local, so multiplying by K barely changes the relative weights the spectral embedding sees; the blur that limits weak sets is not long-range co-association. (Untested: whether a k-nearest-neighbour-like hard cut would matter — guess: it would mainly just thin the matrix.) Conclusion: the idea does not improve the method; keep best.py.
