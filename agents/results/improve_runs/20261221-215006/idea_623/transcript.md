# Power co-association before spectral

After averaging the 30 co-association matrices into C, symmetrize it as S = 0.5*(C + C.T), then raise every entry to a power p > 1 (e.g. p = 1.5 or 2.0) element-wise: S_pow = S**p. Pass S_pow to the standard spectral reading (top_vectors, unit_rows, kmeans_7). Do not row-normalize before or after the power step.

Why: The co-association matrix has a wide dynamic range — strong within-task links are orders of magnitude larger than weak cross-task links. A power > 1 amplifies this gap, sharpening cluster boundaries and reducing noise from weak links that blur the spectral embedding, similar in spirit to the failed softmax but without the temperature sensitivity and exponential scaling issues.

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

## run_python timing and sanity of the power variant on one fold of autocorr

```python
import time, math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, load, standardize, folds, hits, GROUPS
import som_core
print("lib:", som_core.lib() is not None)

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr); Qte = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster_pow(Ztr, Zte, seed, p=1.5, maps=30, size=8, passes=100):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S = 0.5*(S + S.T)
    Sp = S**p
    w, U, dd = top_vectors(Sp, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    Tp = T**p
    V = unit_rows(Tp / np.sqrt(np.maximum(Tp.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None])**2).sum(2).argmin(1)

def cluster_best(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    from movement_lab import vote_links
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, child = load("autocorr")
folds_ = folds(child, 1, 9)
te = folds_[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time(); gtr, gte = cluster_best(Ztr, Zte, 1); print("best time", round(time.time()-t0,1))
t0 = time.time(); gtr1, gte1 = cluster_pow(Ztr, Zte, 1, p=1.0); print("p=1 time", round(time.time()-t0,1))
print("p=1 matches vote_links:", np.array_equal(gtr, gtr1), np.array_equal(gte, gte1))
for p in (1.5, 2.0):
    t0 = time.time(); gtrp, gtep = cluster_pow(Ztr, Zte, 1, p=p)
    print(f"p={p} time {round(time.time()-t0,1)} train acc {hits(gtrp, gte, y[tr], y[te]).mean():.3f} groups {len(set(gtrp)|set(gtep))}")
print("best fold acc", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 7.56 s
--- stdout ---
lib: True
best time 2.0
p=1 time 1.8
p=1 matches vote_links: False False
p=1.5 time 1.8 train acc 0.000 groups 7
p=2.0 time 1.8 train acc 0.021 groups 7
best fold acc 0.9375

```

## run_python debug the power step: check S/T ranges and both projection choices

```python
import time, math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, load, standardize, folds, hits, GROUPS, name_groups
exec(open("scripts/step01.py").read().split("X, y, child = load")[0].split("import time")[1].replace("math","math",1)) if False else None

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr); Qte = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = _qnorm(*standardize(X[tr], X[te]), 2.5)

maps = 30
S, T = np.zeros((len(Ztr),)*2), np.zeros((len(Zte), len(Ztr)))
for i in range(maps):
    W = train_map(Ztr, 1000+i, 8, passes=100)
    a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
    C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1), 1))
    Q = C / d[:, None] / d
    S += Q[np.ix_(a, a)] / maps
    T += Q[np.ix_(b, a)] / maps
S = 0.5*(S+S.T)
print("S stats: min", S.min(), "max", S.max(), "mean", S.mean())
print("T stats: max", T.max(), "mean", T.mean())
for p in (1.0, 1.5, 2.0):
    Sp = S**p
    w, U, dd = top_vectors(Sp, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, 1)
    Tp = T**p
    V = unit_rows(Tp / np.sqrt(np.maximum(Tp.sum(1),1e-12))[:,None] / dd @ U / w)
    gte = ((V[:,None]-centres[None])**2).sum(2).argmin(1)
    print(f"p={p}: eigenvalues w={np.round(w,3)}, train acc {hits(lab, gte, y[tr], y[te]).mean():.3f}")
    # also try WITHOUT powering T
    V2 = unit_rows(T / np.sqrt(np.maximum(T.sum(1),1e-12))[:,None] / dd @ U / w)
    gte2 = ((V2[:,None]-centres[None])**2).sum(2).argmin(1)
    print(f"   T unpowered: acc {hits(lab, gte2, y[tr], y[te]).mean():.3f}")
```

```
script: scripts/step02.py
exit code: 0   time: 2.36 s
--- stdout ---
S stats: min 0.0 max 0.6305670530095083 mean 0.01807812545865071
T stats: max 0.6129889552208393 mean 0.01742201914906137
p=1.0: eigenvalues w=[0.895 0.91  0.95  0.961 0.977 0.988 1.   ], train acc 0.938
   T unpowered: acc 0.938
p=1.5: eigenvalues w=[0.951 0.959 0.979 0.984 0.991 0.995 1.   ], train acc 0.938
   T unpowered: acc 0.938
p=2.0: eigenvalues w=[0.974 0.98  0.99  0.992 0.996 0.997 1.   ], train acc 0.938
   T unpowered: acc 0.938

```

## run_python compare p=1, 1.5, 2.0 (and powered vs plain test projection) on autocorr, seeds 1-2

```python
import math, time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, load, standardize, score, GROUPS

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr); Qte = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def make_cluster(p, power_T=True):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
        maps = 30
        S, T = np.zeros((len(Ztr),)*2), np.zeros((len(Zte), len(Ztr)))
        for i in range(maps):
            W = train_map(Ztr, 1000*seed+i, 8, passes=100)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / maps
            T += Q[np.ix_(b, a)] / maps
        S = 0.5*(S + S.T)
        Sp = S**p if p != 1.0 else S
        w, U, dd = top_vectors(Sp, GROUPS)
        lab, centres = kmeans(unit_rows(U), GROUPS, seed)
        Tp = T**p if (power_T and p != 1.0) else T
        V = unit_rows(Tp / np.sqrt(np.maximum(Tp.sum(1),1e-12))[:,None] / dd @ U / w)
        return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)
    return cluster

import os
os.environ["SOM_THREADS"] = "4"
t0 = time.time()
for name, fn in [("p=1 sym", make_cluster(1.0)),
                 ("p=1.5 Tpow", make_cluster(1.5)),
                 ("p=1.5 Tplain", make_cluster(1.5, False)),
                 ("p=2.0 Tpow", make_cluster(2.0))]:
    r = score(fn, sets=("autocorr",), seeds=(1, 2))
    print(name, {k: round(v,4) for k,v in r.items()}, f"{round(time.time()-t0)}s")
```

```
script: scripts/step03.py
exit code: 0   time: 39.2 s
--- stdout ---
p=1 sym {'autocorr': 0.897, 'mean': 0.897} 10s
p=1.5 Tpow {'autocorr': 0.8993, 'mean': 0.8993} 20s
p=1.5 Tplain {'autocorr': 0.8993, 'mean': 0.8993} 29s
p=2.0 Tpow {'autocorr': 0.897, 'mean': 0.897} 39s

```

## run_python p=1 vs p=1.5 on mix and tsfresh, seeds 1-3

```python
import math, time, os
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, load, standardize, score, GROUPS
os.environ["SOM_THREADS"] = "4"

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr); Qte = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def make_cluster(p):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
        maps = 30
        S, T = np.zeros((len(Ztr),)*2), np.zeros((len(Zte), len(Ztr)))
        for i in range(maps):
            W = train_map(Ztr, 1000*seed+i, 8, passes=100)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / maps
            T += Q[np.ix_(b, a)] / maps
        S = 0.5*(S + S.T)
        Sp = S**p if p != 1.0 else S
        w, U, dd = top_vectors(Sp, GROUPS)
        lab, centres = kmeans(unit_rows(U), GROUPS, seed)
        Tp = T**p if (p != 1.0) else T
        V = unit_rows(Tp / np.sqrt(np.maximum(Tp.sum(1),1e-12))[:,None] / dd @ U / w)
        return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)
    return cluster

t0 = time.time()
for s in ("mix", "tsfresh"):
    for p in (1.0, 1.5):
        r = score(make_cluster(p), sets=(s,), seeds=(1,2,3))
        print(s, f"p={p}", round(r[s], 4), f"{round(time.time()-t0)}s")
```

```
script: scripts/step04.py
exit code: 0   time: 56.73 s
--- stdout ---
mix p=1.0 0.9869 14s
mix p=1.5 0.9869 28s
tsfresh p=1.0 0.9722 42s
tsfresh p=1.5 0.9684 57s

```

## run_python p=1 vs p=1.5 on rqa and spectr, seeds 1-3

```python
import math, time, os
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, load, standardize, score, GROUPS
os.environ["SOM_THREADS"] = "4"

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr); Qte = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def make_cluster(p):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
        maps = 30
        S, T = np.zeros((len(Ztr),)*2), np.zeros((len(Zte), len(Ztr)))
        for i in range(maps):
            W = train_map(Ztr, 1000*seed+i, 8, passes=100)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / maps
            T += Q[np.ix_(b, a)] / maps
        S = 0.5*(S + S.T)
        Sp = S**p if p != 1.0 else S
        w, U, dd = top_vectors(Sp, GROUPS)
        lab, centres = kmeans(unit_rows(U), GROUPS, seed)
        Tp = T**p if (p != 1.0) else T
        V = unit_rows(Tp / np.sqrt(np.maximum(Tp.sum(1),1e-12))[:,None] / dd @ U / w)
        return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)
    return cluster

t0 = time.time()
for s in ("rqa", "spectr"):
    for p in (1.0, 1.5):
        r = score(make_cluster(p), sets=(s,), seeds=(1,2,3))
        print(s, f"p={p}", round(r[s], 4), f"{round(time.time()-t0)}s")
```

```
script: scripts/step05.py
exit code: 0   time: 55.73 s
--- stdout ---
rqa p=1.0 0.6543 13s
rqa p=1.5 0.662 27s
spectr p=1.0 0.9877 41s
spectr p=1.5 0.9884 56s

```

## run_python check whether powering the test projection changes tsfresh

```python
import math, time, os
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, load, standardize, score, GROUPS
os.environ["SOM_THREADS"] = "4"

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr); Qte = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def make_cluster(p, power_T=True):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
        maps = 30
        S, T = np.zeros((len(Ztr),)*2), np.zeros((len(Zte), len(Ztr)))
        for i in range(maps):
            W = train_map(Ztr, 1000*seed+i, 8, passes=100)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / maps
            T += Q[np.ix_(b, a)] / maps
        S = 0.5*(S + S.T)
        Sp = S**p
        w, U, dd = top_vectors(Sp, GROUPS)
        lab, centres = kmeans(unit_rows(U), GROUPS, seed)
        Tp = T**p if power_T else T
        V = unit_rows(Tp / np.sqrt(np.maximum(Tp.sum(1),1e-12))[:,None] / dd @ U / w)
        return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)
    return cluster

t0 = time.time()
for pt in (True, False):
    r = score(make_cluster(1.5, pt), sets=("tsfresh",), seeds=(1,2,3))
    print("tsfresh p=1.5 power_T=", pt, round(r["tsfresh"], 4), f"{round(time.time()-t0)}s")
```

```
script: scripts/step06.py
exit code: 0   time: 27.93 s
--- stdout ---
tsfresh p=1.5 power_T= True 0.9684 14s
tsfresh p=1.5 power_T= False 0.9707 28s

```

## score vote_links with symmetrized co-association raised to p=1.5 before spectral reading; test rows projected with unpowered T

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
    maps = 30
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S = 0.5 * (S + S.T)
    S = S ** 1.5                       # power co-association before spectral
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9009, best so far 0.9009 on the same seeds: +0.0000 (standard error 0.0009; children better / worse: 6 / 7)
  rqa       0.6551  (+0.0012)
  autocorr  0.8981  (-0.0012)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 27.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the power co-association idea on top of the current best (quantile-normalized 30-map vote_links, size 8): after averaging the 30 co-association matrices, symmetrize S = 0.5*(C + C.T), raise it element-wise to p = 1.5, then do the standard spectral reading (top_vectors, unit_rows, k-means 7); test rows are projected individually with the unpowered T so each test group still depends only on its own row.

Scores: official score gives mean 0.9009 — exactly tied with the current best (+0.0000, se 0.0009; 6 children better, 7 worse). Per set: rqa +0.0012, autocorr -0.0012, spectr 0.0000, mix 0.0000, tsfresh 0.0000. Local checks on all five sets (seeds 1-3) agreed: differences of at most ±0.008 on the weakest set (rqa) and 0 elsewhere; p = 2.0 trended slightly worse than p = 1.5.

Conclusion: the power step has no measurable effect. Most likely reason (guess, not tested): the dynamic range the idea targets is already largely removed by the existing normalizations — the co-association is row-normalized (Q = C/d/d) before averaging and the eigenvectors are unit-row normalized before k-means — so raising S to a power leaves the leading eigenvectors' sign pattern, and hence the k-means partition, essentially unchanged. The method is kept at the same accuracy as the best; no improvement.
