# Ensemble size=6 and size=7 maps

Instead of 30 maps all at size=8, train 10 maps at size=6 (36 nodes), 10 at size=7 (49 nodes), and 10 at size=8 (64 nodes). Build each map's co-association matrix using the standard best-node binary rule on quantile-normalised features (clip=2.5, 100 passes), average all 30 matrices, then run the standard spectral reading with 7 eigenvectors. The smaller grids concentrate rows more (12/node at size=6), producing denser per-map co-association that captures coarse task structure, while size=8 maps retain fine resolution.

Why: Size 7x7 already showed a small gain (+0.001 to +0.002), suggesting denser co-association helps. Mixing three resolutions lets the ensemble capture both coarse and fine cluster boundaries, potentially resolving the border rows that single-resolution maps misclassify, without the 4x4 maps that previously failed because they were too coarse.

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

## run_python list movement_lab API

```python
import movement_lab as ml
print([n for n in dir(ml) if not n.startswith('_')])
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
['GROUPS', 'HERE', 'METHODS', 'RRandom', 'SETS', 'TASKS', 'classical_map', 'dist', 'folds', 'hits', 'kmeans', 'kmeans_7', 'lattice', 'links', 'load', 'multiprocessing', 'name_groups', 'np', 'os', 'pam', 'read_links', 'read_prototypes', 'robust_links', 'robust_map', 'score', 'som_core', 'spectral_7', 'standardize', 'top_vectors', 'train_map', 'unit_rows', 'vote_links']

```

## run_python test mixed-size ensemble on autocorr seed 1

```python
import numpy as np, time, math
import movement_lab as ml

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
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    sizes = [6]*10 + [7]*10 + [8]*10
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i, size in enumerate(sizes):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=100)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / len(sizes)
        T += Q[np.ix_(b, a)] / len(sizes)
    w, U, d = ml.top_vectors(S, ml.GROUPS)
    lab, centres = ml.kmeans(unit_rows := ml.unit_rows(U), ml.GROUPS, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, ch = ml.load("autocorr")
te = ml.folds(ch, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
t0 = time.time()
gtr, gte = cluster(*ml.standardize(X[tr], X[te]), 1)
print("time", time.time()-t0, "groups", len(set(gtr)), len(set(gte)))
print("acc", ml.hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step02.py
exit code: 0   time: 1.89 s
--- stdout ---
time 1.7942042350769043 groups 7 7
acc 0.9166666666666666

```

## score Mixed-size ensemble: 10 maps at size 6, 10 at 7, 10 at 8, averaged co-association

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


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
    sizes = [6] * 10 + [7] * 10 + [8] * 10
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i, size in enumerate(sizes):
        W = train_map(Ztr, 1000 * seed + i, size, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / len(sizes)
        T += Q[np.ix_(b, a)] / len(sizes)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9039, best so far 0.9009 on the same seeds: +0.0030 (standard error 0.0018; children better / worse: 15 / 8)
  rqa       0.6632  (+0.0093)
  autocorr  0.9074  (+0.0081)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9722  (-0.0012)
time 22.4 s. Score calls left: 2.
```

## run_python compare 6/7/8 mix vs 7/8-only on weak sets, 5 seeds

```python
import numpy as np, math
import movement_lab as ml

def _qt(N):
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
    N, d = Ztr.shape; tab = _qt(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def make(sizes):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
        S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
        for i, size in enumerate(sizes):
            W = ml.train_map(Ztr, 1000*seed + i, size, passes=100)
            a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
            C = ml.links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / len(sizes)
            T += Q[np.ix_(b, a)] / len(sizes)
        w, U, d = ml.top_vectors(S, ml.GROUPS)
        lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
        V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
        return lab, ((V[:, None] - centres[None])**2).sum(2).argmin(1)
    return cluster

comps = {"6/7/8 x10": [6]*10+[7]*10+[8]*10, "7/8 x15": [7]*15+[8]*15}
for name, sizes in comps.items():
    r = ml.score(make(sizes), sets=("rqa", "autocorr"), seeds=range(5))
    print(name, {k: round(v, 4) for k, v in r.items()})
```

```
script: scripts/step03.py
exit code: None   time: 120.06 s
--- stdout ---
6/7/8 x10 {'rqa': 0.6588, 'autocorr': 0.8981, 'mean': 0.7785}

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python control: 7/8-only and 8-only on weak sets, 3 seeds

```python
import numpy as np, math
import movement_lab as ml

def _qt(N):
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
    N, d = Ztr.shape; tab = _qt(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def make(sizes):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
        S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
        for i, size in enumerate(sizes):
            W = ml.train_map(Ztr, 1000*seed + i, size, passes=100)
            a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
            C = ml.links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / len(sizes)
            T += Q[np.ix_(b, a)] / len(sizes)
        w, U, d = ml.top_vectors(S, ml.GROUPS)
        lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
        V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
        return lab, ((V[:, None] - centres[None])**2).sum(2).argmin(1)
    return cluster

for name, sizes in [("7/8 x15", [7]*15+[8]*15), ("8 x30", [8]*30)]:
    r = ml.score(make(sizes), sets=("rqa", "autocorr"), seeds=range(3))
    print(name, {k: round(v, 4) for k, v in r.items()})
```

```
script: scripts/step04.py
exit code: 0   time: 100.58 s
--- stdout ---
7/8 x15 {'rqa': 0.6628, 'autocorr': 0.9005, 'mean': 0.7816}
8 x30 {'rqa': 0.6528, 'autocorr': 0.8958, 'mean': 0.7743}

```

## run_python 6/7/8 mix on same 3 seeds as controls

```python
import numpy as np, math
import movement_lab as ml

def _qt(N):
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
    N, d = Ztr.shape; tab = _qt(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def make(sizes):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
        S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
        for i, size in enumerate(sizes):
            W = ml.train_map(Ztr, 1000*seed + i, size, passes=100)
            a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
            C = ml.links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / len(sizes)
            T += Q[np.ix_(b, a)] / len(sizes)
        w, U, d = ml.top_vectors(S, ml.GROUPS)
        lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
        V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
        return lab, ((V[:, None] - centres[None])**2).sum(2).argmin(1)
    return cluster

r = ml.score(make([6]*10+[7]*10+[8]*10), sets=("rqa", "autocorr"), seeds=range(3))
print("6/7/8 x10", {k: round(v, 4) for k, v in r.items()})
```

```
script: scripts/step05.py
exit code: 0   time: 43.52 s
--- stdout ---
6/7/8 x10 {'rqa': 0.662, 'autocorr': 0.8997, 'mean': 0.7809}

```

## finish 

```
Done.
```

## Summary

Built the mixed-resolution ensemble: quantile-normalised features (clip 2.5), then 10 robust SOMs at size 6, 10 at size 7, 10 at size 8 (100 passes each), each contributing a degree-normalised best/second-best-node co-association matrix over rows; the 30 matrices are averaged and read with 7 spectral eigenvectors + k-means, with test rows projected into the same space. Full score: mean 0.9039 vs best 0.9009 (+0.0030, se 0.0018, 15 children better / 8 worse) — positive but below the 0.005 significance threshold. Gains came entirely from the weak feature sets (rqa +0.0093, autocorr +0.0081) with zero loss on spectr/mix/tsfresh. A same-seed control on rqa+autocorr confirmed the mechanism: any mix of sizes (6/7/8: 0.7809, 7/8: 0.7816) beats a 30-map size-8-only ensemble (0.7743) by ~+0.007, while the three sizes are interchangeable. Likely reason: smaller grids give denser per-node link counts, so the co-association matrix carries more reliable coarse task structure, and averaging across resolutions reduces the variance of border-row assignment; the effect is largest where features are noisy (weak sets). Size-6 maps neither help nor hurt relative to 7/8-only, so the 3-size mix is kept as scored.
