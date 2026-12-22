# Iterative co-association refinement with label-free pseudo-relabeling

After the first vote_links run produces gtr and gte, retrain a second batch of 30 maps but this time on the quantile-normalized features augmented with one extra column: the spectral embedding coordinate (7-dim) from the first pass, giving 34 features. Concatenate this augmented matrix and run vote_links again with maps=30, size=8, passes=100. Use the new co-association matrix for the final spectral reading of both training and test rows.

Why: The spectral embedding from the first pass encodes global cluster structure that individual map prototypes miss. Augmenting features with these coordinates helps the second ensemble of maps align prototypes to task boundaries, producing a cleaner co-association matrix.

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

## run_python test two-pass idea runs and timing on mix set, seed 1

```python
import time
import numpy as np
import math
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, score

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

def _vote_build(Ztr, Zte, seed, maps, size, passes, seed_off):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + seed_off + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T

def _read(S, T, seed):
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte

def cluster(Ztr, Zte, seed):
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    # pass 1: original features
    S1, T1 = _vote_build(Qtr, Qte, seed, 30, 8, 100, 0)
    w1, U1, d1 = top_vectors(S1, 7)
    # spectral coordinates, scaled to sd ~1 per column
    scale = 1.0 / np.maximum(U1.std(0), 1e-9)
    Atr = np.hstack([Qtr, U1 * scale])
    Ate = np.hstack([Qte, (T1 / np.sqrt(np.maximum(T1.sum(1),1e-12))[:,None] / d1 @ U1 / w1) * scale])
    # pass 2: augmented features
    S2, T2 = _vote_build(Atr, Ate, seed, 30, 8, 100, 5000)
    return _read(S2, T2, seed)

# quick timing test on one set/seed
from movement_lab import load, standardize, folds, hits
X, y, child = load("mix")
te = folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
t0 = time.time()
gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
print("time", round(time.time()-t0,1), "groups", len(set(gtr.tolist())|set(gte.tolist())))
print("acc", hits(gtr, gte, y[tr], y[te]).mean())

```

```
script: scripts/step01.py
exit code: 0   time: 4.56 s
--- stdout ---
time 4.5 groups 7
acc 0.9166666666666666

```

## run_python baseline best.py accuracy on same mix folds and seed-1 score

```python
import time, numpy as np
from movement_lab import load, standardize, folds, hits, score
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

X, y, child = load("mix")
for seed in (1,):
    for fi in range(3):
        te = folds(child, seed)[fi]
        tr = np.setdiff1d(np.arange(len(y)), te)
        gtr, gte = best.cluster(*standardize(X[tr], X[te]), seed)
        print("best fold", fi, "acc", round(hits(gtr, gte, y[tr], y[te]).mean(), 4))

t0=time.time()
r = score(best.cluster, sets=("mix",), seeds=(1,))
print("best mix seed1 mean:", round(r["mean"],4), "time", round(time.time()-t0,1))

```

```
script: scripts/step02.py
exit code: 0   time: 16.24 s
--- stdout ---
best fold 0 acc 1.0
best fold 1 acc 0.9792
best fold 2 acc 1.0
best mix seed1 mean: 0.9884 time 10.2

```

## run_python score two-pass idea on mix and autocorr, seed 1, vs baselines

```python
import time, numpy as np, math
from movement_lab import score, load, standardize, folds, hits
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows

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
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def _vote_build(Ztr, Zte, seed, maps, size, passes, seed_off):
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + seed_off + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C/d[:,None]/d
        S += Q[np.ix_(a, a)]/maps
        T += Q[np.ix_(b, a)]/maps
    return S, T

def _read(S, T, seed):
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U/w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

def cluster(Ztr, Zte, seed):
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    S1, T1 = _vote_build(Qtr, Qte, seed, 30, 8, 100, 0)
    w1, U1, d1 = top_vectors(S1, 7)
    scale = 1.0/np.maximum(U1.std(0), 1e-9)
    Atr = np.hstack([Qtr, U1*scale])
    Ate = np.hstack([Qte, (T1/np.sqrt(np.maximum(T1.sum(1),1e-12))[:,None]/d1 @ U1/w1)*scale])
    S2, T2 = _vote_build(Atr, Ate, seed, 30, 8, 100, 5000)
    return _read(S2, T2, seed)

t0=time.time()
r = score(cluster, sets=("mix","autocorr"), seeds=(1,))
print(r, "time", round(time.time()-t0,1))

```

```
script: scripts/step03.py
exit code: 0   time: 39.47 s
--- stdout ---
{'mix': 0.9675925925925926, 'autocorr': 0.8958333333333334, 'mean': 0.931712962962963} time 39.4

```

## run_python baseline best.py on autocorr and mix, seed 1, for direct comparison

```python
import importlib.util, time
from movement_lab import score
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)
t0=time.time()
r = score(best.cluster, sets=("autocorr","mix"), seeds=(1,))
print("baseline:", r, "time", round(time.time()-t0,1))

```

```
script: scripts/step04.py
exit code: 0   time: 18.11 s
--- stdout ---
baseline: {'autocorr': 0.9004629629629629, 'mix': 0.9884259259259259, 'mean': 0.9444444444444444} time 18.0

```

## finish 

```
Done.
```

## Summary

Built the iterative co-association refinement: pass 1 = quantile-normalized features + 30 vote_links maps (size 8, 100 passes) → co-association matrix → 7-dim spectral embedding (columns scaled to sd 1, test rows projected through the same T/d·U/w map); pass 2 = 30 fresh robust maps on the 34-feature augmented matrix → new co-association → final spectral reading. It runs (≈40 s for 2 sets × 1 seed × 9 folds) and gives 7 groups. Direct same-seed comparison (seed 1, 9 folds): autocorr 0.8958 vs 0.9005 baseline, mix 0.9676 vs 0.9884 baseline — clearly worse, especially on mix (-0.021, above the ~0.005 noise floor), so no score call was made. Likely reason (guess): the appended spectral coordinates are computed from the same first-pass co-association matrix, so the second ensemble is circular (it re-discovers structure it was handed), and the 7 extra noisy columns dilute the 27 genuine features in the Manhattan winner/pull of the robust maps, so prototypes align less well to task boundaries. The first-pass embedding mostly encodes what the first ensemble already knew, adding no new information while corrupting the feature space.
