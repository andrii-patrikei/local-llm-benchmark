# Per-child rank normalization within groups

After vote_links produces gtr and gte, for each test row t, instead of using the spectral Nyström projection alone, compute a child-aware placement: for each test row t, find the 5 nearest training rows by Euclidean distance in quantile-normalized feature space. Take the majority group among those 5 neighbors. If there is a tie, use the Nyström-based prediction. Return gtr unchanged and the new gte.

Why: The 5-nearest-neighbor vote in the raw feature space provides a second, independent signal that can correct spectral embedding errors on boundary test rows, especially when two tasks have overlapping feature distributions but local neighborhoods are cleaner.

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

## run_python inspect vote_links source

```python
import movement_lab, inspect
print(inspect.getsource(movement_lab.vote_links)[:2000])
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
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

## run_python run kNN-hybrid on one fold of autocorr

```python
import math, time
import numpy as np
from movement_lab import vote_links, load, standardize, dist, score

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
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr, False)
    idx = np.argsort(D, axis=1, kind="stable")[:, :5]
    out = gte.copy()
    for t in range(len(Zte)):
        v = gtr[idx[t]]
        cnt = np.bincount(v, minlength=gtr.max() + 1)
        mx = cnt.max()
        top = np.flatnonzero(cnt == mx)
        if len(top) == 1:
            out[t] = top[0]
    return gtr, out

X, y, child = load("autocorr")
te = np.setdiff1d(np.arange(len(y)), np.arange(len(y))[:48])
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time() - t0, "groups", len(set(gtr) | set(gte)))
from movement_lab import hits
print("acc", hits(gtr, gte, y[tr], y[te]))
```

```
script: scripts/step02.py
exit code: 0   time: 0.43 s
--- stdout ---
time 0.33559608459472656 groups 7
acc [ True  True False  True  True  True  True  True  True  True False  True
  True  True  True  True  True  True False  True  True  True  True  True
  True  True False  True False  True  True  True  True  True False  True
 False  True  True  True  True  True False  True  True  True  True  True
  True  True False  True  True  True  True  True  True  True False  True
  True  True  True  True  True  True False  True  True  True False  True
  True False False  True  True False  True  True  True  True False  True
  True False  True  True  True  True False  True  True  True  True  True
  True  True False  True  True  True  True  True  True False False  True
  True False False  True  True False False  True  True False  True  True
 False  True False  True  True  True  True  True False  True False  True
 False False  True  True  True  True False  True  True  True  True  True
  True  True False  True  True  True  True False  True  True False False
  True  True  True  True  True  True False  True  True False False  True
  True  True False  True  True False  True  True  True  True False  True
  True  True  True  True  True  True False False  True  True False False
  True  True False  True  True  True  True  True  True  True False  True
  True  True  True  True  True  True False  True  True  True  True  True
  True  True False  True  True  True  True  True  True  True False  True
  True  True  True  True  True  True False  True  True  True False  True
  True  True False  True False  True  True  True  True  True False  True
  True  True  True  True  True  True False  True  True False  True  True
  True  True False  True  True False  True  True  True  True False  True
  True False  True  True  True  True False  True False  True  True  True
  True  True False  True False False  True  True  True  True False  True
  True False  True  True  True  True False  True  True  True  True  True
  True  True False  True  True  True  True  True  True  True False  True
  True  True  True False False  True False  True False  True  True  True
 False False False  True False  True  True  True  True  True False  True
  True  True False  True  True  True False  True  True  True  True  True
 False  True False  True  True  True  True  True  True  True False False
  True  True  True  True False  True False  True  True  True  True  True]

```

## score best vote_links + 5-NN majority override of test rows (ties keep Nyström prediction)

```python
import math
import numpy as np
from movement_lab import vote_links, dist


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
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr, False)
    idx = np.argsort(D, axis=1, kind="stable")[:, :5]
    out = gte.copy()
    for t in range(len(Zte)):
        v = gtr[idx[t]]
        cnt = np.bincount(v, minlength=int(gtr.max()) + 1)
        mx = cnt.max()
        top = np.flatnonzero(cnt == mx)
        if len(top) == 1:
            out[t] = top[0]
    return gtr, out
```

```
mean 0.8951, best so far 0.9009 on the same seeds: -0.0058 (standard error 0.0038; children better / worse: 12 / 17)
  rqa       0.6481  (-0.0058)
  autocorr  0.9005  (+0.0012)
  spectr    0.9722  (-0.0174)
  mix       0.9792  (-0.0093)
  tsfresh   0.9757  (+0.0023)
time 28.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed idea on top of the current best: quantile normalization (clip 2.5), vote_links (30 maps, 8x8, 100 passes) as the base, then a per-test-row override by majority group of the 5 nearest training rows in Euclidean quantile-normalized space, ties falling back to the Nyström prediction. It runs fast (0.3 s/fold), is deterministic, uses only training rows per test row, and gives 7 groups. The fixed scorer judged it worse than the best: mean 0.8951 vs 0.9009 (−0.0058, SE 0.0038), with clear losses on the already-strong sets (spectr −0.017, mix −0.009) and only small gains on autocorr/tsfresh. Most likely reason: the spectral Nyström projection already encodes the link structure of 30 maps, which is a better global estimate than the local 5-NN majority in the raw 27-d feature space; the heavy-tailed features make Euclidean k-NN noisy, so the override mostly corrupts rows the spectral readout had placed correctly, and the tie fallback rarely fires. The idea is not an improvement; finishing without rescue.
