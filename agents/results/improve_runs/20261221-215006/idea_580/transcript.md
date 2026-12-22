# Two-thirds training for map diversity

Before training each of the 30 maps, randomly subsample 288 of the 432 training rows (without replacement) using a different random seed offset per map (seed*100+m). Train the map on only those 288 rows. Compute each map's co-association matrix on all 432 rows using the learned prototypes. Average all 30 full co-association matrices before spectral reading.

Why: With 30 maps each seeing a different 2/3 of the data, the co-association ensemble captures more independent perspectives on cluster structure, reducing variance from any single subsample's noise while keeping all 432 rows in the final link matrix.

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

## run_python time one map train and check subsample runs

```python
import time
import numpy as np
from movement_lab import load, standardize, train_map, folds, dist
import som_core

X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
print("shapes:", Ztr.shape, Zte.shape)
print("som_core.lib():", som_core.lib())

t0 = time.time()
W = train_map(Ztr, 0, 8, passes=100)
print("full map (384 rows): %.2fs" % (time.time() - t0))

m = int(len(Ztr) * 2 // 3)
rng = np.random.RandomState(100)
idx = rng.choice(len(Ztr), m, replace=False)
t0 = time.time()
W2 = train_map(Ztr[idx], 1, 8, passes=100)
print("subsample map (%d rows): %.2fs" % (m, time.time() - t0))

t0 = time.time()
d = dist(Ztr, W)
print("dist 384x64: %.2fs" % (time.time() - t0))
```

```
script: scripts/step01.py
exit code: 0   time: 0.19 s
--- stdout ---
shapes: (384, 27) (48, 27)
som_core.lib(): <CDLL '~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_580/libsom_core.so', handle 3d720380 at 0x7331d2b8aa50>
full map (384 rows): 0.06s
subsample map (256 rows): 0.04s
dist 384x64: 0.00s

```

## run_python run new subsample method on autocorr, seed 1

```python
import math
import time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS, score, load, standardize, folds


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
    N, M = len(Ztr), len(Zte)
    m = int(N * 2 // 3)                      # two-thirds of the training rows
    maps = 30
    S = np.zeros((N, N))
    T = np.zeros((M, N))
    for i in range(maps):
        rng = np.random.RandomState((seed * 100 + i) & 0xFFFFFFFF)
        idx = rng.choice(N, m, replace=False)
        W = train_map(Ztr[idx], 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


# quick checks on one set, one seed
X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 3)
print("one call: %.2fs, groups tr=%s te=%s" % (time.time() - t0, sorted(set(gtr.tolist())), sorted(set(gte.tolist()))))
gtr2, gte2 = cluster(Ztr, Zte, 3)
print("deterministic:", np.array_equal(gtr, gtr2) and np.array_equal(gte, gte2))
# test-row independence: drop other test rows
gtr3, gte3 = cluster(Ztr, Zte[:5], 3)
print("test rows independent:", np.array_equal(gte[:5], gte3))

t0 = time.time()
print(score(cluster, sets=("autocorr",), seeds=(1,)), "%.1fs" % (time.time() - t0))
```

```
script: scripts/step02.py
exit code: 0   time: 11.21 s
--- stdout ---
one call: 1.42s, groups tr=[0, 1, 2, 3, 4, 5, 6] te=[0, 1, 2, 3, 4, 5, 6]
deterministic: True
test rows independent: True
{'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481} 7.0s

```

## score vote_links with each of 30 maps trained on a random two-thirds subsample of the training rows (per-map seed seed*100+m); co-association still computed on all training rows and averaged before spectral reading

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
            else:                hi = mid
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
    N, M = len(Ztr), len(Zte)
    m = int(N * 2 // 3)                      # two-thirds of the training rows
    maps = 30
    S = np.zeros((N, N))
    T = np.zeros((M, N))
    for i in range(maps):
        rng = np.random.RandomState((seed * 100 + i) & 0xFFFFFFFF)
        idx = rng.choice(N, m, replace=False)
        W = train_map(Ztr[idx], 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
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
mean 0.8975, best so far 0.9009 on the same seeds: -0.0035 (standard error 0.0021; children better / worse: 12 / 18)
  rqa       0.6458  (-0.0081)
  autocorr  0.8993  (+0.0000)
  spectr    0.9873  (-0.0023)
  mix       0.9826  (-0.0058)
  tsfresh   0.9722  (-0.0012)
time 18.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: best.py's pipeline (quantile normalization, clip 2.5, then 30 robust 8x8 maps, 100 passes, row-level co-association averaged and read spectrally) with the one change of the idea — each map is trained on a random two-thirds subsample of the training rows (256 of the scorer's 384 rows, drawn without replacement with per-map seed seed*100+m), while the co-association matrices are still computed on all training rows and averaged before spectral reading. Checks: runs in ~1.4 s/call, 7 groups, deterministic, test rows assigned independently.

Score: mean 0.8975 vs best 0.9009 on the same seeds (−0.0035, SE 0.0021); worse on 4 of 5 sets (rqa −0.0081, mix −0.0058, spectr −0.0023, tsfresh −0.0012, autocorr +0.0000). The idea does not help.

Most likely reason: with an 8x8 grid (64 nodes) and only 2/3 of the rows per map, individual maps are noisier — fewer rows per node and a clip/quantile scale estimated from less data — and the extra ensemble diversity does not compensate for the lost information; the drop is largest on the weak rqa set, consistent with noisier prototypes hurting most when the features carry little signal. (Whether the 2/3 fraction itself is optimal was not tested — guess: a larger fraction such as 3/4 would behave more like the full-data maps.)
