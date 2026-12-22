# Weighted ensemble: drop worst 5 maps

After training the 30 maps and computing all 30 co-association matrices, rank each map by its internal quality: count how many distinct nodes are occupied (non-zero row sums in the links matrix). Drop the 5 maps with the fewest occupied nodes, then average the remaining 25 co-association matrices. Proceed with spectral reading as usual.

Why: Maps where many grid nodes remain empty indicate poor initialization or degenerate convergence; removing these bad maps before averaging reduces noise from uninformative co-association patterns and focuses the ensemble on well-behaved maps.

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

## run_python Check occupied-node distribution across 30 maps and runtime

```python
import numpy as np, time
import movement_lab as ml

# occupancy check: for size=8, passes=100, 30 maps on autocorr
X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1, k=9)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])

def occ_counts(seed):
    occ = []
    for i in range(30):
        W = ml.train_map(Ztr, 1000*seed + i, 8, passes=100)
        C = ml.links(Ztr, W)
        a = ml.dist(Ztr, W).argmin(1)
        occ.append(int((C.sum(1) > 0).sum()))
    return occ

t0 = time.time()
for s in (0, 1):
    o = occ_counts(s)
    print(f"seed {s}: min {min(o)} max {max(o)} mean {np.mean(o):.1f} sorted {sorted(o)}")
print("time per 30 maps:", time.time()-t0)
print("nodes total:", 8*8)
```

```
script: scripts/step01.py
exit code: 0   time: 3.85 s
--- stdout ---
seed 0: min 63 max 64 mean 64.0 sorted [63, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64]
seed 1: min 63 max 64 mean 64.0 sorted [63, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64]
time per 30 maps: 3.7614290714263916
nodes total: 64

```

## run_python Check best-node and diag-inclusive occupancy discrimination

```python
import numpy as np, time
import movement_lab as ml

X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1, k=9)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])

def occ_counts(seed, mode):
    occ = []
    for i in range(30):
        W = ml.train_map(Ztr, 1000*seed + i, 8, passes=100)
        a = ml.dist(Ztr, W).argmin(1)
        if mode == "best":
            occ.append(int((np.bincount(a, minlength=len(W)) > 0).sum()))
        elif mode == "links_diag":
            C = ml.links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
            occ.append(int((C.sum(1) > 0).sum()))
        else:
            C = ml.links(Ztr, W)
            occ.append(int((C.sum(1) > 0).sum()))
    return occ

for mode in ("best", "links_diag"):
    for s in (0, 1):
        o = occ_counts(s, mode)
        print(f"{mode} seed {s}: min {min(o)} max {max(o)} mean {np.mean(o):.1f} sorted {sorted(o)}")
```

```
script: scripts/step02.py
exit code: 0   time: 7.17 s
--- stdout ---
best seed 0: min 62 max 64 mean 63.7 sorted [62, 63, 63, 63, 63, 63, 63, 63, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64]
best seed 1: min 61 max 64 mean 63.5 sorted [61, 62, 62, 63, 63, 63, 63, 63, 63, 63, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64]
links_diag seed 0: min 63 max 64 mean 64.0 sorted [63, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64]
links_diag seed 1: min 63 max 64 mean 64.0 sorted [63, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64]

```

## run_python Verify the drop-5-maps cluster runs and yields 7 groups

```python
import math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans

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
    maps, size, passes = 30, 8, 100
    Qs, a_list, b_list, occ = [], [], [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        occ.append(int((C.sum(1) > 0).sum()))
        Qs.append(Q); a_list.append(a); b_list.append(b)
    order = np.argsort(occ, kind="stable")   # ascending: worst first
    keep = order[5:]                         # drop 5 with fewest occupied nodes
    n = len(keep)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for j in keep:
        S += Qs[j][np.ix_(a_list[j], a_list[j])] / n
        T += Qs[j][np.ix_(b_list[j], a_list[j])] / n
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

# quick run check on autocorr seed 1
import movement_lab as ml, time
X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1, k=9)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time()-t0,1), "distinct groups", len(set(gtr)|set(gte)), "max", max(gtr))
print("train group counts", np.bincount(gtr, minlength=7))
```

```
script: scripts/step03.py
exit code: 0   time: 2.1 s
--- stdout ---
time 2.0 distinct groups 7 max 6
train group counts [49 46 80 48 52 39 70]

```

## score Drop 5 worst maps by occupied nodes, average remaining 25 co-association matrices

```python
import math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans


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
    maps, size, passes = 30, 8, 100
    Qs, a_list, b_list, occ = [], [], [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        occ.append(int((C.sum(1) > 0).sum()))
        Qs.append(Q)
        a_list.append(a)
        b_list.append(b)
    order = np.argsort(occ, kind="stable")   # ascending: worst first
    keep = order[5:]                         # drop 5 with fewest occupied nodes
    n = len(keep)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for j in keep:
        S += Qs[j][np.ix_(a_list[j], a_list[j])] / n
        T += Qs[j][np.ix_(b_list[j], a_list[j])] / n
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9000, best so far 0.9009 on the same seeds: -0.0009 (standard error 0.0010; children better / worse: 3 / 6)
  rqa       0.6516  (-0.0023)
  autocorr  0.8958  (-0.0035)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9745  (+0.0012)
time 25.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the weighted ensemble: trained 30 robust maps (size=8, passes=100) after qnorm, computed each map's co-association matrix, ranked maps by occupied nodes (non-zero row sums in the links matrix), dropped the 5 with fewest occupied nodes, and averaged the remaining 25 before spectral reading. Scored mean 0.9000 vs the current best 0.9009 (difference -0.0009, standard error 0.0010; 6 children worse, 3 better) — a wash, not an improvement. The likely reason: at size=8 (64 nodes) with ~384 training rows the occupancy measure is saturated (61-64 of 64 nodes occupied on every map), so no map is degenerate and "drop worst 5" picks essentially arbitrary maps — equivalent to simply using 25 random maps instead of 30. The premise (removing maps with many empty nodes reduces ensemble noise) does not hold for this map size; the signal the idea targets is absent.
