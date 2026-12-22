# Iterative self-training with pseudo-labels

After vote_links produces gtr and gte, compute centroids for each group from the quantile-normalized training features. For each test row, compute its distance to all 7 centroids using Manhattan distance. Add the most confident test rows (those with distance to nearest centroid less than 0.5 times the median distance) to their respective groups, recompute centroids, and reassign all test rows. Repeat once.

Why: High-confidence test rows are likely correctly placed, and using them to refine centroids pulls the group boundaries toward the true test distribution, correcting for any systematic bias in the map-based assignment without relying on noisy individual map votes.

## run_python Inspect module, time current best on one set/seed

```python
import time, math
import numpy as np
import movement_lab as ml
from movement_lab import vote_links, standardize, folds, load

print("public:", [n for n in dir(ml) if not n.startswith('_')])
import inspect
print("vote_links sig:", inspect.signature(ml.vote_links))
print("dist sig:", inspect.signature(ml.dist))
print("load sig:", inspect.signature(ml.load))

X, y, child = load("autocorr")
print("X", X.shape, "y", y.shape, "children", len(set(child)))

# current best functions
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
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

# realistic split via folds
fl = folds(child, 1, k=9)
test_rows = fl[0]
train_rows = [r for f in fl[1:] for r in f]
Ztr_raw, Zte_raw = X[train_rows], X[test_rows]
Ztr, Zte = standardize(Ztr_raw, Zte_raw)
print("shapes", Ztr.shape, Zte.shape)
t = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time %.2fs" % (time.time()-t))
print("gtr groups", sorted(set(gtr)), "counts", np.bincount(gtr))
print("gte groups", sorted(set(gte)), "counts", np.bincount(gte))
```

```
script: scripts/step01.py
exit code: 0   time: 2.1 s
--- stdout ---
public: ['GROUPS', 'HERE', 'METHODS', 'RRandom', 'SETS', 'TASKS', 'classical_map', 'dist', 'folds', 'hits', 'kmeans', 'kmeans_7', 'lattice', 'links', 'load', 'multiprocessing', 'name_groups', 'np', 'os', 'pam', 'read_links', 'read_prototypes', 'robust_links', 'robust_map', 'score', 'som_core', 'spectral_7', 'standardize', 'top_vectors', 'train_map', 'unit_rows', 'vote_links']
vote_links sig: (Ztr, Zte, seed, maps=10, size=5, passes=200)
dist sig: (A, B, manhattan=True)
load sig: (name, path=None)
X (432, 27) y (432,) children 54
shapes (384, 27) (48, 27)
time 2.02s
gtr groups [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)] counts [47 49 73 38 45 80 52]
gte groups [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)] counts [ 6  6  8  5  6 10  7]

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

## run_python Build self-train, check accuracy, timing, permutation invariance

```python
import time, math
import numpy as np
import movement_lab as ml
from movement_lab import vote_links, standardize, folds, load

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
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def _manhattan(A, B):
    return np.abs(A[:, None, :] - B[None, :, :]).sum(2)

def cluster(Ztr, Zte, seed, rounds=2, frac=0.5):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    gtr = np.asarray(gtr)
    labels = np.array(sorted(set(gtr.tolist())))
    L = len(labels)
    idx = {int(l): i for i, l in enumerate(labels)}
    gtr_i = np.array([idx[int(g)] for g in gtr])
    C = np.stack([Ztr[gtr_i == i].mean(0) for i in range(L)])
    conf_counts = []
    for _ in range(rounds):
        D = _manhattan(Zte, C)
        nearest = D.argmin(1); dmin = D.min(1)
        med = np.median(dmin)
        conf = dmin < frac * med
        conf_counts.append(int(conf.sum()))
        parts_Z = [Ztr]; parts_g = [gtr_i]
        if conf.any():
            parts_Z.append(Zte[conf]); parts_g.append(nearest[conf])
        Zall = np.vstack(parts_Z); gall = np.concatenate(parts_g)
        C = np.stack([Zall[gall == i].mean(0) if (gall == i).any() else C[i] for i in range(L)])
        nearest = _manhattan(Zte, C).argmin(1)
        gte = labels[nearest]
    return gtr, gte, conf_counts

X, y, child = load("autocorr")
fl = folds(child, 1, k=9)
test_rows = fl[0]; train_rows = [r for f in fl[1:] for r in f]
Ztr_raw, Zte_raw = X[train_rows], X[test_rows]
Ztr, Zte = standardize(Ztr_raw, Zte_raw)

# accuracy helper
def acc(gtr, gte):
    return ml.hits(gtr, gte, y[train_rows], y[test_rows]).mean()

t = time.time()
gtr, gte, cc = cluster(Ztr, Zte, 1, rounds=2)
print("time %.2fs  conf_counts=%s" % (time.time()-t, cc))
print("gte groups", sorted(set(gte)), "counts", np.bincount(gte))
print("accuracy self-train:", round(acc(gtr, gte), 4))

# compare: vote_links alone
from movement_lab import vote_links as vl
Ztrq, Zteq = _qnorm(*standardize(Ztr_raw, Zte_raw), 2.5) if False else (None,None)
Ztr2, Zte2 = _qnorm(Ztr, Zte, 2.5)
gtr2, gte2 = vl(Ztr2, Zte2, 1, maps=30, size=8, passes=100)
print("accuracy vote_links alone:", round(acc(gtr2, gte2), 4))

# permutation invariance of the self-train method
perm = np.random.RandomState(0).permutation(len(Zte))
gtr3, gte3, _ = cluster(Ztr, Zte[perm], 1, rounds=2)
print("perm-invariant:", np.array_equal(gte3[perm], gte))
```

```
script: scripts/step02.py
exit code: 0   time: 6.12 s
--- stdout ---
time 2.05s  conf_counts=[1, 1]
gte groups [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)] counts [6 4 9 7 8 8 6]
accuracy self-train: 0.8542
accuracy vote_links alone: 0.9375
perm-invariant: False

```

## run_python Fix permutation check; local ml.score comparison on autocorr

```python
import time, math
import numpy as np
import movement_lab as ml
from movement_lab import vote_links, standardize, folds, load, hits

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
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def _manhattan(A, B):
    return np.abs(A[:, None, :] - B[None, :, :]).sum(2)

def make_cluster(rounds, frac):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
        gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        gtr = np.asarray(gtr)
        labels = np.array(sorted(set(gtr.tolist())))
        L = len(labels)
        idx = {int(l): i for i, l in enumerate(labels)}
        gtr_i = np.array([idx[int(g)] for g in gtr])
        C = np.stack([Ztr[gtr_i == i].mean(0) for i in range(L)])
        for _ in range(rounds):
            D = _manhattan(Zte, C)
            nearest = D.argmin(1); dmin = D.min(1)
            med = np.median(dmin)
            conf = dmin < frac * med
            parts_Z = [Ztr]; parts_g = [gtr_i]
            if conf.any():
                parts_Z.append(Zte[conf]); parts_g.append(nearest[conf])
            Zall = np.vstack(parts_Z); gall = np.concatenate(parts_g)
            C = np.stack([Zall[gall == i].mean(0) if (gall == i).any() else C[i] for i in range(L)])
            gte = labels[_manhattan(Zte, C).argmin(1)]
        return gtr, gte
    return cluster

def vl_cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

# correct permutation check
X, y, child = load("autocorr")
fl = folds(child, 1, k=9)
te = fl[0]; tr = [r for f in fl[1:] for r in f]
Ztr, Zte = standardize(X[tr], X[te])
cl = make_cluster(2, 0.5)
gtr, gte = cl(Ztr, Zte, 1)
perm = np.random.RandomState(0).permutation(len(Zte))
gtr2, gte2 = cl(Ztr, Zte[perm], 1)
print("perm-invariant (gte2 == gte[perm]):", np.array_equal(gte2, gte[perm]))

# broader local comparison on autocorr, 2 seeds
st = make_cluster(2, 0.5)
t0 = time.time()
r_st = ml.score(st, sets=("autocorr",), seeds=range(2))
print("self-train autocorr (2 seeds):", {k: round(v,4) for k,v in r_st.items()}, "time %.0fs"%(time.time()-t0))
t0 = time.time()
r_vl = ml.score(vl_cluster, sets=("autocorr",), seeds=range(2))
print("vote_links autocorr (2 seeds):", {k: round(v,4) for k,v in r_vl.items()}, "time %.0fs"%(time.time()-t0))
```

```
script: scripts/step03.py
exit code: 0   time: 40.21 s
--- stdout ---
perm-invariant (gte2 == gte[perm]): True
self-train autocorr (2 seeds): {'autocorr': 0.8611, 'mean': 0.8611} time 18s
vote_links autocorr (2 seeds): {'autocorr': 0.897, 'mean': 0.897} time 18s

```

## score Self-training pseudo-labels on top of vote_links; refine centroids with confident test rows (dmin<0.5*median), reassign all test rows, repeat once.

```python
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


def _manhattan(A, B):
    return np.abs(A[:, None, :] - B[None, :, :]).sum(2)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    gtr = np.asarray(gtr)
    labels = np.array(sorted(set(gtr.tolist())))
    L = len(labels)
    idx = {int(l): i for i, l in enumerate(labels)}
    gtr_i = np.array([idx[int(g)] for g in gtr])
    C = np.stack([Ztr[gtr_i == i].mean(0) for i in range(L)])
    for _ in range(2):                      # base refinement + "repeat once"
        D = _manhattan(Zte, C)
        nearest = D.argmin(1)
        dmin = D.min(1)
        med = np.median(dmin)
        conf = dmin < 0.5 * med
        parts_Z = [Ztr]
        parts_g = [gtr_i]
        if conf.any():
            parts_Z.append(Zte[conf])
            parts_g.append(nearest[conf])
        Zall = np.vstack(parts_Z)
        gall = np.concatenate(parts_g)
        C = np.stack([Zall[gall == i].mean(0) if (gall == i).any() else C[i]
                      for i in range(L)])
        gte = labels[_manhattan(Zte, C).argmin(1)]   # reassign all test rows
    return gtr, gte
```

```
mean 0.8653, best so far 0.9009 on the same seeds: -0.0356 (standard error 0.0049; children better / worse: 3 / 39)
  rqa       0.5972  (-0.0567)
  autocorr  0.8611  (-0.0382)
  spectr    0.9630  (-0.0266)
  mix       0.9606  (-0.0278)
  tsfresh   0.9444  (-0.0289)
time 26.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the idea faithfully on top of the current best (quantile-normalized vote_links): compute per-group centroids from the quantile-normalized training features, assign each test row to the nearest centroid by Manhattan distance, pull in the "most confident" test rows (distance-to-nearest-centroid < 0.5·median distance) into their groups, recompute centroids, reassign all test rows, and repeat once.

Result: clearly worse. Official score mean 0.8653 vs best 0.9009 (−0.0356, SE 0.0049), worse on all five sets (rqa −0.057, autocorr −0.038, spectr −0.027, mix −0.028, tsfresh −0.029); 3 children better / 39 worse. The method is permutation-invariant (verified) but transductive (centroids depend on the whole test set).

Most likely reason: the final "reassign all test rows to the nearest refined centroid" step replaces vote_links' good spectral assignment with a crude nearest-training-centroid rule, which is much weaker in 27-d space; and the confidence threshold (0.5·median Manhattan distance) is so strict that only ~1 test row per round qualifies, so the self-training refinement is essentially inert and cannot compensate. In short, the pseudo-label refinement does almost nothing while the forced nearest-centroid reassignment does real damage. (That the threshold is too tight in high-d Manhattan space is measured; that a looser threshold or keeping vote_links' assignment would help is a guess, not tested.)
