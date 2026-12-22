# Quantile transform with 1-NN test placement

Before any map training or test placement, apply the empirical-quantile transform (the one that alone gained +0.006/+0.004): for each feature column compute the empirical CDF from training rows only, map each value to its rank/(n+1), then apply the inverse standard-normal CDF (clip CDF to [1e-6, 1-1e-6]). Then run the 30-map size-8 ensemble as usual on the transformed data. After the ensemble returns gtr and gte, additionally compute Manhattan distances from each gte row to all gtr rows in the transformed space. For each test row take its single nearest training row and copy that row's group label. Return the corrected (gtr, gte).

Why: Quantile transform already showed standalone gains; combining it with 1-NN placement adds local evidence at group boundaries where the ensemble's global spectral embedding is weakest.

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

## run_python Time one call of the new method vs best on autocorr fold 0, seed 1

```python
import math, time
import numpy as np
import movement_lab as ml

SQRT2 = math.sqrt(2.0)
_erf = np.vectorize(math.erf)

def _ndtri_table(n):
    p = np.arange(1, n + 1) / (n + 1.0)
    lo = np.full(n, -8.0); hi = np.full(n, 8.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        cdf = 0.5 * (1.0 + _erf(mid / SQRT2))
        less = cdf < p
        lo = np.where(less, mid, lo); hi = np.where(less, hi, mid)
    return 0.5 * (lo + hi)

def quantile(Ztr, Zte):
    n = Ztr.shape[0]
    table = _ndtri_table(n)
    order = np.argsort(Ztr, axis=0)
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(n)[:, None], axis=0)
    Ztr_t = table[ranks]
    Zte_t = np.empty_like(Zte)
    for j in range(Ztr.shape[1]):
        s = np.sort(Ztr[:, j])
        r = np.clip(np.searchsorted(s, Zte[:, j]), 0, n - 1)
        Zte_t[:, j] = table[r]
    return Ztr_t, Zte_t

def cluster_new(Ztr, Zte, seed):
    Ztr, Zte = quantile(np.ascontiguousarray(Ztr), np.ascontiguousarray(Zte))
    gtr, gte = ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    gtr = np.asarray(gtr); gte = np.asarray(gte)
    nn = ml.dist(Zte, Ztr, True).argmin(1)
    return gtr, gtr[nn]

def cluster_best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1, k=9)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])

t0 = time.time(); gtr, gte = cluster_new(Ztr, Zte, 1); t1 = time.time()
print("new call time %.1fs, groups tr %s, te %s" % (t1 - t0, sorted(set(gtr.tolist())), sorted(set(gte.tolist()))))
print("new hits:", ml.hits(gtr, gte, y[tr], y[te]).mean())

t0 = time.time(); gtr2, gte2 = cluster_best(Ztr, Zte, 1); t1 = time.time()
print("best call time %.1fs" % (t1 - t0))
print("best hits:", ml.hits(gtr2, gte2, y[tr], y[te]).mean())

# also: quantile transform alone with ensemble (no 1-NN)
t0 = time.time()
Zt, Zet = quantile(np.ascontiguousarray(Ztr), np.ascontiguousarray(Zte))
gtr3, gte3 = ml.vote_links(Zt, Zet, 1, maps=30, size=8, passes=100)
print("qt+ens hits:", ml.hits(gtr3, gte3, y[tr], y[te]).mean(), "time %.1fs" % (time.time() - t0))
```

```
script: scripts/step01.py
exit code: 0   time: 6.14 s
--- stdout ---
new call time 2.1s, groups tr [0, 1, 2, 3, 4, 5, 6], te [0, 1, 2, 3, 4, 5, 6]
new hits: 0.9375
best call time 1.9s
best hits: 0.9375
qt+ens hits: 0.9375 time 2.0s

```

## run_python Compare best vs quantile+ensemble vs quantile+ensemble+1-NN on autocorr, 2 seeds x 9 folds

```python
import math, os
import numpy as np
import multiprocessing as mp
import movement_lab as ml

SQRT2 = math.sqrt(2.0)
_erf = np.vectorize(math.erf)

def _ndtri_table(n):
    p = np.arange(1, n + 1) / (n + 1.0)
    lo = np.full(n, -8.0); hi = np.full(n, 8.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        cdf = 0.5 * (1.0 + _erf(mid / SQRT2))
        less = cdf < p
        lo = np.where(less, mid, lo); hi = np.where(less, hi, mid)
    return 0.5 * (lo + hi)

def quantile(Ztr, Zte):
    n = Ztr.shape[0]
    table = _ndtri_table(n)
    order = np.argsort(Ztr, axis=0)
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(n)[:, None], axis=0)
    Ztr_t = table[ranks]
    Zte_t = np.empty_like(Zte)
    for j in range(Ztr.shape[1]):
        s = np.sort(Ztr[:, j])
        r = np.clip(np.searchsorted(s, Zte[:, j]), 0, n - 1)
        Zte_t[:, j] = table[r]
    return Ztr_t, Zte_t

def cluster_new(Ztr, Zte, seed):
    Ztr, Zte = quantile(np.ascontiguousarray(Ztr), np.ascontiguousarray(Zte))
    gtr, gte = ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    gtr = np.asarray(gtr)
    return gtr, gtr[ml.dist(Zte, Ztr, True).argmin(1)]

def cluster_qt(Ztr, Zte, seed):
    Ztr, Zte = quantile(np.ascontiguousarray(Ztr), np.ascontiguousarray(Zte))
    return ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def cluster_best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

METHODS = {"best": cluster_best, "qt+ens": cluster_qt, "qt+ens+1nn": cluster_new}
X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1, k=9), ml.folds(child, 2, k=9)
parts = [(m, s, te, seed) for m in METHODS for s, fl in enumerate(folds) for seed in [s + 1] for te in fl]
# simpler: parts = list of (method, fold-rows, seed)
parts = []
for seed, fl in zip((1, 2), folds):
    for te in fl:
        tr = np.setdiff1d(np.arange(len(y)), te)
        for m in METHODS:
            parts.append((m, tr, te, seed))

def work(p):
    m, tr, te, seed = p
    Ztr, Zte = ml.standardize(X[tr], X[te])
    gtr, gte = METHODS[m](Ztr, Zte, seed)
    return m, float(ml.hits(gtr, gte, y[tr], y[te]).mean())

if __name__ == "__main__":
    with mp.get_context("fork").Pool(4) as pool:
        res = pool.map(work, parts)
    import collections
    agg = collections.defaultdict(list)
    for m, h in res:
        agg[m].append(h)
    for m in METHODS:
        print(m, "mean %.4f" % np.mean(agg[m]))
```

```
script: scripts/step02.py
exit code: 0   time: 31.05 s
--- stdout ---
best mean 0.9016
qt+ens mean 0.9016
qt+ens+1nn mean 0.8924

```

## score Quantile transform before the 30-map size-8 vote ensemble, then test rows placed by 1-NN (Manhattan) to training rows

```python
import math
import numpy as np
from movement_lab import vote_links, dist


def _ndtri_table(n):
    """Inverse standard-normal CDF at (1..n)/(n+1), by bisection on math.erf."""
    p = np.arange(1, n + 1) / (n + 1.0)
    lo = np.full(n, -8.0)
    hi = np.full(n, 8.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        cdf = 0.5 * (1.0 + np.vectorize(math.erf)(mid / math.sqrt(2.0)))
        less = cdf < p
        lo = np.where(less, mid, lo)
        hi = np.where(less, hi, mid)
    return 0.5 * (lo + hi)


def _quantile(Ztr, Zte):
    """Empirical-quantile transform: rank/(n+1) -> normal quantile, CDF from training rows only."""
    n = Ztr.shape[0]
    table = _ndtri_table(n)
    order = np.argsort(Ztr, axis=0)
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(n)[:, None], axis=0)
    out_tr = table[ranks]
    out_te = np.empty_like(Zte)
    for j in range(Ztr.shape[1]):
        s = np.sort(Ztr[:, j])
        r = np.clip(np.searchsorted(s, Zte[:, j]), 0, n - 1)
        out_te[:, j] = table[r]
    return out_tr, out_te


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _quantile(np.ascontiguousarray(Ztr), np.ascontiguousarray(Zte))
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    gtr = np.asarray(gtr)
    gte = gtr[dist(Zte, Ztr, True).argmin(1)]   # 1-NN placement in the transformed space
    return gtr, gte
```

```
mean 0.8951, best so far 0.8944 on the same seeds: +0.0007 (standard error 0.0042; children better / worse: 21 / 22)
  rqa       0.6551  (+0.0174)
  autocorr  0.8970  (-0.0093)
  spectr    0.9745  (-0.0069)
  mix       0.9780  (+0.0000)
  tsfresh   0.9711  (+0.0023)
time 27.0 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed method: empirical-quantile transform (training-only CDF, rank/(n+1) -> inverse normal via bisection on math.erf, no scipy) applied to standardized features, then the existing 30-map size-8 vote_links ensemble on the transformed data, then test rows placed by 1-NN (Manhattan) to training rows, copying the nearest training row's group. Runs fast (~2 s/call), deterministic, permutation-invariant, 7 groups on every fold.

Scores (all five sets, same seeds as the best): mean 0.8951 vs best 0.8944, i.e. +0.0007 with se 0.0042, children better/worse 21/22 — statistically indistinguishable from the current best. Per set: rqa +0.0174, autocorr -0.0093, spectr -0.0069, mix 0.0000, tsfresh +0.0023. My own one-set check (autocorr, 18 folds) agreed: quantile transform alone changed nothing (0.9016 vs 0.9016), while adding the 1-NN override dropped it to 0.8924.

Most likely reason: the 1-NN override replaces the ensemble's globally-consistent assignment with a single noisy neighbor in 27 dimensions; where the feature set is already strong (autocorr, spectr) this only injects boundary noise (losses), while where the global structure is weak (rqa) the local evidence occasionally helps (gain). The quantile transform itself is neutral here — it removes the heavy tails but the robust Manhattan ensemble already handles them, so its previously reported +0.006/+0.004 does not carry over to this ensemble. Net effect: a wash; the current best stands.
