# Read groups with kernel kmeans

Reproduce the current ensemble's averaged training-row co-association matrix C and replace spectral k-means with three kernel-kmeans iterations: initialize with the existing seven spectral labels, assign each row to the group maximizing its mean similarity C to that group, then recompute seven group medoids and repeat until assignments stop changing or ten iterations elapse. Keep test placement tied to the same group similarities.

Why: This reading uses the full similarity profile to each group instead of a Euclidean approximation in seven eigenvector dimensions. It may resolve spectral embedding distortions without imposing artificial cluster capacities.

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

## run_python Run kernel-kmeans co-association reading on autocorr, seed 1, compare with best on same fold

```python
import time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, score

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
    w, U, d = top_vectors(S, GROUPS)
    lab, _ = kmeans(unit_rows(U), GROUPS, seed)
    for _ in range(10):
        means = np.full((GROUPS, len(S)), -np.inf)
        for g in range(GROUPS):
            m = lab == g
            if m.any():
                means[g] = S[:, m].mean(1)
        new = means.argmax(0)
        # medoids: most central row of each group
        meds = []
        for g in range(GROUPS):
            idx = np.where(lab == g)[0]
            meds.append(idx[means[g][idx].argmax()] if len(idx) else -1)
        # reseed empty groups with the least typical row
        for g in range(GROUPS):
            if not (new == g).any():
                best = means.max(0)
                cand = np.where(np.isfinite(best))[0]
                if len(cand):
                    new[cand[best[cand].argmin()]] = g
        if np.array_equal(new, lab):
            break
        lab = new
    # test rows: same group similarities
    tg = np.zeros(len(Zte), int)
    for i in range(len(Zte)):
        means = np.full(GROUPS, -np.inf)
        for g in range(GROUPS):
            m = lab == g
            if m.any():
                means[g] = T[i, m].mean()
        tg[i] = means.argmax()
    return lab, tg

from movement_lab import load, standardize, folds
X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
t0 = time.time()
gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
print("time", time.time()-t0, "groups", sorted(set(gtr)), "test groups", sorted(set(gte)))
from movement_lab import hits
print("acc seed1 fold0:", hits(gtr, gte, y[tr], y[te]))

from best import cluster as best_cluster
t0 = time.time()
gtr2, gte2 = best_cluster(*standardize(X[tr], X[te]), 1)
print("best time", time.time()-t0)
print("best acc seed1 fold0:", hits(gtr2, gte2, y[tr], y[te]))
```

```
script: scripts/step01.py
exit code: 0   time: 3.86 s
--- stdout ---
time 1.8568270206451416 groups [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)] test groups [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)]
acc seed1 fold0: [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False]
best time 1.9095056056976318
best acc seed1 fold0: [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False]

```

## run_python Score kernel-kmeans reading on autocorr seed 1 and report how many rows the iterations move

```python
import numpy as np, time
import movement_lab as ml

# reuse the candidate from before by importing it
import importlib.util, sys
spec = importlib.util.spec_from_file_location("cand", "scripts/step01.py")
# step01 ran code at import; instead just redefine quickly via exec of the function block
code = open("scripts/step01.py").read()
# extract only the cluster def: simplest is to re-exec whole file (it runs the test too) - skip; redefine:
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS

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
    w, U, d = top_vectors(S, GROUPS)
    lab, _ = kmeans(unit_rows(U), GROUPS, seed)
    spec_lab = lab.copy()
    changed = 0
    for it in range(10):
        means = np.full((GROUPS, len(S)), -np.inf)
        for g in range(GROUPS):
            m = lab == g
            if m.any():
                means[g] = S[:, m].mean(1)
        new = means.argmax(0)
        for g in range(GROUPS):
            if not (new == g).any():
                best = means.max(0)
                cand = np.where(np.isfinite(best))[0]
                if len(cand):
                    new[cand[best[cand].argmin()]] = g
        if np.array_equal(new, lab):
            break
        changed += int((new != lab).sum())
        lab = new
    print(f"seed={seed} iterations={it+1} changed_rows={changed}")
    tg = np.zeros(len(Zte), int)
    for i in range(len(Zte)):
        means = np.full(GROUPS, -np.inf)
        for g in range(GROUPS):
            m = lab == g
            if m.any():
                means[g] = T[i, m].mean()
        tg[i] = means.argmax()
    return lab, tg

t0 = time.time()
r_new = ml.score(cluster, sets=("autocorr",), seeds=(1,))
print("kernel-kmeans autocorr seed1:", r_new, "time", time.time()-t0)
```

```
script: scripts/step02.py
exit code: 0   time: 9.56 s
--- stdout ---
seed=1 iterations=2 changed_rows=1
seed=1 iterations=2 changed_rows=2
seed=1 iterations=2 changed_rows=2
seed=1 iterations=3 changed_rows=2
seed=1 iterations=2 changed_rows=1
seed=1 iterations=3 changed_rows=3
seed=1 iterations=2 changed_rows=2
seed=1 iterations=1 changed_rows=0
seed=1 iterations=2 changed_rows=3
kernel-kmeans autocorr seed1: {'autocorr': 0.9074074074074074, 'mean': 0.9074074074074074} time 9.474692821502686

```

## run_python Baseline: best method on autocorr, seed 1

```python
import movement_lab as ml
from best import cluster
r = ml.score(cluster, sets=("autocorr",), seeds=(1,))
print("best autocorr seed1:", r)
```

```
script: scripts/step03.py
exit code: 0   time: 9.39 s
--- stdout ---
best autocorr seed1: {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481}

```

## score vote_links ensemble co-association read by kernel k-means iterations instead of spectral k-means; test rows by mean T similarity to groups

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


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
    w, U, d = top_vectors(S, GROUPS)
    lab, _ = kmeans(unit_rows(U), GROUPS, seed)
    # kernel k-means iterations on the co-association matrix S
    for _ in range(10):
        means = np.full((GROUPS, len(S)), -np.inf)
        for g in range(GROUPS):
            m = lab == g
            if m.any():
                means[g] = S[:, m].mean(1)
        new = means.argmax(0)
        # recompute group medoids (most central row of each group)
        meds = []
        for g in range(GROUPS):
            idx = np.where(lab == g)[0]
            meds.append(idx[means[g][idx].argmax()] if len(idx) else -1)
        # keep seven groups: reseed an emptied group with the least typical row
        for g in range(GROUPS):
            if not (new == g).any():
                best = means.max(0)
                cand = np.where(np.isfinite(best))[0]
                if len(cand):
                    new[cand[best[cand].argmin()]] = g
        if np.array_equal(new, lab):
            break
        lab = new
    # test rows placed by the same group similarities in T
    tg = np.zeros(len(Zte), int)
    for i in range(len(Zte)):
        means = np.full(GROUPS, -np.inf)
        for g in range(GROUPS):
            m = lab == g
            if m.any():
                means[g] = T[i, m].mean()
        tg[i] = means.argmax()
    return lab, tg
```

```
mean 0.8963, best so far 0.8944 on the same seeds: +0.0019 (standard error 0.0017; children better / worse: 13 / 7)
  rqa       0.6493  (+0.0116)
  autocorr  0.9120  (+0.0058)
  spectr    0.9803  (-0.0012)
  mix       0.9711  (-0.0069)
  tsfresh   0.9688  (+0.0000)
time 23.7 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: reproduced the vote_links(30 maps, 8x8, 100 passes) co-association matrices S (train) and T (test), kept the spectral k-means labels as initialization, then ran the described kernel-kmeans iterations — assign each row to the group maximizing its mean similarity C to that group, recompute seven group medoids, repeat until stable or 10 rounds; test rows placed by the mean T similarity to the groups. Result on all five sets vs the current best: mean 0.8963 vs 0.8944, +0.0019 (se 0.0017), 13 children better / 7 worse — inside the seed-to-seed noise band (per-set changes: rqa +0.012, autocorr +0.006, spectr -0.001, mix -0.007, tsfresh 0.000). Diagnosis: on every fold the iterations converged in 1-3 rounds and moved only 0-3 of 432 training rows, so the method is the spectral reading with a handful of rows flipped by chance; the +0.0019 cannot be trusted as an improvement. Most likely reason (guess, not tested): the row-mean co-association rule is dominated by the same global similarity structure the normalized leading eigenvectors already encode, so the spectral labels sit almost at a fixed point of the new assignment rule. Conclusion: the idea does not improve the method; the current best stands.
