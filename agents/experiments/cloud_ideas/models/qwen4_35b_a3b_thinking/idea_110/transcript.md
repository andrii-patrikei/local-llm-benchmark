# Assign test by vote mass

Build S and T exactly as vote_links does with maps=20, size=7, passes=200 after clipping. Compute w,U,d=top_vectors(S,7); lab,_=kmeans(unit_rows(U),7,seed). Row-normalize T by its row sums: A=T/np.maximum(T.sum(1,keepdims=True),1e-12). For each test row i and group g compute score_g=A[i, lab==g].mean(); assign the test group to argmax_g score_g and return lab for training rows.

Why: The current V projection can distort boundary cases; direct group mass uses the same aggregated votes that produced the map, so shuttle/bench boundary segments in autocorr are assigned by the evidence they voted for.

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

... [10432 characters cut] ...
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
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

```

## run_python Time and accuracy of the vote-mass idea on rqa seed 1 fold 0

```python
import numpy as np, time
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, kmeans, unit_rows, hits, GROUPS
from best import cluster as best_cluster

X, y, child = load("rqa")
f = folds(child, 1, 9)
te = f[0]
tr = np.setdiff1d(np.arange(len(y)), te)
A, B = standardize(X[tr], X[te])

t0 = time.time()
gtr, gte = best_cluster(A, B, 1)
print("best time %.1fs" % (time.time()-t0), "acc", hits(gtr, gte, y[tr], y[te]).mean())

def new_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, _ = kmeans(unit_rows(U), GROUPS, seed)
    Am = T / np.maximum(T.sum(1, keepdims=True), 1e-12)
    M = np.zeros((len(Ztr), GROUPS))
    M[np.arange(len(Ztr)), lab] = 1.0
    cnt = M.sum(0)
    M = M / np.where(cnt > 0, cnt, 1)
    scores = Am @ M
    out = scores.argmax(1)
    return lab, out

t0 = time.time()
gtr2, gte2 = new_cluster(A, B, 1)
print("new time %.1fs" % (time.time()-t0), "acc", hits(gtr2, gte2, y[tr], y[te]).mean())
print("groups", np.bincount(gtr2, minlength=7))
```

```
script: scripts/step01.py
exit code: 0   time: 0.63 s
--- stdout ---
best time 0.3s acc 0.8125
new time 0.2s acc 0.8125
groups [48 50 48 63 44 51 80]

```

## run_python Compare best vs vote-mass on all 9 rqa folds, seed 1

```python
import numpy as np, time
from movement_lab import score
from best import cluster as best_cluster

def new_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, _ = kmeans(unit_rows(U), GROUPS, seed)
    Am = T / np.maximum(T.sum(1, keepdims=True), 1e-12)
    M = np.zeros((len(Ztr), GROUPS))
    M[np.arange(len(Ztr)), lab] = 1.0
    cnt = M.sum(0)
    M = M / np.where(cnt > 0, cnt, 1)
    return lab, (Am @ M).argmax(1)

from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS
t0 = time.time()
print("best", score(best_cluster, sets=("rqa",), seeds=(1,)))
print("new ", score(new_cluster, sets=("rqa",), seeds=(1,)))
print("time %.1fs" % (time.time()-t0))
```

```
script: scripts/step02.py
exit code: 0   time: 2.68 s
--- stdout ---
best {'rqa': 0.8055555555555556, 'mean': 0.8055555555555556}
new  {'rqa': 0.8078703703703703, 'mean': 0.8078703703703703}
time 2.6s

```

## run_python Compare on rqa+autocorr, seed 1

```python
import numpy as np, time
from movement_lab import score
from best import cluster as best_cluster
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

def new_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, _ = kmeans(unit_rows(U), GROUPS, seed)
    Am = T / np.maximum(T.sum(1, keepdims=True), 1e-12)
    M = np.zeros((len(Ztr), GROUPS))
    M[np.arange(len(Ztr)), lab] = 1.0
    cnt = M.sum(0)
    M = M / np.where(cnt > 0, cnt, 1)
    return lab, (Am @ M).argmax(1)

t0 = time.time()
print("best", score(best_cluster, sets=("rqa", "autocorr"), seeds=(1,)))
print("new ", score(new_cluster, sets=("rqa", "autocorr"), seeds=(1,)))
print("time %.1fs" % (time.time()-t0))
```

```
script: scripts/step03.py
exit code: 0   time: 4.62 s
--- stdout ---
best {'rqa': 0.8055555555555556, 'autocorr': 0.9652777777777778, 'mean': 0.8854166666666667}
new  {'rqa': 0.8078703703703703, 'autocorr': 0.9606481481481481, 'mean': 0.8842592592592593}
time 4.6s

```

## run_python Quick test of sum and max aggregation within the vote-mass idea

```python
import numpy as np
from movement_lab import score, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

def make(mode):
    def cl(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
        maps, size, passes = 20, 7, 200
        S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
        for i in range(maps):
            W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / maps
            T += Q[np.ix_(b, a)] / maps
        w, U, dd = top_vectors(S, GROUPS)
        lab, _ = kmeans(unit_rows(U), GROUPS, seed)
        Am = T / np.maximum(T.sum(1, keepdims=True), 1e-12)
        M = np.zeros((len(Ztr), GROUPS))
        M[np.arange(len(Ztr)), lab] = 1.0
        cnt = M.sum(0)
        if mode == "mean":
            M = M / np.where(cnt > 0, cnt, 1)
            return lab, (Am @ M).argmax(1)
        if mode == "sum":
            return lab, (Am @ M).argmax(1)
        if mode == "max":
            out = np.empty(len(Zte), int)
            for i in range(len(Zte)):
                row = Am[i]
                sc = [row[lab == g].max() if (lab == g).any() else -1e9 for g in range(GROUPS)]
                out[i] = int(np.argmax(sc))
            return lab, out
    return cl

for mode in ("sum", "max"):
    print(mode, score(make(mode), sets=("rqa", "autocorr"), seeds=(1,)))
```

```
script: scripts/step04.py
exit code: 0   time: 4.63 s
--- stdout ---
sum {'rqa': 0.8055555555555556, 'autocorr': 0.9629629629629629, 'mean': 0.8842592592592593}
max {'rqa': 0.7986111111111112, 'autocorr': 0.9629629629629629, 'mean': 0.880787037037037}

```

## score Test assignment by mean vote mass per group (A[i, lab==g].mean) instead of spectral V projection

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, _ = kmeans(unit_rows(U), GROUPS, seed)
    A = T / np.maximum(T.sum(1, keepdims=True), 1e-12)
    M = np.zeros((len(Ztr), GROUPS))
    M[np.arange(len(Ztr)), lab] = 1.0
    cnt = M.sum(0)
    M = M / np.where(cnt > 0, cnt, 1)
    return lab, (A @ M).argmax(1)
```

```
mean 0.8880, best so far 0.8872 on the same seeds: +0.0009 (standard error 0.0011; children better / worse: 5 / 4)
  rqa       0.8142  (+0.0035)
  autocorr  0.9618  (-0.0017)
time 2.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built exactly the proposed idea: same 20 short robust maps (size 7, 200 passes, clipping at ±2) as vote_links, then instead of the eigenvalue-weighted spectral projection V for test rows, row-normalized T (A = T / row sums) and assigned each test row to the group with the highest mean vote mass A[i, lab==g] over its training rows. Local runs on rqa+autocorr seed 1 also tested sum and max aggregation — all three within ±0.005 of each other and of the current best. Official score: mean 0.8880 vs best 0.8872 (+0.0009, standard error 0.0011; rqa +0.0035, autocorr −0.0017; children better/worse 5/4). This is below the meaningful-difference threshold, so the idea neither wins nor loses; I did not rescue it with further variants. Most likely reason (guess): T enters both the old V projection and the new vote mass, so the two assignments agree on nearly every row — the projection's eigenvalue weighting (U/w) and the row normalization only reshuffle a handful of boundary segments (e.g. shuttle/bench in autocorr), too few rows to move accuracy. The direct group-mass rule is simpler and equally good, but it is not an improvement.
