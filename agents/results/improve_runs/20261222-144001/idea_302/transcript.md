# Rank-normalize occupancy vs. link counts separately

For each map, compute C = links(Z, W) and occ = bincount(a, minlength=len(W)). Convert occ to a rank: occ_rank[i] = rank of occ[i] among all node occupancies, divided by (len(W)-1), so values are in [0, 1]. Convert C to a rank: for each nonzero entry C[i,j], compute its rank among all nonzero entries of C, divided by the count of nonzero entries minus 1. Then build Q_i = rank_C_normalized + rank_occ_normalized, where rank_occ is placed only on the diagonal. This replaces the current fixed 2.0 multiplier. Normalize Q_i by its row sums before adding to S.

Why: The current fixed ratio (2.0 vs. raw link counts) is arbitrary and may over-weight occupancy relative to genuine connectivity for some maps; rank normalization makes the two evidence types commensurate regardless of each map's node occupancy distribution.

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

## run_python Test the rank-normalized vote_links variant on rqa, seed 1

```python
import time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, score


def avg_ranks(v):
    o = np.argsort(v, kind="stable")
    r = np.empty(len(v))
    r[o] = np.arange(len(v))
    sv = v[o]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def cluster_rank(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        n = len(W)
        C = links(Ztr, W)
        occ = np.bincount(a, minlength=n).astype(float)
        occ_rank = np.argsort(np.argsort(occ, kind="stable"), kind="stable") / (n - 1)
        vals = C.ravel()
        idx = np.flatnonzero(vals)
        cnt = len(idx)
        M = np.zeros((n, n))
        if cnt > 1:
            M.flat[idx] = avg_ranks(vals[idx]) / (cnt - 1)
        d = np.arange(n)
        M[d, d] += occ_rank            # diagonal only
        M /= np.maximum(M.sum(1, keepdims=True), 1e-12)
        S += M[np.ix_(a, a)] / maps
        T += M[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


# quick sanity: one fold, one set
X, y, child = __import__("movement_lab").load("rqa")
from movement_lab import folds, standardize
f = folds(child, 1, k=9)[0]
tr = np.setdiff1d(np.arange(len(y)), f)
Ztr, Zte = standardize(X[tr], X[f])
t0 = time.time()
gtr, gte = cluster_rank(Ztr, Zte, 1)
print("time", round(time.time() - t0, 1), "groups", len(set(gtr) | set(gte)))

t0 = time.time()
acc = score(cluster_rank, sets=("rqa",), seeds=(1,))
print("rank version:", acc, "time", round(time.time() - t0, 1))
```

```
script: scripts/step01.py
exit code: 0   time: 9.92 s
--- stdout ---
time 1.7 groups 7
rank version: {'rqa': 0.8078703703703703, 'mean': 0.8078703703703703} time 8.1

```

## run_python Baseline: current best on rqa, seed 1

```python
from movement_lab import score
import best, time

t0 = time.time()
acc = score(best.cluster, sets=("rqa",), seeds=(1,))
print("best:", acc, "time", round(time.time() - t0, 1))
```

```
script: scripts/step02.py
exit code: 0   time: 8.98 s
--- stdout ---
best: {'rqa': 0.8055555555555556, 'mean': 0.8055555555555556} time 8.9

```

## run_python Compare rank variant vs best on rqa and autocorr, seeds 1-3

```python
import time
import numpy as np
from movement_lab import score, load, folds, standardize
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS
import best

def avg_ranks(v):
    o = np.argsort(v, kind="stable")
    r = np.empty(len(v))
    r[o] = np.arange(len(v))
    sv = v[o]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r

def cluster_rank(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        n = len(W)
        C = links(Ztr, W)
        occ = np.bincount(a, minlength=n).astype(float)
        occ_rank = np.argsort(np.argsort(occ, kind="stable"), kind="stable") / (n - 1)
        vals = C.ravel()
        idx = np.flatnonzero(vals)
        cnt = len(idx)
        M = np.zeros((n, n))
        if cnt > 1:
            M.flat[idx] = avg_ranks(vals[idx]) / (cnt - 1)
        d = np.arange(n)
        M[d, d] += occ_rank
        M /= np.maximum(M.sum(1, keepdims=True), 1e-12)
        S += M[np.ix_(a, a)] / maps
        T += M[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
for s in ("rqa", "autocorr"):
    for seed in (1, 2, 3):
        b = score(best.cluster, sets=(s,), seeds=(seed,))[s]
        r = score(cluster_rank, sets=(s,), seeds=(seed,))[s]
        print(s, seed, "best %.4f  rank %.4f  diff %+.4f" % (b, r, r - b))
print("total time", round(time.time() - t0, 1))
```

```
script: scripts/step03.py
exit code: 0   time: 105.65 s
--- stdout ---
rqa 1 best 0.8056  rank 0.8079  diff +0.0023
rqa 2 best 0.8009  rank 0.8079  diff +0.0069
rqa 3 best 0.8102  rank 0.8125  diff +0.0023
autocorr 1 best 0.9653  rank 0.9653  diff +0.0000
autocorr 2 best 0.9653  rank 0.9630  diff -0.0023
autocorr 3 best 0.9630  rank 0.9630  diff +0.0000
total time 105.6

```

## score vote_links with rank-normalized link counts and occupancies, row-normalized, replacing the 2.0*occ diagonal

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


def _avg_ranks(v):
    """Average rank of each value (ties share the mean rank)."""
    o = np.argsort(v, kind="stable")
    r = np.empty(len(v))
    r[o] = np.arange(len(v))
    sv = v[o]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        n = len(W)
        C = links(Ztr, W)
        occ = np.bincount(a, minlength=n).astype(float)
        occ_rank = np.argsort(np.argsort(occ, kind="stable"), kind="stable") / (n - 1)
        vals = C.ravel()
        idx = np.flatnonzero(vals)
        cnt = len(idx)
        M = np.zeros((n, n))
        if cnt > 1:
            M.flat[idx] = _avg_ranks(vals[idx]) / (cnt - 1)
        d = np.arange(n)
        M[d, d] += occ_rank                      # occupancy only on the diagonal
        M /= np.maximum(M.sum(1, keepdims=True), 1e-12)
        S += M[np.ix_(a, a)] / 20
        T += M[np.ix_(b, a)] / 20
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8883, best so far 0.8872 on the same seeds: +0.0012 (standard error 0.0017; children better / worse: 9 / 6)
  rqa       0.8119  (+0.0012)
  autocorr  0.9647  (+0.0012)
time 22.7 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: replaced vote_links' fixed diagonal term 2.0 * occupancy and raw link counts with rank normalization — occupancies converted to ranks in [0,1] placed only on the diagonal, nonzero link-count entries converted to average ranks in [0,1], then each row of Q normalized by its row sum before voting across 20 maps. Everything else (clip ±2, 20 maps of size 7, spectral readout, k-means 7) kept from best.py.

Scores: local 3-seed check on rqa/autocorr showed +0.004 / -0.001; the official scorer gave mean 0.8883 vs best 0.8872, i.e. +0.0012 with standard error 0.0017 (rqa +0.0012, autocorr +0.0012). This is below the 0.005 threshold — the idea is neutral, not a win, so I did not keep or tweak it further.

Most likely reason: the original symmetric normalization Q = C/d/d already makes rows comparable in scale, so replacing raw counts with ranks mainly changes the occupancy/link balance rather than the structure the spectral clustering picks up; the eigenvectors of the row-normalized rank matrix carry nearly the same 7-cluster information. Guess: the strong diagonal (occupancy dominance) in the original may even help keep each node's mass local, and rank normalization weakens that slightly, cancelling the small rqa gain.
