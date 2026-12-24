# Consensus k-means partition

Build S and T exactly as the current clipped vote_links method. Let U=unit_rows(top_vectors(S,7)[1]). Instead of one kmeans(U,7,seed), run 30 one-start partitions lab_r=kmeans(U,7,1000*seed+r,starts=1,rounds=100)[0]. Form M by adding (lab_r[:,None]==lab_r[None]) for r=0..29 and dividing by 30. Choose the partition with the largest within-consensus score M[np.arange(len(U)), lab_r].sum(), recompute centres as the means of U rows in that chosen partition, and assign test rows with the current V projection to those centres.

Why: k-means on the spectral vectors can freeze in one basin; selecting the partition that recurs over many starts favors a stable crawling block. This targets the observed rqa failure without changing the map votes or feature scale.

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

## run_python Test consensus k-means cluster on rqa, seed 1: timing, group count, determinism

```python
code = '''
import numpy as np
from movement_lab import GROUPS, dist, links, top_vectors, train_map, unit_rows, kmeans


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, Uraw, d = top_vectors(S, GROUPS)
    U = unit_rows(Uraw)
    n = len(U)
    M = np.zeros((n, n))
    runs = []
    for r in range(30):
        lab_r, C_r = kmeans(U, GROUPS, 1000 * seed + r, starts=1, rounds=100)
        runs.append((lab_r, C_r))
        M += (lab_r[:, None] == lab_r[None])
    M /= 30.0
    scores = np.array([M[np.arange(n), lab].sum() for lab, _ in runs])
    lab, C = runs[int(scores.argmax())]
    centres = np.stack([U[lab == j].mean(0) if (lab == j).any() else C[j]
                        for j in range(GROUPS)])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ Uraw / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
'''
open("my_cluster.py", "w").write(code)

import time
import numpy as np
from movement_lab import load, standardize, folds, hits
from my_cluster import cluster

X, y, child = load("rqa")
fl = folds(child, 1, 9)
for j in (0, 1):
    te = fl[j]
    tr = np.setdiff1d(np.arange(len(y)), te)
    t0 = time.time()
    gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
    dt = time.time() - t0
    print(f"fold {j}: {dt:.1f}s, groups used: {len(set(gtr)|set(gte))}, "
          f"hit={hits(gtr, gte, y[tr], y[te]).mean():.3f}")
# determinism check
te = fl[0]; tr = np.setdiff1d(np.arange(len(y)), te)
g1 = cluster(*standardize(X[tr], X[te]), 1)
g2 = cluster(*standardize(X[tr], X[te]), 1)
print("deterministic:", np.array_equal(g1[0], g2[0]) and np.array_equal(g1[1], g2[1]))
```

```
script: scripts/step01.py
exit code: 0   time: 1.32 s
--- stdout ---
fold 0: 0.3s, groups used: 7, hit=0.812
fold 1: 0.3s, groups used: 7, hit=0.854
deterministic: True

```

## run_python Local comparison: current best vs consensus k-means on rqa and autocorr, seeds 1-2

```python
import numpy as np, time
from movement_lab import load, standardize, folds, hits
import best
from my_cluster import cluster

for s in ("rqa", "autocorr"):
    X, y, child = load(s)
    for seed in (1, 2):
        hb, hm = [], []
        for te in folds(child, seed, 9):
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            hb.append(hits(*best.cluster(Ztr, Zte, seed), y[tr], y[te]).mean())
            hm.append(hits(*cluster(Ztr, Zte, seed), y[tr], y[te]).mean())
        print(f"{s} seed {seed}: best={np.mean(hb):.3f}  consensus={np.mean(hm):.3f}")
```

```
script: scripts/step02.py
exit code: 0   time: 17.95 s
--- stdout ---
rqa seed 1: best=0.806  consensus=0.794
rqa seed 2: best=0.801  consensus=0.782
autocorr seed 1: best=0.965  consensus=0.965
autocorr seed 2: best=0.965  consensus=0.965

```

## run_python Better local estimate on rqa over 4 seeds for both methods

```python
import numpy as np
from movement_lab import load, standardize, folds, hits
import best
from my_cluster import cluster

X, y, child = load("rqa")
hb_all, hm_all = [], []
for seed in (0, 1, 2, 3):
    hb, hm = [], []
    for te in folds(child, seed, 9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        hb.append(hits(*best.cluster(Ztr, Zte, seed), y[tr], y[te]).mean())
        hm.append(hits(*cluster(Ztr, Zte, seed), y[tr], y[te]).mean())
    hb_all += hb; hm_all += hm
    print(f"seed {seed}: best={np.mean(hb):.3f}  consensus={np.mean(hm):.3f}")
print(f"overall rqa (4 seeds x 9 folds): best={np.mean(hb_all):.3f}  consensus={np.mean(hm_all):.3f}")
```

```
script: scripts/step03.py
exit code: 0   time: 22.03 s
--- stdout ---
seed 0: best=0.803  consensus=0.785
seed 1: best=0.806  consensus=0.794
seed 2: best=0.801  consensus=0.782
seed 3: best=0.810  consensus=0.785
overall rqa (4 seeds x 9 folds): best=0.805  consensus=0.786

```

## score Consensus k-means: 30 one-start partitions of spectral vectors, pick the most recurring one, recompute centres, assign test via V projection.

```python
import numpy as np
from movement_lab import GROUPS, dist, links, top_vectors, train_map, unit_rows, kmeans


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, Uraw, d = top_vectors(S, GROUPS)
    U = unit_rows(Uraw)
    n = len(U)
    M = np.zeros((n, n))
    runs = []
    for r in range(30):
        lab_r, C_r = kmeans(U, GROUPS, 1000 * seed + r, starts=1, rounds=100)
        runs.append((lab_r, C_r))
        M += (lab_r[:, None] == lab_r[None])
    M /= 30.0
    scores = np.array([M[np.arange(n), lab].sum() for lab, _ in runs])
    lab, C = runs[int(scores.argmax())]
    centres = np.stack([U[lab == j].mean(0) if (lab == j).any() else C[j]
                        for j in range(GROUPS)])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ Uraw / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8695, best so far 0.8872 on the same seeds: -0.0177 (standard error 0.0027; children better / worse: 2 / 35)
  rqa       0.7911  (-0.0197)
  autocorr  0.9479  (-0.0156)
time 2.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the consensus k-means partition on top of the current best clipped vote_links method (20 maps, size 7, passes 200): identical S and T matrices, U = unit_rows(top_vectors(S,7)[1]), then 30 one-start k-means partitions (kmeans(U,7,1000*seed+r,starts=1,rounds=100)), a co-membership consensus matrix M/30, selection of the run with the largest within-consensus score M[i, lab_i].sum(), centres recomputed as cluster means of U, and test rows assigned through the same V projection. It ran fast (0.3 s), gave 7 groups, and was deterministic.

Scores: the fixed scorer judged it clearly worse — mean 0.8695 vs best 0.8872 (-0.0177, SE 0.0027), rqa 0.7911 (-0.0197), autocorr 0.9479 (-0.0156); only 2 of 37 children improved. My local runs on rqa over 4 seeds agreed (best 0.805 vs consensus 0.786, worse on every seed), so the loss is consistent, not noise.

Most likely reason: the selection criterion is wrong for this data. The within-consensus sum rewards partitions whose co-membership is stable, which favors stable but degenerate/unbalanced partitions (one large cluster plus a few small ones) rather than task-aligned, compact ones; the original k-means picks the minimum-cost partition, which keeps clusters tight. On the weak rqa features the most recurring partition is not the one that matches the 7 tasks, so replacing cost-based selection with consensus selection loses the crawling/task blocks. (guess: the specific degeneracy — I did not inspect which partitions were chosen.) Also possible: single-start runs occasionally leave empty clusters, wasting groups. Not rescued further, per the one-idea rule.
