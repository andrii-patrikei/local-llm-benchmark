# Multi-scale grid ensemble: mix 7x7 and 8x8 maps

Split the 30 maps: 15 at size=7 (49 nodes, passes=100) and 15 at size=8 (64 nodes, passes=100). Compute co-association matrices separately for each grid size, normalize each set independently (divide by number of maps), then average the two normalized matrices. Use the same spectral reading on the averaged matrix.

Why: A 7x7 grid has coarser resolution and may better capture large task-level clusters, while 8x8 resolves finer structure. Mixing both scales in the co-association gives the spectral embedding access to multi-resolution information, which should help separate tasks that are close at fine scale but distinct at coarse scale.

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

## run_python Run the multi-scale 7x7+8x8 ensemble on autocorr, seed 1: timing, group count, score

```python
import time
import numpy as np
import movement_lab as ml


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        size = 7 if i < 15 else 8
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=100)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        n = 15
        S += Q[np.ix_(a, a)] / n if i < 15 else 0
        # do the per-scale accumulation properly below
        if i < 15:
            pass
    # redo cleanly: accumulate per scale, normalize each by 15, average
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for size, base in ((7, 0), (8, 15)):
        Ss = np.zeros_like(S)
        Ts = np.zeros_like(T)
        for i in range(base, base + 15):
            W = ml.train_map(Ztr, 1000 * seed + i, size, passes=100)
            a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
            C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            Ss += Q[np.ix_(a, a)] / 15
            Ts += Q[np.ix_(b, a)] / 15
        S += Ss / 2
        T += Ts / 2
    w, U, d = ml.top_vectors(S, ml.GROUPS)
    lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


# quick single-fold timing check
X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("one fold time", round(time.time() - t0, 1), "s")
print("groups tr:", sorted(set(gtr.tolist())), "te:", sorted(set(gte.tolist())))

t0 = time.time()
res = ml.score(cluster, sets=("autocorr",), seeds=(1,))
print("score autocorr seed1:", res, "time", round(time.time() - t0, 1), "s")

```

```
script: scripts/step01.py
exit code: 0   time: 19.92 s
--- stdout ---
one fold time 3.4 s
groups tr: [0, 1, 2, 3, 4, 5, 6] te: [0, 1, 2, 3, 4, 5, 6]
score autocorr seed1: {'autocorr': 0.9074074074074074, 'mean': 0.9074074074074074} time 16.4 s

```

## score Multi-scale grid ensemble: 15 maps at 7x7 + 15 at 8x8, per-scale normalized co-association averaged, same spectral reading as vote_links

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for size, base in ((7, 0), (8, 15)):
        Ss = np.zeros_like(S)
        Ts = np.zeros_like(T)
        for i in range(base, base + 15):
            W = train_map(Ztr, 1000 * seed + i, size, passes=100)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            Ss += Q[np.ix_(a, a)] / 15
            Ts += Q[np.ix_(b, a)] / 15
        S += Ss / 2
        T += Ts / 2
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8917, best so far 0.8944 on the same seeds: -0.0028 (standard error 0.0023; children better / worse: 15 / 22)
  rqa       0.6134  (-0.0243)
  autocorr  0.9120  (+0.0058)
  spectr    0.9838  (+0.0023)
  mix       0.9780  (+0.0000)
  tsfresh   0.9711  (+0.0023)
time 22.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the multi-scale grid ensemble: 30 short robust maps split into 15 at size=7 and 15 at size=8 (passes=100), co-association matrices accumulated per scale, each normalized by its map count, the two averaged, then the same spectral reading (top_vectors + k-means + test projection) as vote_links. Scored on all five sets: mean 0.8917 vs. current best 0.8944 (-0.0028, within seed noise; 22 children worse, 15 better). Small gains on autocorr (+0.006), spectr and tsfresh (+0.002), no change on mix, but a clear loss on rqa (-0.024). Most likely reason: since averaging normalized matrices is just a linear sum, the only substantive change is replacing half of the 8x8 maps with coarser 7x7 grids; the finer 8x8 scale carries the informative node links (especially on weak feature sets like rqa), so diluting the ensemble with 49-node maps loses more than the multi-resolution information gains. Idea does not improve on the best; not pursued further.
