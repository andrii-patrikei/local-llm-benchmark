# Blend dense and coarse map grids

Keep clipping and the total of 30 maps, but train 15 maps at size=7 and 15 at size=8, with the same passes and seeds. Average all 30 normalized link similarities and use the existing spectral reading and test placement.

Why: Size 7 supplies denser links and size 8 supplies finer resolution without either grid’s known sparsity problem. Mixing them can reduce ensemble-specific grid artifacts.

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

## run_python run blended-size vote on autocorr, check runtime and group count

```python
import time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, load, standardize, folds, hits, GROUPS

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps = 30
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        size = 7 if i < 15 else 8
        W = train_map(Ztr, 1000 * seed + i, size, passes=100)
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

X, y, child = load("autocorr")
t0 = time.time()
for seed in (1, 2):
    for te in folds(child, seed, k=9)[:3]:
        tr = np.setdiff1d(np.arange(len(y)), te)
        gtr, gte = cluster(*standardize(X[tr], X[te]), seed)
        print(seed, len(set(gtr) | set(gte)), hits(gtr, gte, y[tr], y[te]).mean())
print("time", time.time() - t0)
```

```
script: scripts/step01.py
exit code: 0   time: 10.62 s
--- stdout ---
1 7 0.9375
1 7 0.9375
1 7 0.9583333333333334
2 7 0.9791666666666666
2 7 0.8125
2 7 0.8958333333333334
time 10.538126468658447

```

## score Blend: 15 maps size=7 + 15 maps size=8, same passes, averaged normalized links

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps = 30
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        size = 7 if i < 15 else 8
        W = train_map(Ztr, 1000 * seed + i, size, passes=100)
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
mean 0.8917, best so far 0.8944 on the same seeds: -0.0028 (standard error 0.0023; children better / worse: 15 / 22)
  rqa       0.6134  (-0.0243)
  autocorr  0.9120  (+0.0058)
  spectr    0.9838  (+0.0023)
  mix       0.9780  (+0.0000)
  tsfresh   0.9711  (+0.0023)
time 21.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the blend: 30 robust maps with passes=100, but the first 15 on a size=7 grid and the last 15 on a size=8 grid, each contributing its row-normalized link similarity divided by 30 to the shared S/T matrices, then the same spectral reading (top 7 eigenvectors, k-means) and nearest-centre test placement. Scorer: mean 0.8917 vs the current best 0.8944 (delta -0.0028, se 0.0023) — within noise overall, but clearly worse on rqa (-0.0243) and neutral-to-slightly-positive on the other four sets (autocorr +0.0058, spectr/tsfresh +0.0023, mix 0.0000). Verdict: no improvement; the mixing neither fixes the grid artifacts nor gains resolution. Likely reason (guess): the size-8 maps dominate the link structure because they spread rows over more nodes, so averaging in the coarser size-7 links mainly dilutes the similarity signal on the weak rqa features rather than adding complementary information; the ensemble already averages out grid-specific quirks over 30 maps.
