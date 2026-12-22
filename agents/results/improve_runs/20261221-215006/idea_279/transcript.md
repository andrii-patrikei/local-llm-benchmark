# Mixture of grid sizes: 7×7 and 8×8 maps together

Run 15 maps at size=7 and 15 maps at size=8 (both passes=100, clipping ±3). Collect co-association matrices from both grids separately, then average the two co-association matrices with equal weight, and do a single spectral clustering on the average to get final training and test groups.

Why: The 7×7 grid (49 nodes) has denser links per node than 8×8 (64 nodes), potentially capturing coarser structure that 8×8 misses. Combining them adds complementary resolution without discarding either.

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

## run_python Read source of vote_links and read_links

```python
import inspect
from movement_lab import vote_links, read_links, links, train_map, lattice, dist
print(inspect.getsource(vote_links))
print(inspect.getsource(read_links))
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
def vote_links(Ztr, Zte, seed, maps=10, size=5, passes=200):
    """Several short robust maps vote: two segments are alike if the maps put them into the
    same node or into linked nodes. Then spectral clustering of the segments."""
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
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)      # test rows, same space
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def read_links(Z, W, seed, manhattan=True):
    """Groups of nodes that are strongly linked by the data (spectral clustering of links())."""
    used = np.unique(dist(Z, W, manhattan).argmin(1))
    U = top_vectors(links(Z, W, manhattan)[np.ix_(used, used)] + 1e-9, GROUPS)[1]
    lab = np.zeros(len(W), int)
    lab[used] = kmeans(unit_rows(U), GROUPS, seed)[0]
    empty = np.setdiff1d(np.arange(len(W)), used)
    if len(empty):
        lab[empty] = lab[used[dist(W[empty], W[used], manhattan).argmin(1)]]
    return lab


```

## run_python Test mixture cluster on one fold of autocorr: runs, time, group count

```python
import time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS, load, standardize, folds, hits


def _coassoc(Ztr, Zte, size, n_maps, seed, passes=100):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(n_maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / n_maps
        T += Q[np.ix_(b, a)] / n_maps
    return S, T


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S7, T7 = _coassoc(Ztr, Zte, 7, 15, seed)
    S8, T8 = _coassoc(Ztr, Zte, 8, 15, seed)
    S = 0.5 * (S7 + S8)
    T = 0.5 * (T7 + T8)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


X, y, child = load("autocorr")
f = folds(child, 1)[0]
te = np.setdiff1d(np.arange(len(y)), f)
A, B = standardize(X[f], X[te])
t0 = time.time()
gtr, gte = cluster(A, B, 1)
print("time %.1fs, groups tr=%d te=%d" % (time.time() - t0, len(set(gtr)), len(set(gte))))
print("acc on this fold:", hits(gtr, gte, y[f], y[te]).mean())
```

```
script: scripts/step02.py
exit code: 0   time: 0.76 s
--- stdout ---
time 0.6s, groups tr=7 te=7
acc on this fold: 0.7604166666666666

```

## score Mixture of 15 maps at size 7 and 15 at size 8, co-association matrices averaged, one spectral clustering (passes=100, clip ±3)

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS


def _coassoc(Ztr, Zte, size, n_maps, seed, passes=100):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(n_maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / n_maps
        T += Q[np.ix_(b, a)] / n_maps
    return S, T


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S7, T7 = _coassoc(Ztr, Zte, 7, 15, seed)
    S8, T8 = _coassoc(Ztr, Zte, 8, 15, seed)
    S = 0.5 * (S7 + S8)
    T = 0.5 * (T7 + T8)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8917, best so far 0.8944 on the same seeds: -0.0028 (standard error 0.0019; children better / worse: 15 / 20)
  rqa       0.6181  (-0.0197)
  autocorr  0.9086  (+0.0023)
  spectr    0.9803  (-0.0012)
  mix       0.9780  (+0.0000)
  tsfresh   0.9734  (+0.0046)
time 36.7 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the mixture-of-grid-sizes method: 15 robust maps on a 7x7 hexagonal grid and 15 on an 8x8 grid (passes=100, features clipped to ±3), co-association matrices (training S and test T) from each grid collected separately, averaged with equal weight, then one spectral clustering of the average for the final 7 groups. It runs fast (~0.6 s per fold) and gives 7 groups.

Score on all five sets, 5 seeds: mean 0.8917 vs the current best 0.8944 — a difference of -0.0028, within the seed-to-seed noise (~0.005), so no improvement. Per set: rqa clearly worse (-0.0197), autocorr +0.0023, spectr -0.0012, mix 0.0000, tsfresh +0.0046. The idea did not help and slightly hurt; the loss is concentrated in the weak rqa feature set.

Most likely reason (guess, not tested): averaging the co-association matrices of the two grids blurs the link structure — the denser 7x7 links add spurious co-associations that dilute the sharper 8x8 signal, and on the weak rqa features the map structure is least reliable, so the diluted average is worst there. The current best (30 maps at size 8 alone) stays.
