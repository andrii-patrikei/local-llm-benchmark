# Overcluster to eight then merge closest

Change only the final grouping in vote_links: call top_vectors(S, 8) and kmeans(unit_rows(U), 8, seed) instead of 7. Compute mean S between every pair of the 8 training clusters, merge the pair with the largest mean S by relabelling one cluster as the other, and recompute the 7 centres from unit_rows(U). Assign test rows to the nearest merged centre exactly as before.

Why: Crawling, recorded twice, naturally forms two halves, so allowing eight groups lets it split first and then merging its most-linked halves restores seven groups while leaving cone shuffle and bench jumping separate. This directly targets the main rqa failure.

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

## run_python Test overcluster-8 merge on rqa seed 1

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, score

def vote_links8(Ztr, Zte, seed, maps=20, size=7, passes=200):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 8)
    lab8, _ = kmeans(unit_rows(U), 8, seed)
    # mean S between pairs
    best = (-np.inf, 0, 1)
    for i in range(8):
        for j in range(i+1, 8):
            m = S[np.ix_(lab8==i, lab8==j)].mean() if (lab8==i).any() and (lab8==j).any() else -np.inf
            if m > best[0]:
                best = (m, i, j)
    _, i, j = best
    lab = np.where(lab8==j, i, lab8)  # merge j into i
    uniq = np.unique(lab)
    remap = {v:k for k,v in enumerate(uniq)}
    lab = np.array([remap[v] for v in lab])
    Uu = unit_rows(U)
    centres = np.stack([Uu[lab==k].mean(0) if (lab==k).any() else np.zeros(U.shape[1]) for k in range(len(uniq))])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links8(Ztr, Zte, seed, maps=20, size=7, passes=200)

t0=time.time()
print(score(cluster, sets=("rqa",), seeds=(1,)))
print("time", time.time()-t0)

```

```
script: scripts/step01.py
exit code: 0   time: 1.41 s
--- stdout ---
{'rqa': 0.7962962962962963, 'mean': 0.7962962962962963}
time 1.344670057296753

```

## run_python Baseline rqa/autocorr seed 1 for comparison

```python
import numpy as np, time
from movement_lab import vote_links, score
def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
t0=time.time(); print(score(cluster, sets=("rqa","autocorr"), seeds=(1,))); print("time", time.time()-t0)

```

```
script: scripts/step02.py
exit code: 0   time: 2.35 s
--- stdout ---
{'rqa': 0.8055555555555556, 'autocorr': 0.9652777777777778, 'mean': 0.8854166666666667}
time 2.2808945178985596

```

## run_python Check autocorr seed1 for 8-merge

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, score
def vote_links8(Ztr, Zte, seed, maps=20, size=7, passes=200):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 8)
    lab8, _ = kmeans(unit_rows(U), 8, seed)
    best = (-np.inf, 0, 1)
    for i in range(8):
        for j in range(i+1, 8):
            m = S[np.ix_(lab8==i, lab8==j)].mean() if (lab8==i).any() and (lab8==j).any() else -np.inf
            if m > best[0]: best = (m, i, j)
    _, i, j = best
    lab = np.where(lab8==j, i, lab8)
    uniq = np.unique(lab); remap={v:k for k,v in enumerate(uniq)}
    lab=np.array([remap[v] for v in lab]); Uu=unit_rows(U)
    centres=np.stack([Uu[lab==k].mean(0) for k in range(len(uniq))])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links8(Ztr, Zte, seed, maps=20, size=7, passes=200)
print(score(cluster, sets=("autocorr",), seeds=(1,)))

```

```
script: scripts/step03.py
exit code: 0   time: 1.39 s
--- stdout ---
{'autocorr': 0.9652777777777778, 'mean': 0.9652777777777778}

```

## score Overcluster to 8 via top_vectors/kmeans, merge highest mean-S pair, recompute 7 centres

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans


def vote_links8(Ztr, Zte, seed, maps=20, size=7, passes=200):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 8)
    lab8, _ = kmeans(unit_rows(U), 8, seed)
    best = (-np.inf, 0, 1)
    for i in range(8):
        for j in range(i + 1, 8):
            m = S[np.ix_(lab8 == i, lab8 == j)].mean() if (lab8 == i).any() and (lab8 == j).any() else -np.inf
            if m > best[0]:
                best = (m, i, j)
    _, i, j = best
    lab = np.where(lab8 == j, i, lab8)
    uniq = np.unique(lab)
    remap = {v: k for k, v in enumerate(uniq)}
    lab = np.array([remap[v] for v in lab])
    Uu = unit_rows(U)
    centres = np.stack([Uu[lab == k].mean(0) for k in range(len(uniq))])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links8(Ztr, Zte, seed, maps=20, size=7, passes=200)

```

```
mean 0.8825, best so far 0.8872 on the same seeds: -0.0046 (standard error 0.0023; children better / worse: 7 / 18)
  rqa       0.8021  (-0.0087)
  autocorr  0.9630  (-0.0006)
time 2.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built vote_links with final grouping changed to 8 clusters (top_vectors(S,8) + kmeans(unit_rows(U),8)), merging the pair with largest mean S and recomputing 7 centres from unit_rows(U), with test assignment unchanged. Full score: mean 0.8825 vs best 0.8872 (-0.0046), rqa 0.8021 (-0.0087), autocorr 0.9630 (-0.0006). Not a win; no rescue attempted. Likely reason (guess): the extra eigendimension / 8-way split does not reliably isolate crawling halves, and merging by mean S often merges a wrong pair, hurting rqa without helping autocorr.
