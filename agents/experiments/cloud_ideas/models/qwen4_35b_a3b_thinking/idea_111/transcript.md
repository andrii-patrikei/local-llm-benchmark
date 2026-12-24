# Vote over two map accents

Keep the current clipping and all vote_links settings: maps=20, size=7, passes=200. Copy the vote_links body, but in the map loop use W = train_map(Ztr, 1000*seed+i, 7, passes=200, robust=(i % 2 == 0)). Build S and T, top_vectors(S,7), kmeans, and the test projection exactly as in vote_links.

Why: Manhattan clipping suppresses child and feature accents, while Euclidean full pull keeps magnitude information that rqa loses. Voting over both accents gives two translations of the same task and should reduce systematic crawling splits.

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

## run_python Check the two-accent vote runs on rqa, one fold

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, score


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes, robust=(i % 2 == 0))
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


X, y, child = ml.load("rqa")
t = time.time()
te = ml.folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time() - t)
print("groups", len(set(gtr) | set(gte)))
print("acc", ml.hits(gtr, gte, y[tr], y[te]).mean())
t0 = time.time()
print("best on same fold:", ml.hits(*ml.vote_links(np.clip(Ztr,-2,2), np.clip(Zte,-2,2), 1, maps=20, size=7, passes=200), y[tr], y[te]).mean(), time.time()-t0)

```

```
script: scripts/step01.py
exit code: 0   time: 0.62 s
--- stdout ---
time 0.31234192848205566
groups 7
acc 0.7916666666666666
best on same fold: 0.8125 0.24509191513061523

```

## run_python Compare two-accent vote with vote_links on rqa, 9 folds of seed 1

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, score


def two_accent(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes, robust=(i % 2 == 0))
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


t = time.time()
print("two_accent rqa seed1:", score(two_accent, sets=("rqa",), seeds=(1,)))
print("time", time.time() - t)
print("best rqa seed1:", score(ml.vote_links, sets=("rqa",), seeds=(1,)), " (not the clipped 20-map version)")

```

```
script: scripts/step02.py
exit code: 0   time: 1.89 s
--- stdout ---
two_accent rqa seed1: {'rqa': 0.8055555555555556, 'mean': 0.8055555555555556}
time 1.335974931716919
best rqa seed1: {'rqa': 0.8032407407407407, 'mean': 0.8032407407407407}  (not the clipped 20-map version)

```

## run_python Head-to-head on rqa for seeds 0,1,2

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, score


def two_accent(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200, robust=(i % 2 == 0))
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20; T += Q[np.ix_(b, a)] / 20
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def best(Ztr, Zte, seed):
    return ml.vote_links(np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2), seed, maps=20, size=7, passes=200)


for s in (0, 1, 2):
    t = time.time()
    print("seed", s, "two_accent", round(score(two_accent, sets=("rqa",), seeds=(s,))["rqa"], 4),
          "best", round(score(best, sets=("rqa",), seeds=(s,))["rqa"], 4), f"{time.time()-t:.0f}s")

```

```
script: scripts/step03.py
exit code: 0   time: 7.96 s
--- stdout ---
seed 0 two_accent 0.7917 best 0.8032 3s
seed 1 two_accent 0.8056 best 0.8056 3s
seed 2 two_accent 0.8009 best 0.8009 3s

```

## score vote_links copied, maps alternate robust (Manhattan clipped) and classical (Euclidean full pull)

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes, robust=(i % 2 == 0))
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
mean 0.8811, best so far 0.8872 on the same seeds: -0.0061 (standard error 0.0027; children better / worse: 6 / 17)
  rqa       0.7980  (-0.0127)
  autocorr  0.9641  (+0.0006)
time 2.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: a copy of vote_links (clip ±2, maps=20, size=7, passes=200) in which the map loop alternates the accent — even i trained with robust=True (Manhattan winner, pull clipped at 1 sd), odd i with robust=False (Euclidean winner, full pull) — while S, T, top_vectors(7), kmeans and the test projection stay exactly as in vote_links.

Scores (same seeds as the current best, mean 0.8872): mean 0.8811 (−0.0061, se 0.0027, children better/worse 6/17); rqa 0.7980 (−0.0127), autocorr 0.9641 (+0.0006). My own check on rqa seeds 0/1/2 agreed (two accents 0.7994 vs 0.8032 for the best). So the idea is clearly worse on the weak set rqa and neutral elsewhere; it does not beat the best.

Most likely reason: the two accents do not give two translations of the same task that cancel. A classical (Euclidean, full-pull) map on features already centred per child still lets large-magnitude features and the remaining child accents pick the winner, so its node assignments are noisier; mixing its links into the similarity matrix dilutes the clean robust-map links rather than averaging out a systematic bias. (guess: the loss comes from noisier classical maps, not from any crawling-split bias that clipping was supposed to remove.)
