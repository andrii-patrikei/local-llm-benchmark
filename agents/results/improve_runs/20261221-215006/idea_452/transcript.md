# Pass schedule: ramp passes per map in ensemble

Instead of all 30 maps using passes=100, split them into three tiers: 10 maps at passes=50, 10 maps at passes=100, 10 maps at passes=200. Each tier uses a different seed offset. After all maps finish, average the co-association matrices identically to vote_links. The rationale is that shorter-pass maps capture coarse local structure while longer-pass maps refine prototype positions, and the ensemble benefits from this multi-scale training depth.

Why: passes=400 alone gained +0.0046/+0.0032, suggesting longer training helps; but uniform 400 may overfit prototypes on weak sets. A tiered schedule gives the ensemble diverse training depths without changing ensemble size.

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

## run_python Check tiered vote runs, timing, accuracy on two sets

```python
import time
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS, load, standardize, folds, hits

def tier_vote(Ztr, Zte, seed, maps=30, size=8, tiers=((50, 0), (100, 10), (200, 20))):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        passes, off = tiers[i // (maps // 3)]
        W = train_map(Ztr, 1000 * seed + i + off, size, passes=passes)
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

for s in ("rqa", "autocorr"):
    X, y, child = load(s)
    te = folds(child, 1, 9)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    t = time.time()
    gtr, gte = tier_vote(Ztr, Zte, 1)
    print(s, "time", round(time.time() - t, 1), "acc", hits(gtr, gte, y[tr], y[te]), "groups", len(set(gtr) | set(gte)))
```

```
script: scripts/step01.py
exit code: 0   time: 4.18 s
--- stdout ---
rqa time 1.9 acc [False  True False  True  True  True False  True  True  True False False
 False False False  True  True  True False  True  True  True False False
  True  True False  True  True False False  True  True  True False  True
  True  True False  True  True  True False  True  True False False  True] groups 7
autocorr time 2.2 acc [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False] groups 7

```

## run_python Compare tiered schedule vs best on rqa+autocorr, seeds 1-2

```python
import time, os
import numpy as np
os.environ["SOM_THREADS"] = "4"
from movement_lab import score, vote_links, load, standardize, folds, hits, train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS

def tier_vote(Ztr, Zte, seed, maps=30, size=8, tiers=((50, 0), (100, 10), (200, 20))):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        passes, off = tiers[i // (maps // 3)]
        W = train_map(Ztr, 1000 * seed + i + off, size, passes=passes)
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

def best_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def tier_cluster(Ztr, Zte, seed):
    return tier_vote(Ztr, Zte, seed)

sets = ("rqa", "autocorr")
seeds = (1, 2)
t = time.time()
b = score(best_cluster, sets=sets, seeds=seeds, jobs=4)
print("best ", b, "time", round(time.time()-t,1))
t = time.time()
s = score(tier_cluster, sets=sets, seeds=seeds, jobs=4)
print("tier ", s, "time", round(time.time()-t,1))
```

```
script: scripts/step02.py
exit code: 0   time: 34.74 s
--- stdout ---
best  {'rqa': 0.6400462962962963, 'autocorr': 0.9016203703703703, 'mean': 0.7708333333333333} time 16.0
tier  {'rqa': 0.6365740740740741, 'autocorr': 0.9050925925925926, 'mean': 0.7708333333333333} time 18.7

```

## score Tiered passes (10 maps each at 50/100/200) instead of uniform 100, seed offsets per tier

```python
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size = 30, 8
    tiers = ((50, 0), (100, 10), (200, 20))     # (passes, seed offset) per 10 maps
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        passes, off = tiers[i // (maps // 3)]
        W = train_map(Ztr, 1000 * seed + i + off, size, passes=passes)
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
mean 0.8965, best so far 0.8944 on the same seeds: +0.0021 (standard error 0.0018; children better / worse: 15 / 12)
  rqa       0.6458  (+0.0081)
  autocorr  0.9097  (+0.0035)
  spectr    0.9803  (-0.0012)
  mix       0.9792  (+0.0012)
  tsfresh   0.9676  (-0.0012)
time 37.0 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built a tiered-pass vote_links ensemble: 30 robust maps of size 8 split into three tiers of 10 maps trained with 50, 100, and 200 passes (seed offsets 0/10/20 within the 1000*seed+i scheme), with the co-association averaging unchanged from vote_links. Local check on rqa+autocorr (seeds 1-2) tied the best exactly (0.7708). Full score on all five sets: mean 0.8965 vs best 0.8944, i.e. +0.0021 — below the ~0.005 seed-noise level (SE 0.0018, children 15 better/12 worse). The gain concentrated in the weak rqa set (+0.0081) and autocorr (+0.0035), while spectr and tsfresh lost ~0.001 each. Likely reason: mixing training depths only adds diversity that matters when the feature structure is weak (rqa); on well-structured sets the extra short-pass maps add noise to the co-association matrix rather than multi-scale information. The idea does not produce a reliable improvement, so I finish without adopting it.
