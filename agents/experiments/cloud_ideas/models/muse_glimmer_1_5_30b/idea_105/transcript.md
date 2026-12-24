# Gate links by winner margin

In each vote_links map, replace links(Z,W) with a margin-gated version: compute sorted Manhattan distances, keep a best/second-best pair only if (second-best distance - best distance) / second-best distance > 0.05, and add 1 to that pair; otherwise add no off-diagonal link for that segment. Keep the existing diagonal count 2.0 * bincount(best node) in C and the rest of vote_links unchanged.

Why: Ambiguous segments between shuttle run and bench jumping should not reinforce a bridge between their nodes, so only confident co-activations shape the similarity matrix. This should sharpen the autocorr border without changing features or the number of groups.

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

## run_python Test margin-gated vote_links on rqa seed 1

```python
import time, numpy as np
from movement_lab import train_map, dist, top_vectors, unit_rows, kmeans, GROUPS, score

def gated_links(Z, W):
    D = dist(Z, W)
    order = np.argsort(D, axis=1)
    vals = np.take_along_axis(D, order, axis=1)
    keep = (vals[:,1]-vals[:,0]) / np.maximum(vals[:,1], 1e-12) > 0.05
    two = order[keep, :2]
    C = np.zeros((len(W), len(W)))
    if len(two):
        np.add.at(C, (two[:,0], two[:,1]), 1.0)
    return C + C.T

def my_vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = gated_links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:,None] / d
        S += Q[np.ix_(a,a)]/maps
        T += Q[np.ix_(b,a)]/maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1),1e-12))[:,None] / d @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr,-2,2), np.clip(Zte,-2,2)
    return my_vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

t0=time.time()
res = score(cluster, sets=("rqa",), seeds=(1,))
print("elapsed", round(time.time()-t0,1), res)
# check groups on one split quickly via load/folds
from movement_lab import load, folds, standardize
X,y,child = load("rqa")
te = folds(child,1)[0]; tr=np.setdiff1d(np.arange(len(y)), te)
gtr,gte = cluster(*standardize(X[tr], X[te]), 1)
print("ngroups tr", len(set(gtr)), "te", len(set(gte)), "union", len(set(gtr)|set(gte)))

```

```
script: scripts/step01.py
exit code: 0   time: 1.71 s
--- stdout ---
elapsed 1.3 {'rqa': 0.8032407407407407, 'mean': 0.8032407407407407}
ngroups tr 7 te 7 union 7

```

## score Margin-gated links in vote_links (threshold 0.05), diagonal unchanged

```python
import numpy as np
from movement_lab import train_map, dist, top_vectors, unit_rows, kmeans, GROUPS


def gated_links(Z, W):
    D = dist(Z, W)
    order = np.argsort(D, axis=1)
    vals = np.take_along_axis(D, order, axis=1)
    keep = (vals[:, 1] - vals[:, 0]) / np.maximum(vals[:, 1], 1e-12) > 0.05
    two = order[keep, :2]
    C = np.zeros((len(W), len(W)))
    if len(two):
        np.add.at(C, (two[:, 0], two[:, 1]), 1.0)
    return C + C.T


def gated_vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = gated_links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return gated_vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

```

```
mean 0.8874, best so far 0.8872 on the same seeds: +0.0003 (standard error 0.0003; children better / worse: 1 / 0)
  rqa       0.8113  (+0.0006)
  autocorr  0.9635  (+0.0000)
time 2.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built margin-gated vote_links exactly as specified: replicated vote_links (maps=20, size=7, passes=200, clip ±2), replacing links() with a gated version keeping a best/second-best pair only when (second-best − best)/second-best > 0.05, preserving C+C.T symmetrisation and the 2.0*bincount diagonal. Single-set check on rqa seed 1 gave 0.803 with 7 groups. Full score: mean 0.8874 vs best 0.8872 (+0.0003, SE 0.0003), rqa 0.8113 (+0.0006), autocorr 0.9635 (+0.0000). The difference is below 0.005, so this is no evidence of improvement; the idea did not sharpen the border. Likely reason (guess, untested): most links already had sufficient margin, or the removed ambiguous links were not the ones bridging shuttle-run/bench-jumping nodes, so gating changed little.
