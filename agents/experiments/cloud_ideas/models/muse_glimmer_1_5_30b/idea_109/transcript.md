# Use classical maps in the vote

Change only the map call inside vote_links from train_map(Ztr, 1000*seed+i, size, passes=passes) to train_map(Ztr, 1000*seed+i, size, passes=passes, robust=False), keeping maps=20, size=7, passes=200 and the clipping at 2 sd. All other voting and spectral steps stay unchanged.

Why: After within-child standardisation there are no large between-child outliers left to clip, so the classical Euclidean winner and full pull preserve weak rqa magnitude differences between cone shuffle and bench jumping that the robust Manhattan pull flattens.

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

## run_python Test classical-map vote on rqa seed 1

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, score, GROUPS

def vote_links_classical(Ztr, Zte, seed, maps=10, size=5, passes=200):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes, robust=False)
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

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links_classical(Ztr, Zte, seed, maps=20, size=7, passes=200)

t0=time.time()
print(score(cluster, sets=("rqa",), seeds=(1,)))
print("time", time.time()-t0)
# check groups count on one fold quickly? score already validates <=7. Print determinism check via one call
from movement_lab import load, folds, standardize
X,y,child=load("rqa")
te=folds(child,1,k=9)[0]
tr=np.setdiff1d(np.arange(len(y)), te)
Ztr,Zte=standardize(X[tr],X[te])
g1=cluster(Ztr,Zte,1); g2=cluster(Ztr,Zte,1)
print("deterministic", np.array_equal(g1[0],g2[0]) and np.array_equal(g1[1],g2[1]), "n_groups", len(set(g1[0])|set(g1[1])))

```

```
script: scripts/step01.py
exit code: 0   time: 1.99 s
--- stdout ---
{'rqa': 0.7986111111111112, 'mean': 0.7986111111111112}
time 1.3503847122192383
deterministic True n_groups 7

```

## run_python Baseline rqa/autocorr seed1 for comparison

```python
import numpy as np, time
from movement_lab import vote_links, score
def cluster_base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
print("base rqa seed1:", score(cluster_base, sets=("rqa",), seeds=(1,)))
print("base autocorr seed1:", score(cluster_base, sets=("autocorr",), seeds=(1,)))

```

```
script: scripts/step02.py
exit code: 0   time: 2.65 s
--- stdout ---
base rqa seed1: {'rqa': 0.8055555555555556, 'mean': 0.8055555555555556}
base autocorr seed1: {'autocorr': 0.9652777777777778, 'mean': 0.9652777777777778}

```

## score Classical (robust=False) maps inside vote_links, all else unchanged

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def _vote_links_classical(Ztr, Zte, seed, maps=10, size=5, passes=200):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes, robust=False)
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


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return _vote_links_classical(Ztr, Zte, seed, maps=20, size=7, passes=200)

```

```
mean 0.8756, best so far 0.8872 on the same seeds: -0.0116 (standard error 0.0042; children better / worse: 8 / 22)
  rqa       0.7870  (-0.0237)
  autocorr  0.9641  (+0.0006)
time 2.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built vote_links with train_map(..., robust=False) only (maps=20, size=7, passes=200, clip at 2 sd unchanged); verified deterministic, 7 groups, runs ~2s. Full scorer: mean 0.8756 vs best 0.8872 (-0.0116), rqa 0.7870 (-0.0237), autocorr 0.9641 (+0.0006). Idea is worse, especially on weak rqa. Most likely reason: guess — Euclidean winner/full pull lets prototypes drift toward extreme rows and the Manhattan assignment/links still dominate, so classical training does not preserve the weak magnitude differences it was meant to protect; robust clipping was helping, not flattening.
