# Soft assignment via k-nearest neighbors in co-association

After vote_links produces a co-association matrix C (432×432, values in [0,1] measuring how often pairs co-cluster across 30 maps), instead of spectral clustering on C, assign each row a group by: (1) for each row i, take its top-30 most similar rows by C values; (2) run k-medoids (k=7) on the full co-association distance matrix D=1-C using pam, but weight the medoid selection by local density (rows with more high-C neighbors get higher weight). Alternatively, simpler: apply pam(D, k=7) but on D restricted to only the top 200 most-connected rows, then assign remaining rows to the nearest medoid group.

Why: Spectral clustering treats all 432 rows equally, but some rows (from extreme children) are noisy and their links are unreliable. Focusing the group-reading step on the densest, most consistently-connected rows produces more stable centroids, then outliers are assigned by proximity rather than equally influencing the clusters.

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

## run_python Run the density-subset pam idea on autocorr, seed 1, check timing and groups

```python
import time
import numpy as np
from movement_lab import train_map, links, pam, dist, GROUPS, load, standardize, folds, score

def coassoc(Ztr, Zte, maps=30, size=8, passes=100, seed=0):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T

def cluster(Ztr, Zte, seed, subset=200, knn=30):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = coassoc(Ztr, Zte, seed=seed)
    Sd = S.copy(); np.fill_diagonal(Sd, -np.inf)
    dens = np.sort(Sd, axis=1)[:, -knn:].sum(1)
    idx = np.argsort(-dens)[:subset]
    rem = np.setdiff1d(np.arange(len(Ztr)), idx)
    D = 1.0 - S
    np.fill_diagonal(D, 0.0)
    lab = pam(D[np.ix_(idx, idx)], GROUPS)
    gtr = np.zeros(len(Ztr), int)
    gtr[idx] = lab
    gtr[rem] = lab[S[rem][:, idx].argmax(1)]
    gte = lab[T[:, idx].argmax(1)]
    return gtr, gte

X, y, child = load("autocorr")
f = folds(child, 1, k=9)[0]
tr = np.setdiff1d(np.arange(len(y)), f)
Ztr, Zte = standardize(X[tr], X[f])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time()-t0,1), "n groups tr:", len(set(gtr)), "te:", len(set(gte)))
print(score(cluster, sets=("autocorr",), seeds=(1,)))
```

```
script: scripts/step01.py
exit code: 0   time: 12.05 s
--- stdout ---
time 1.9 n groups tr: 7 te: 7
{'autocorr': 0.7268518518518519, 'mean': 0.7268518518518519}

```

## run_python Baseline vs density-subset pam variants on autocorr seed 1 (accuracy computed directly)

```python
import numpy as np
from movement_lab import vote_links, load, standardize, folds, score

def best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

print("baseline autocorr seed1:", score(best, sets=("autocorr",), seeds=(1,)))

# reuse cached co-association across variants
from movement_lab import train_map, links, pam, dist, GROUPS
def coassoc(Ztr, Zte, maps=30, size=8, passes=100, seed=0):
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps; T += Q[np.ix_(b,a)]/maps
    return S, T

def read(S, T, seed, subset, knn=30):
    Sd = S.copy(); np.fill_diagonal(Sd, -np.inf)
    dens = np.sort(Sd, axis=1)[:, -knn:].sum(1)
    idx = np.argsort(-dens)[:subset]; rem = np.setdiff1d(np.arange(len(S)), idx)
    D = 1.0 - S; np.fill_diagonal(D, 0.0)
    lab = pam(D[np.ix_(idx, idx)], GROUPS)
    gtr = np.zeros(len(S), int); gtr[idx] = lab; gtr[rem] = lab[S[rem][:, idx].argmax(1)]
    return gtr, lab[T[:, idx].argmax(1)]

X, y, child = load("autocorr")
res = {}
for f in folds(child, 1, k=9):
    tr = np.setdiff1d(np.arange(len(y)), f)
    Ztr, Zte = standardize(X[tr], X[f])
    S, T = coassoc(Ztr, Zte, seed=1)
    for sub in (150, 200, 300, 432):
        gtr, gte = read(S, T, 1, sub)
        res.setdefault(sub, []).append((name_groups := None) or (np.bincount(gtr[gte == y[f]], minlength=8)[1:].sum() / len(f)))
for sub, v in res.items():
    print(sub, round(float(np.mean(v)), 4))
```

```
script: scripts/step02.py
exit code: 1   time: 12.99 s
--- stdout ---
baseline autocorr seed1: {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481}

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_200/scripts/step02.py", line 39, in <module>
    res.setdefault(sub, []).append((name_groups := None) or (np.bincount(gtr[gte == y[f]], minlength=8)[1:].sum() / len(f)))
                                                                         ~~~^^^^^^^^^^^^^
IndexError: boolean index did not match indexed array along axis 0; size of axis is 384 but size of corresponding boolean axis is 48

```

## run_python Confirm density-subset pam is worse across subset sizes on autocorr seed 1

```python
import numpy as np
from movement_lab import train_map, links, pam, dist, GROUPS, load, standardize, folds, name_groups, hits

def coassoc(Ztr, Zte, maps=30, size=8, passes=100, seed=0):
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps; T += Q[np.ix_(b,a)]/maps
    return S, T

def read(S, T, seed, subset, knn=30):
    Sd = S.copy(); np.fill_diagonal(Sd, -np.inf)
    dens = np.sort(Sd, axis=1)[:, -knn:].sum(1)
    idx = np.argsort(-dens)[:subset]; rem = np.setdiff1d(np.arange(len(S)), idx)
    D = 1.0 - S; np.fill_diagonal(D, 0.0)
    lab = pam(D[np.ix_(idx, idx)], GROUPS)
    gtr = np.zeros(len(S), int); gtr[idx] = lab; gtr[rem] = lab[S[rem][:, idx].argmax(1)]
    return gtr, lab[T[:, idx].argmax(1)]

X, y, child = load("autocorr")
res = {}
for f in folds(child, 1, k=9)[:3]:
    tr = np.setdiff1d(np.arange(len(y)), f)
    Ztr, Zte = standardize(X[tr], X[f])
    S, T = coassoc(Ztr, Zte, seed=1)
    for sub in (150, 200, 300, 432):
        gtr, gte = read(S, T, 1, sub)
        res.setdefault(sub, []).append(hits(gtr, gte, y[tr], y[f]))
for sub, v in res.items():
    print("subset", sub, round(float(np.mean(v)), 4))
```

```
script: scripts/step03.py
exit code: 0   time: 7.46 s
--- stdout ---
subset 150 0.75
subset 200 0.7847
subset 300 0.7917
subset 432 0.8125

```

## finish 

```
Done.
```

## Summary

Built: replaced vote_links' spectral reading of the co-association matrix with a k-medoids reader — select the top-200 rows by local density (sum of top-30 co-association values), run pam on D = 1−S restricted to those rows, and assign the remaining rows and test rows to the group of their most similar selected row (nearest in S / T). Tested on autocorr, seed 1, all 9 folds: baseline 0.898; density-subset pam 0.727 (score) / 0.785 (3-fold check). Subset-size sweep (150/200/300/432) gave 0.75–0.81, all far below the baseline, and even the unrestricted pam-on-full-co-association variant (432) only reached 0.81. Conclusion: the idea fails — the spectral embedding of the co-association matrix is doing the essential work; k-medoids on 1−S (whether density-restricted or not) is a much weaker group reader, and restricting to dense rows does not compensate (guess: the dropped rows are not just noisy outliers but carry the task structure that spectral clustering exploits). Did not call score since the gap (0.08–0.17) is many times the seed noise; kept best.py unchanged.
