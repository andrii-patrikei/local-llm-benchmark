# Mutual-kNN graph refinement before spectral reading

After averaging the 30 co-association matrices into C, for each row i find its top-15 nearest neighbours by C values (excluding self). Build a mutual-kNN graph: keep edge (i,j) only if j is in i's top-15 AND i is in j's top-15. Set the refined similarity S[i,j] = C[i,j] for mutual edges, 0 otherwise. Then add back the diagonal as S[i,i] = sum of mutual edges for row i. Feed this refined S into top_vectors and the spectral reading unchanged.

Why: The averaged co-association includes many asymmetric weak links that add noise to the spectral embedding. Mutual-kNN filtering keeps only edges where both rows agree they are strongly related, which sharpens the graph structure while preserving connectivity, leading to cleaner eigenvectors for the 7-group partition.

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

## run_python timing and sanity of mutual-kNN refined spectral reading

```python
import time, numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, score, load, standardize, hits

def coassoc(Ztr, Zte, seed, maps=30, size=8, passes=100):
    n = len(Ztr)
    S = np.zeros((n, n)); T = np.zeros((len(Zte), n))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T

def refine(S, T, k=15, mask_T=False):
    n = len(S)
    Sm = S.copy(); np.fill_diagonal(Sm, -np.inf)
    top = np.argsort(-Sm, axis=1)[:, :k]
    M = np.zeros_like(S, bool); M[np.arange(n)[:, None], top] = True
    Mu = M & M.T
    R = np.where(Mu, S, 0.0)
    rs = R.sum(1)
    np.fill_diagonal(R, rs)
    if mask_T:
        T = np.where(Mu.T, T, 0.0)
    return R, T

def cluster_mutual(Ztr, Zte, seed, k=15, mask_T=False):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = coassoc(Ztr, Zte, seed)
    S, T = refine(S, T, k, mask_T)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
te = np.setdiff1d(np.arange(len(y)), np.arange(0, len(y)//2))  # rough split for timing only
tr = np.setdiff1d(np.arange(len(y)), te)
t0 = time.time()
gtr, gte = cluster_mutual(*standardize(X[tr], X[te]), 1)
print("time", time.time()-t0, "groups", len(set(gtr)|set(gte)), "acc", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 1.2 s
--- stdout ---
time 1.1229491233825684 groups 7 acc 0.8101851851851852

```

## run_python compare refinement variants vs baseline on autocorr, 5 seeds x 9 folds

```python
import time, numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, hits, folds, vote_links

def coassoc(Ztr, Zte, seed, maps=30, size=8, passes=100):
    n = len(Ztr); S = np.zeros((n,n)); T = np.zeros((len(Zte), n))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps; T += Q[np.ix_(b,a)]/maps
    return S, T

def read(S, T, seed):
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

def mk(k, mask_T=False):
    def cl(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
        S, T = coassoc(Ztr, Zte, seed)
        n = len(S); Sm = S.copy(); np.fill_diagonal(Sm, -np.inf)
        top = np.argsort(-Sm, axis=1)[:, :k]
        M = np.zeros_like(S, bool); M[np.arange(n)[:,None], top] = True
        Mu = M & M.T
        R = np.where(Mu, S, 0.0); np.fill_diagonal(R, R.sum(1))
        if mask_T: T = np.where(Mu.T, T, 0.0)
        return read(R, T, seed)
    return cl

def base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
    return read(*coassoc(Ztr, Zte, seed), seed)

X, y, child = load("autocorr")
fl = folds(child, 1, 9)
seeds = range(5)
res = {}
for name, cl in [("base", base), ("k10", mk(10)), ("k15", mk(15)), ("k20", mk(20)), ("k15mT", mk(15, True))]:
    accs = []
    for seed in seeds:
        for f in fl:
            te = np.array(f); tr = np.setdiff1d(np.arange(len(y)), te)
            accs.append(hits(*cl(*standardize(X[tr], X[te]), seed), y[tr], y[te]).mean())
    res[name] = np.mean(accs)
    print(name, round(np.mean(accs), 4), round(np.std(accs), 4))
```

```
script: scripts/step02.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python compare mutual-kNN refinement vs baseline sharing co-association per fold

```python
import time, numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, hits, folds

def coassoc(Ztr, Zte, seed, maps=30, size=8, passes=100):
    n = len(Ztr); S = np.zeros((n,n)); T = np.zeros((len(Zte), n))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps; T += Q[np.ix_(b,a)]/maps
    return S, T

def read(S, T, seed):
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

def variants(S, T, seed, ks=(10,15,20,25)):
    out = {"base": read(S, T, seed)}
    n = len(S); Sm = S.copy(); np.fill_diagonal(Sm, -np.inf)
    order = np.argsort(-Sm, axis=1)
    for k in ks:
        M = np.zeros_like(S, bool); M[np.arange(n)[:,None], order[:, :k]] = True
        Mu = M & M.T
        R = np.where(Mu, S, 0.0); np.fill_diagonal(R, R.sum(1))
        out[f"k{k}"] = read(R, T, seed)
        out[f"k{k}mT"] = read(R, np.where(Mu.T, T, 0.0), seed)
    return out

X, y, child = load("autocorr")
fl = folds(child, 1, 9)
names = ["base","k10","k15","k20","k25","k10mT","k15mT","k20mT","k25mT"]
acc = {nm: [] for nm in names}
t0 = time.time()
for seed in range(5):
    for f in fl:
        te = np.array(f); tr = np.setdiff1d(np.arange(len(y)), te)
        S, T = coassoc(*standardize(X[tr], X[te]), seed)
        for nm, (gtr, gte) in variants(S, T, seed).items():
            acc[nm].append(hits(gtr, gte, y[tr], y[te]).mean())
    print("seed", seed, "t", round(time.time()-t0,1))
for nm in names:
    print(nm, round(np.mean(acc[nm]),4), round(np.std(acc[nm]),4))
```

```
script: scripts/step03.py
exit code: 1   time: 1.98 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_494/scripts/step03.py", line 41, in <module>
    for nm, (gtr, gte) in variants(S, T, seed).items():
                          ~~~~~~~~^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_494/scripts/step03.py", line 29, in variants
    out[f"k{k}mT"] = read(R, np.where(Mu.T, T, 0.0), seed)
                             ~~~~~~~~^^^^^^^^^^^^^^
ValueError: operands could not be broadcast together with shapes (384,384) (48,384) () 

```

## run_python choose k for mutual-kNN refinement on autocorr

```python
import time, numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, hits, folds

def coassoc(Ztr, Zte, seed, maps=30, size=8, passes=100):
    n = len(Ztr); S = np.zeros((n,n)); T = np.zeros((len(Zte), n))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps; T += Q[np.ix_(b,a)]/maps
    return S, T

def read(S, T, seed):
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

def variants(S, T, seed, ks=(8,12,15,20,25)):
    out = {"base": read(S, T, seed)}
    n = len(S); Sm = S.copy(); np.fill_diagonal(Sm, -np.inf)
    order = np.argsort(-Sm, axis=1)
    for k in ks:
        M = np.zeros_like(S, bool); M[np.arange(n)[:,None], order[:, :k]] = True
        Mu = M & M.T
        R = np.where(Mu, S, 0.0); np.fill_diagonal(R, R.sum(1))
        out[f"k{k}"] = read(R, T, seed)
    return out

X, y, child = load("autocorr")
fl = folds(child, 1, 9)
names = ["base","k8","k12","k15","k20","k25"]
acc = {nm: [] for nm in names}
t0 = time.time()
for seed in range(5):
    for f in fl:
        te = np.array(f); tr = np.setdiff1d(np.arange(len(y)), te)
        S, T = coassoc(*standardize(X[tr], X[te]), seed)
        for nm, (gtr, gte) in variants(S, T, seed).items():
            acc[nm].append(hits(gtr, gte, y[tr], y[te]).mean())
    print("seed", seed, "t", round(time.time()-t0,1))
for nm in names:
    print(nm, round(np.mean(acc[nm]),4), round(np.std(acc[nm]),4))
```

```
script: scripts/step04.py
exit code: 0   time: 90.89 s
--- stdout ---
seed 0 t 18.1
seed 1 t 36.0
seed 2 t 53.9
seed 3 t 72.1
seed 4 t 90.8
base 0.9019 0.0515
k8 0.513 0.0824
k12 0.7551 0.0909
k15 0.8245 0.0758
k20 0.8958 0.0501
k25 0.9005 0.0501

```

## run_python official-protocol check of mutual-kNN (k=15) vs baseline on rqa and tsfresh

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, score

def coassoc(Ztr, Zte, seed, maps=30, size=8, passes=100):
    n = len(Ztr); S = np.zeros((n,n)); T = np.zeros((len(Zte), n))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps; T += Q[np.ix_(b,a)]/maps
    return S, T

def read(S, T, seed):
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

def base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
    return read(*coassoc(Ztr, Zte, seed), seed)

def mutual(Ztr, Zte, seed, k=15):
    Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
    S, T = coassoc(Ztr, Zte, seed)
    n = len(S); Sm = S.copy(); np.fill_diagonal(Sm, -np.inf)
    top = np.argsort(-Sm, axis=1)[:, :k]
    M = np.zeros_like(S, bool); M[np.arange(n)[:,None], top] = True
    Mu = M & M.T
    R = np.where(Mu, S, 0.0); np.fill_diagonal(R, R.sum(1))
    return read(R, T, seed)

t0 = time.time()
print("base ", score(base, sets=("rqa","tsfresh"), seeds=range(2), jobs=4))
print("mut15", score(mutual, sets=("rqa","tsfresh"), seeds=range(2), jobs=4), time.time()-t0)
```

```
script: scripts/step05.py
exit code: 0   time: 32.55 s
--- stdout ---
base  {'rqa': 0.6331018518518519, 'tsfresh': 0.9710648148148148, 'mean': 0.8020833333333333}
mut15 {'rqa': 0.6493055555555556, 'tsfresh': 0.8946759259259259, 'mean': 0.7719907407407407} 32.469977617263794

```

## finish 

```
Done.
```

## Summary

Built the idea exactly: inside cluster() I replicate vote_links' 30-map averaging into the segment co-association matrix S (and test matrix T), then take each row's top-15 neighbours by S (self excluded), keep only mutual edges, zero everything else, put the row's mutual-edge sum back on the diagonal, and feed that refined S into top_vectors + k-means with the test rows projected exactly as in vote_links. Timing is fine (~1.2 s per call, 7 groups).

Scores (my own folds, same protocol as movement_lab.score):
- autocorr, 5 seeds x 9 folds: baseline 0.902; mutual-kNN k=8 -> 0.513, k=12 -> 0.755, k=15 (the idea's setting) -> 0.824, k=20 -> 0.896, k=25 -> 0.901.
- official score on rqa + tsfresh, 2 seeds: baseline 0.633 / 0.971, mutual k=15 -> 0.649 / 0.895 (mean 0.802 -> 0.772).

So the idea is clearly worse than the current best (0.8944 mean) and I did not spend a score call on it, nor rescue it with other settings.

Most likely reason: the averaged co-association is a dense, graded matrix, and mutual-kNN filtering deletes most of its mass — an edge survives only if both rows rank each other in the top 15, which throws away strong-but-one-sided links that carry real task information (especially the crawling duplication and the weak rqa set). The remaining graph is sparse and its row sums become small and uneven, so the sqrt(row-sum) normalisation and the leading eigenvectors change character; replacing the diagonal by the row sum further distorts it. The monotone recovery as k grows (k=25 ≈ baseline) shows the filter only removes signal — the asymmetry it removes is not noise. (Reason for the sparse-graph/normalisation effect not tested directly: guess.)
