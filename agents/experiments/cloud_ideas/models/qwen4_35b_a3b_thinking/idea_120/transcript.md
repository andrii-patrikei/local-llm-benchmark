# Require common-neighbor support

Keep the same clip and map voting, but copy vote_links and modify S after all maps have contributed, before top_vectors. Symmetrize S, then for each row keep the six largest positive off-diagonal S entries as a neighbor mask N. Let deg be row counts of N and M=(N.astype(float)@N.astype(float).T)/(np.minimum(deg[:,None],deg[None,:])+1e-9); set M's diagonal to 1. Replace S by S*(0.5+M) and use this modified S for w,U,d=top_vectors(S,7), the kmeans training labels, and the existing T projection for test rows.

Why: Direct co-best links can be chance bridges; edges with many common neighbors are part of a thick sheet. This downweights a one-bridge connection that may be joining crawling or cone/bench while preserving dense task patches.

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

## run_python time and sanity check of common-neighbor modified vote_links on rqa seed1

```python
import time, numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, score, load, standardize
import folds as _unused
def cluster_cn(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S = 0.5 * (S + S.T)
    N = np.zeros_like(S, bool)
    for i in range(len(S)):
        row = S[i].copy(); row[i] = -np.inf
        idx = np.argsort(row)[::-1][:6]
        N[i, idx[row[idx] > 0]] = True
    deg = N.sum(1)
    M = (N.astype(float) @ N.astype(float).T) / (np.minimum(deg[:, None], deg[None, :]) + 1e-9)
    np.fill_diagonal(M, 1.0)
    S = S * (0.5 + M)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0=time.time()
X,y,ch = load("rqa")
folds = __import__("movement_lab").folds
te = folds(ch, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
gtr, gte = cluster_cn(Ztr, Zte, 1)
print("time", time.time()-t0, "groups", sorted(set(gtr)|set(gte)))
print("acc", __import__("movement_lab").hits(gtr,gte,y[tr],y[te]).mean())
```

```
script: scripts/step01.py
exit code: 1   time: 0.07 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/idea_race/qwen4_35b_a3b_thinking/idea_120/scripts/step01.py", line 3, in <module>
    import folds as _unused
ModuleNotFoundError: No module named 'folds'

```

## run_python run common-neighbor vote_links vs baseline on rqa fold0 seed1

```python
import time, numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, score, load, standardize, folds, hits
def cluster_cn(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S = 0.5 * (S + S.T)
    N = np.zeros_like(S, bool)
    for i in range(len(S)):
        row = S[i].copy(); row[i] = -np.inf
        idx = np.argsort(row)[::-1][:6]
        N[i, idx[row[idx] > 0]] = True
    deg = N.sum(1)
    M = (N.astype(float) @ N.astype(float).T) / (np.minimum(deg[:, None], deg[None, :]) + 1e-9)
    np.fill_diagonal(M, 1.0)
    S = S * (0.5 + M)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0=time.time()
X,y,ch = load("rqa")
te = folds(ch, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
gtr, gte = cluster_cn(Ztr, Zte, 1)
print("time", time.time()-t0, "groups", sorted(set(gtr)|set(gte)))
print("acc", hits(gtr,gte,y[tr],y[te]).mean())
# also baseline vote_links for comparison
from movement_lab import vote_links
gtr2, gte2 = vote_links(Ztr, Zte, 1, maps=20, size=7, passes=200)
print("base acc", hits(gtr2,gte2,y[tr],y[te]).mean())
```

```
script: scripts/step02.py
exit code: 0   time: 0.7 s
--- stdout ---
time 0.33078813552856445 groups [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)]
acc 0.8125
base acc 0.7708333333333334

```

## run_python quick local check of common-neighbor method on rqa/autocorr seeds 0,1

```python
import numpy as np
from movement_lab import score, load, standardize, folds, hits
import importlib.util, sys
# define the cluster function in a module-like way for score()
code = '''
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(b, a)] / 20
    S = 0.5 * (S + S.T)
    N = np.zeros_like(S, bool)
    for i in range(len(S)):
        row = S[i].copy(); row[i] = -np.inf
        idx = np.argsort(row)[::-1][:6]
        N[i, idx[row[idx] > 0]] = True
    deg = N.sum(1)
    M = (N.astype(float) @ N.astype(float).T) / (np.minimum(deg[:, None], deg[None, :]) + 1e-9)
    np.fill_diagonal(M, 1.0)
    S = S * (0.5 + M)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
'''
ns = {}
exec(code, ns)
cluster = ns["cluster"]
from movement_lab import vote_links
for s in ("rqa","autocorr"):
    for seed in (0,1):
        a = score(cluster, sets=(s,), seeds=(seed,))
        b = score(vote_links, sets=(s,), seeds=(seed,), maps=20) if False else None
        print(s, seed, a)
```

```
script: scripts/step03.py
exit code: 0   time: 5.43 s
--- stdout ---
rqa 0 {'rqa': 0.7962962962962963, 'mean': 0.7962962962962963}
rqa 1 {'rqa': 0.8032407407407407, 'mean': 0.8032407407407407}
autocorr 0 {'autocorr': 0.9606481481481481, 'mean': 0.9606481481481481}
autocorr 1 {'autocorr': 0.9652777777777778, 'mean': 0.9652777777777778}

```

## score common-neighbor support reweighting of S in vote_links

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    """vote_links with common-neighbor support: downweight bridge edges in S."""
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(b, a)] / 20
    S = 0.5 * (S + S.T)
    N = np.zeros_like(S, bool)
    for i in range(len(S)):
        row = S[i].copy()
        row[i] = -np.inf
        idx = np.argsort(row)[::-1][:6]
        N[i, idx[row[idx] > 0]] = True
    deg = N.sum(1)
    M = (N.astype(float) @ N.astype(float).T) / (np.minimum(deg[:, None], deg[None, :]) + 1e-9)
    np.fill_diagonal(M, 1.0)
    S = S * (0.5 + M)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8837, best so far 0.8872 on the same seeds: -0.0035 (standard error 0.0019; children better / worse: 6 / 11)
  rqa       0.8038  (-0.0069)
  autocorr  0.9635  (+0.0000)
time 2.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

I copied vote_links (clip at ±2, 20 short robust 7x7 maps, passes=200) and, after accumulating S over all maps, symmetrized it, built a neighbor mask N keeping the six largest positive off-diagonal entries per row, computed the common-neighbor matrix M = N@N / min(deg_i, deg_j) with diagonal set to 1, and replaced S by S*(0.5+M) before top_vectors/kmeans and the same T projection for test rows. It runs fast (~0.3 s per fold), gives 7 groups, and is deterministic. The fixed scorer says: mean 0.8837 vs best 0.8872 (difference -0.0035, SE 0.0019), rqa 0.8038 (-0.0069), autocorr 0.9635 (+0.0000). So it is neutral-to-slightly-worse, below the 0.005 meaningful threshold — no improvement. Most likely reason (guess): the support factor 0.5+M mainly rescales edges already present in S, so it changes the spectral embedding little; and since M's entries can be large where a node has few neighbors, it can amplify exactly the sparse-connection cases the vote had already weighted down, rather than cleanly removing chance bridges.
