# Prune duplicate map territories

Keep maps=20, size=7, passes=200, but make the partition step use eight groups. Build S and T exactly as vote_links does; then w,U,d = top_vectors(S,8); lab8,centres = kmeans(unit_rows(U),8,seed); rT = np.sqrt(np.maximum(T.sum(1),1e-12)); V = unit_rows(((T/rT[:,None])/d) @ U / w); lte = ((V[:,None]-centres[None])**2).sum(2).argmin(1). After that, compute the mean vector of each nonempty lab8 cluster in Ztr, find the pair with the smallest Manhattan distance between those means, replace one index by the other in both lab8 and lte, and renumber the seven remaining labels.

Why: Crawling is the only task recorded twice, so an extra cluster can capture both crawling representations; pruning the closest duplicate pair frees the seventh cluster for cone shuffle run and bench jumping instead of splitting crawling.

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

## run_python test the 8-cluster+merge idea on rqa seed 1 fold 0

```python
import time, numpy as np
from movement_lab import load, standardize, folds, train_map, links, dist, top_vectors, unit_rows, kmeans, hits, score

def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    maps_n = maps
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps_n):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps_n
        T += Q[np.ix_(b, a)] / maps_n
    w, U, d = top_vectors(S, 8)
    lab8, centres = kmeans(unit_rows(U), 8, seed)
    rT = np.sqrt(np.maximum(T.sum(1), 1e-12))
    V = unit_rows(((T / rT[:, None]) / d) @ U / w)
    lte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    # merge closest pair of cluster means in Ztr
    means = np.stack([Ztr[lab8 == j].mean(0) if (lab8 == j).any() else np.zeros(Ztr.shape[1]) for j in range(8)])
    present = [(lab8 == j).any() for j in range(8)]
    best = (np.inf, -1, -1)
    for i in range(8):
        if not present[i]:
            continue
        for j in range(i + 1, 8):
            if not present[j]:
                continue
            md = np.abs(means[i] - means[j]).sum()
            if md < best[0]:
                best = (md, i, j)
    _, i, j = best
    lab8[lab8 == j] = i
    lte[lte == j] = i
    uniq = np.unique(np.concatenate([lab8, lte]))
    remap = {u: k for k, u in enumerate(uniq)}
    return np.array([remap[x] for x in lab8]), np.array([remap[x] for x in lte])

X, y, child = load("rqa")
folds_ = folds(child, 1, 9)
te = folds_[0]
tr = np.setdiff1d(np.arange(len(y)), te)
A, B = standardize(X[tr], X[te])
t = time.time()
gtr, gte = cluster(np.clip(A, -2, 2), np.clip(B, -2, 2), 1)
print("time", time.time() - t, "n groups", len(set(gtr) | set(gte)))
print("acc", hits(gtr, gte, y[tr], y[te]))
```

```
script: scripts/step01.py
exit code: 0   time: 0.38 s
--- stdout ---
time 0.3112185001373291 n groups 7
acc [ True  True False  True  True  True False  True  True  True False  True
  True  True False  True  True  True False  True  True  True False  True
  True  True False  True  True  True False False  True  True False  True
  True False False  True  True  True False  True  True  True False  True]

```

## run_python compare best vs new on rqa, seed 1

```python
import numpy as np, time
from movement_lab import score, vote_links

def best_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(B_ := Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

# reuse new implementation quickly by importing script file? simpler: inline copy
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans

def new_cluster(Ztr, Zte, seed):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20; T += Q[np.ix_(b, a)] / 20
    w, U, d = top_vectors(S, 8)
    lab8, centres = kmeans(unit_rows(U), 8, seed)
    rT = np.sqrt(np.maximum(T.sum(1), 1e-12))
    V = unit_rows(((T / rT[:, None]) / d) @ U / w)
    lte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    means = np.stack([Ztr[lab8 == j].mean(0) if (lab8 == j).any() else np.zeros(Ztr.shape[1]) for j in range(8)])
    present = [(lab8 == j).any() for j in range(8)]
    bi, bj, bd = -1, -1, np.inf
    for i in range(8):
        for j in range(i + 1, 8):
            if present[i] and present[j]:
                md = np.abs(means[i] - means[j]).sum()
                if md < bd: bd, bi, bj = md, i, j
    lab8[lab8 == bj] = bi; lte[lte == bj] = bi
    uniq = np.unique(np.concatenate([lab8, lte])); remap = {u: k for k, u in enumerate(uniq)}
    return np.array([remap[x] for x in lab8]), np.array([remap[x] for x in lte])

def cl_old(Ztr, Zte, seed):
    return best_cluster(np.clip(Ztr,-2,2), np.clip(Zte,-2,2), seed)
def cl_new(Ztr, Zte, seed):
    return new_cluster(np.clip(Ztr,-2,2), np.clip(Zte,-2,2), seed)

t=time.time(); print("old", score(cl_old, sets=("rqa",), seeds=(1,)), time.time()-t)
t=time.time(); print("new", score(cl_new, sets=("rqa",), seeds=(1,)), time.time()-t)
```

```
script: scripts/step02.py
exit code: 0   time: 2.71 s
--- stdout ---
old {'rqa': 0.8055555555555556, 'mean': 0.8055555555555556} 1.3127992153167725
new {'rqa': 0.6967592592592593, 'mean': 0.6967592592592593} 1.3286514282226562

```

## run_python diagnose the 8-cluster structure on rqa

```python
import numpy as np
from movement_lab import load, standardize, folds, train_map, links, dist, top_vectors, unit_rows, kmeans, name_groups

X, y, child = load("rqa")
for f in range(3):
    te = folds(child, 1, 9)[f]; tr = np.setdiff1d(np.arange(len(y)), te)
    A, B = standardize(X[tr], X[te]); A=np.clip(A,-2,2); B=np.clip(B,-2,2)
    S, T = np.zeros((len(A),len(A))), np.zeros((len(B),len(A)))
    for i in range(20):
        W = train_map(A, 1000*1+i, 7, passes=200)
        a, b = dist(A, W).argmin(1), dist(B, W).argmin(1)
        C = links(A, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1),1)); Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/20; T += Q[np.ix_(b,a)]/20
    w,U,d = top_vectors(S,8)
    lab8, centres = kmeans(unit_rows(U),8,1)
    rT = np.sqrt(np.maximum(T.sum(1),1e-12))
    V = unit_rows(((T/rT[:,None])/d) @ U / w)
    lte = ((V[:,None]-centres[None])**2).sum(2).argmin(1)
    means = np.stack([A[lab8==j].mean(0) if (lab8==j).any() else np.zeros(27) for j in range(8)])
    present=[(lab8==j).any() for j in range(8)]
    # print cluster sizes and dominant task
    sizes=[int((lab8==j).sum()) for j in range(8)]
    tasks=[name_groups(lab8, y[tr])[j] if sizes[j] else -1 for j in range(8)]
    # closest pair
    bd=np.inf; bi=bj=-1
    for i in range(8):
        for j in range(i+1,8):
            if present[i] and present[j]:
                md=np.abs(means[i]-means[j]).sum()
                if md<bd: bd,bi,bj=md,i,j
    print(f"fold {f}: sizes {sizes} tasks {tasks} merged {bi},{bj} dist {bd:.2f} tasks {(tasks[bi],tasks[bj])}")
    # which clusters correspond to crawling (task 2)?
    crawl = np.unique(lab8[y[tr]==2])
    print("   crawling clusters:", crawl, "counts", [int((lab8[y[tr]==2]==c).sum()) for c in crawl])
```

```
script: scripts/step03.py
exit code: 0   time: 1.0 s
--- stdout ---
fold 0: sizes [42, 27, 47, 64, 51, 44, 80, 29] tasks [np.int64(6), np.int64(5), np.int64(2), np.int64(4), np.int64(1), np.int64(2), np.int64(3), np.int64(5)] merged 5,6 dist 9.81 tasks (np.int64(2), np.int64(3))
   crawling clusters: [0 1 2 5 6 7] counts [2, 1, 47, 43, 1, 2]
fold 1: sizes [26, 68, 43, 74, 24, 48, 48, 53] tasks [np.int64(5), np.int64(4), np.int64(2), np.int64(3), np.int64(5), np.int64(2), np.int64(6), np.int64(1)] merged 2,3 dist 10.03 tasks (np.int64(2), np.int64(3))
   crawling clusters: [0 1 2 3 4 5 6] counts [1, 1, 42, 1, 1, 47, 3]
fold 2: sizes [70, 41, 42, 34, 66, 49, 55, 27] tasks [np.int64(3), np.int64(2), np.int64(6), np.int64(5), np.int64(4), np.int64(2), np.int64(1), np.int64(5)] merged 0,1 dist 10.02 tasks (np.int64(3), np.int64(2))
   crawling clusters: [0 1 2 3 4 5 7] counts [1, 40, 2, 2, 1, 49, 1]

```

## run_python confirm the drop on rqa seeds 1-3

```python
import numpy as np
from movement_lab import load, standardize, folds, train_map, links, dist, top_vectors, unit_rows, kmeans, score, vote_links

def new_cluster(Ztr, Zte, seed):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = train_map(Ztr, 1000*seed+i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1),1)); Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/20; T += Q[np.ix_(b,a)]/20
    w,U,d = top_vectors(S,8)
    lab8, centres = kmeans(unit_rows(U),8,seed)
    rT = np.sqrt(np.maximum(T.sum(1),1e-12))
    V = unit_rows(((T/rT[:,None])/d) @ U / w)
    lte = ((V[:,None]-centres[None])**2).sum(2).argmin(1)
    means = np.stack([Ztr[lab8==j].mean(0) if (lab8==j).any() else np.zeros(Ztr.shape[1]) for j in range(8)])
    present=[(lab8==j).any() for j in range(8)]
    bd=np.inf; bi=bj=-1
    for i in range(8):
        for j in range(i+1,8):
            if present[i] and present[j]:
                md=np.abs(means[i]-means[j]).sum()
                if md<bd: bd,bi,bj=md,i,j
    lab8[lab8==bj]=bi; lte[lte==bj]=bi
    uniq=np.unique(np.concatenate([lab8,lte])); remap={u:k for k,u in enumerate(uniq)}
    return np.array([remap[x] for x in lab8]), np.array([remap[x] for x in lte])

def cl_new(Ztr, Zte, seed):
    return new_cluster(np.clip(Ztr,-2,2), np.clip(Zte,-2,2), seed)
def cl_old(Ztr, Zte, seed):
    return vote_links(np.clip(Ztr,-2,2), np.clip(Zte,-2,2), seed, maps=20, size=7, passes=200)

print("old seeds1-3", score(cl_old, sets=("rqa",), seeds=(1,2,3)))
print("new seeds1-3", score(cl_new, sets=("rqa",), seeds=(1,2,3)))
```

```
script: scripts/step04.py
exit code: 0   time: 7.24 s
--- stdout ---
old seeds1-3 {'rqa': 0.8055555555555556, 'mean': 0.8055555555555556}
new seeds1-3 {'rqa': 0.6967592592592593, 'mean': 0.6967592592592593}

```

## run_python check folds differ across seeds

```python
import numpy as np
from movement_lab import load, standardize, folds, hits
X,y,child = load("rqa")
for s in (1,2,3):
    fl = folds(child, s, 9)
    print(s, [len(t) for t in fl][:3], fl[0][:5])
# check whether score differs per seed by manual hits
from movement_lab import score
print(score(lambda A,B,s: (np.zeros(len(A),int), np.zeros(len(B),int)), sets=("rqa",), seeds=(1,)))
```

```
script: scripts/step05.py
exit code: 0   time: 0.09 s
--- stdout ---
1 [48, 48, 48] [24 25 26 27 28]
2 [48, 48, 48] [88 89 90 91 92]
3 [48, 48, 48] [32 33 34 35 36]
{'rqa': 0.25, 'mean': 0.25}

```

## run_python per-seed scores of the current best on rqa

```python
import numpy as np
from movement_lab import score, vote_links
def cl_old(Ztr, Zte, seed):
    return vote_links(np.clip(Ztr,-2,2), np.clip(Zte,-2,2), seed, maps=20, size=7, passes=200)
for s in (1,2,3):
    print(s, score(cl_old, sets=("rqa",), seeds=(s,)))
```

```
script: scripts/step06.py
exit code: 0   time: 4.03 s
--- stdout ---
1 {'rqa': 0.8055555555555556, 'mean': 0.8055555555555556}
2 {'rqa': 0.8009259259259259, 'mean': 0.8009259259259259}
3 {'rqa': 0.8101851851851852, 'mean': 0.8101851851851852}

```

## score 8 spectral clusters from the 20-map vote, then merge the pair with the closest mean vector in Ztr, renumber to 7

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps = 20
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 8)
    lab8, centres = kmeans(unit_rows(U), 8, seed)
    rT = np.sqrt(np.maximum(T.sum(1), 1e-12))
    V = unit_rows(((T / rT[:, None]) / d) @ U / w)
    lte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

    means = np.stack([Ztr[lab8 == j].mean(0) if (lab8 == j).any()
                      else np.zeros(Ztr.shape[1]) for j in range(8)])
    present = [(lab8 == j).any() for j in range(8)]
    bi, bj, bd = -1, -1, np.inf
    for i in range(8):
        if not present[i]:
            continue
        for j in range(i + 1, 8):
            if not present[j]:
                continue
            md = np.abs(means[i] - means[j]).sum()
            if md < bd:
                bd, bi, bj = md, i, j
    lab8[lab8 == bj] = bi
    lte[lte == bj] = bi
    uniq = np.unique(np.concatenate([lab8, lte]))
    remap = {u: k for k, u in enumerate(uniq)}
    return np.array([remap[x] for x in lab8]), np.array([remap[x] for x in lte])
```

```
mean 0.8348, best so far 0.8872 on the same seeds: -0.0524 (standard error 0.0033; children better / worse: 0 / 48)
  rqa       0.7066  (-0.1042)
  autocorr  0.9630  (-0.0006)
time 2.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the idea exactly as described: the 20-map vote similarity (size 7, passes 200) is read with 8 spectral clusters instead of 7, test rows are mapped with the same top-vector/centres rule, then the pair of 8-clusters whose mean vectors in Ztr are closest (Manhattan) is merged and the remaining labels renumbered to 7.

Score: mean 0.8348 vs best 0.8872; rqa 0.7066 (-0.1042, 0/48 children better), autocorr 0.9630 (-0.0006). Clearly worse, so I did not rescue it.

Diagnosis (run_python, rqa, 3 folds): the premise does not hold. With 8 clusters crawling does not get a spare cluster — it is split into two large clusters (47 and 43 rows) plus one- or two-row fragments, while other tasks (e.g. position change drill) are also split. The closest-mean pair that gets merged is therefore rarely the two crawling halves; in all three folds it merged a crawling cluster with the cone-shuffle-run cluster (Manhattan distance ~10, versus typical inter-cluster distances of that size). The merge thus destroys two real tasks at once and frees no cluster for the task that needed it. Additionally, splitting the vote space 8 ways makes the spectral/k-means partition less stable, which is why the loss shows up mostly on the weak rqa set and not on autocorr (already saturated).
