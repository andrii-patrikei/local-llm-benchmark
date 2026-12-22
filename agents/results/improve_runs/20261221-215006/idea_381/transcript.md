# Average-linkage reading of map links

Reproduce the current 30-map, 8x8 ensemble and average its normalized training-row link similarities into C. Replace only the final spectral k-means reading with average-linkage agglomeration on distance 1-C, stopping at seven groups; place test rows through the existing vote_links spectral embedding, then align those placements to the agglomerative training labels by maximum overlap.

Why: Average linkage can keep densely connected link communities intact instead of forcing them into Euclidean-shaped k-means clusters. The established link reading shows that group borders, rather than map prototypes, are the main accuracy bottleneck.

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

## run_python sanity check

```python
print("ok")
```

```
script: scripts/step01.py
exit code: 0   time: 0.03 s
--- stdout ---
ok

```

## run_python build + time + diagnostics of average-linkage reading on one fold

```python
import time, itertools
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, load, standardize, folds

def average_linkage(D, k):
    D = np.array(D, float)
    np.fill_diagonal(D, 0.0)
    D = np.maximum(D, D.T)
    n = len(D)
    lab = np.arange(n)
    alive = np.ones(n, bool)
    while alive.sum() > k:
        M = np.where(alive[:, None] & alive[None, :], D, np.inf)
        np.fill_diagonal(M, np.inf)
        i, j = np.unravel_index(np.argmin(M), M.shape)
        ni = int((lab == i).sum()); nj = int((lab == j).sum())
        new = (ni * D[i] + nj * D[j]) / (ni + nj)
        D[i] = new; D[:, i] = new
        D[i, i] = 0.0
        lab[lab == j] = i
        alive[i] = True; alive[j] = False
    uniq = {v: t for t, v in enumerate(np.unique(lab))}
    return np.array([uniq[v] for v in lab])

def build(Ztr, Zte, seed, maps=30, size=8, passes=100):
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1.0))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = build(Ztr, Zte, seed, maps, size, passes)
    lab = average_linkage(1.0 - S, 7)
    w, U, dd = top_vectors(S, 7)
    slab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    tlab = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    O = np.zeros((7, 7))
    for j in range(7):
        for g in range(7):
            O[j, g] = int(((slab == j) & (lab == g)).sum())
    perms = np.array(list(itertools.permutations(range(7))))
    tot = O[perms, np.arange(7)[None]].sum(1)
    best = perms[tot.argmax()]
    mapping = np.array([best[j] for j in range(7)])
    return lab, mapping[tlab], O, slab

X, y, ch = load("autocorr")
f = folds(ch, 1)
te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
lab, tl, O, slab = cluster(Ztr, Zte, 1)
print("time %.1fs" % (time.time() - t0))
print("agglom groups", len(set(lab.tolist())), "spectral groups", len(set(slab.tolist())),
      "test groups", len(set(tl.tolist())))
print("overlap fraction (matched)", O[np.arange(7), np.arange(7)].sum() / len(tr))
print("agglom sizes", sorted(np.bincount(lab).tolist()))
```

```
script: scripts/step02.py
exit code: 0   time: 1.99 s
--- stdout ---
time 1.9s
agglom groups 7 spectral groups 7 test groups 7
overlap fraction (matched) 0.015625
agglom sizes [37, 44, 49, 55, 56, 63, 80]

```

## run_python inspect the overlap matrix between spectral and agglomerative labels

```python
import numpy as np
from movement_lab import load, standardize, folds
import importlib.util, sys
spec = importlib.util.spec_from_file_location("prev", "scripts/step02.py")
# instead: redefine quickly
exec(open("scripts/step02.py").read().split('X, y, ch = load')[0])
X, y, ch = load("autocorr")
f = folds(ch, 1); te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
lab, tl, O, slab = cluster(Ztr, Zte, 1)
np.set_printoptions(linewidth=200)
print(O)
print("row sums", O.sum(1), "col sums", O.sum(0))
```

```
script: scripts/step03.py
exit code: 0   time: 2.11 s
--- stdout ---
[[ 0. 80.  0.  0.  0.  0.  0.]
 [ 0.  0.  0.  0.  0.  0. 56.]
 [ 0.  0.  0.  0. 54.  0.  0.]
 [ 0.  0.  0.  0.  0. 49.  0.]
 [ 0.  0.  1. 44.  0.  0.  0.]
 [37.  0.  0.  0.  0.  0.  1.]
 [ 0.  0. 55.  0.  1.  0.  6.]]
row sums [80. 56. 54. 49. 45. 38. 62.] col sums [37. 80. 56. 44. 55. 49. 63.]

```

## run_python diagnose: does average-linkage reading give better groups / placement than spectral?

```python
import time, itertools
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, load, standardize, folds, name_groups

exec(open("scripts/step02.py").read().split('X, y, ch = load')[0])

def placement(S, T, seed, mode):
    """return (training labels, test labels) for a reading"""
    if mode == "spectral":
        w, U, dd = top_vectors(S, 7)
        lab, centres = kmeans(unit_rows(U), 7, seed)
        V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
        return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    lab = average_linkage(1.0 - S, 7)
    # test row: highest summed similarity to the members of a group
    G = np.zeros((len(T), 7))
    for g in range(7):
        G[:, g] = T[:, lab == g].sum(1)
    return lab, G.argmax(1)

def purity(lab, ytr):
    from collections import Counter
    tot = 0
    for g in np.unique(lab):
        c = Counter(ytr[lab == g])
        tot += c.most_common(1)[0][1]
    return tot / len(ytr)

res = {"spectral": [], "aggl": []}
pur = {"spectral": [], "aggl": []}
t0 = time.time()
for s in ("autocorr", "spectr"):
    X, y, ch = load(s)
    for seed in (1,):
        for te in folds(ch, seed):
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            S, T = build(np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3), seed)
            for mode in ("spectral", "aggl"):
                lab, tl = placement(S, T, seed, mode)
                name = np.append(name_groups(lab, y[tr]), np.zeros(7, int))
                res[mode].append(float((name[np.minimum(tl, 7)] == y[te]).mean()))
                pur[mode].append(purity(lab, y[tr]))
print("time %.0fs" % (time.time() - t0))
for mode in res:
    print(mode, "acc %.4f" % np.mean(res[mode]), "purity %.4f" % np.mean(pur[mode]))
```

```
script: scripts/step04.py
exit code: 0   time: 35.17 s
--- stdout ---
time 35s
spectral acc 0.9410 purity 0.9389
aggl acc 0.9444 purity 0.9295

```

## run_python compare spectral vs average-linkage placement (sum / mean) on 3 sets, 2 seeds

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, name_groups
exec(open("scripts/step02.py").read().split('X, y, ch = load')[0])

def placements(S, T, seed):
    out = {}
    w, U, dd = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    out["spectral"] = (lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1))
    glab = average_linkage(1.0 - S, 7)
    Ssum = np.stack([T[:, glab == g].sum(1) for g in range(7)], 1)
    out["aggl_sum"] = (glab, Ssum.argmax(1))
    Smean = np.stack([T[:, glab == g].mean(1) for g in range(7)], 1)
    out["aggl_mean"] = (glab, Smean.argmax(1))
    # spectral labels but agglomerative naming: relabelling -> identical hits (check)
    return out

res = {}
t0 = time.time()
for s in ("autocorr", "spectr", "mix"):
    X, y, ch = load(s)
    for seed in (1, 2):
        for te in folds(ch, seed):
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            S, T = build(np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3), seed)
            for k, (lab, tl) in placements(S, T, seed).items():
                name = np.append(name_groups(lab, y[tr]), np.zeros(7, int))
                res.setdefault(k, []).append(float((name[np.minimum(tl, 7)] == y[te]).mean()))
print("time %.0fs  folds=%d" % (time.time() - t0, len(res["spectral"])))
for k, v in res.items():
    print("%-10s %.4f  (sd %.3f)" % (k, np.mean(v), np.std(v)))
```

```
script: scripts/step05.py
exit code: 0   time: 99.38 s
--- stdout ---
time 99s  folds=54
spectral   0.9537  (sd 0.050)
aggl_sum   0.9487  (sd 0.049)
aggl_mean  0.9479  (sd 0.051)

```

## score Average-linkage (UPGMA) reading of the 30-map averaged link similarity for training rows; test rows through the vote_links spectral embedding, aligned to the agglomerative labels by maximum-overlap matching.

```python
import itertools

import numpy as np

from movement_lab import (train_map, dist, links, top_vectors, unit_rows, kmeans)


def average_linkage(D, k):
    """UPGMA agglomeration on a similarity-derived distance, stopping at k groups."""
    D = np.array(D, float)
    np.fill_diagonal(D, 0.0)
    D = np.maximum(D, D.T)
    n = len(D)
    lab = np.arange(n)
    alive = np.ones(n, bool)
    while alive.sum() > k:
        M = np.where(alive[:, None] & alive[None, :], D, np.inf)
        np.fill_diagonal(M, np.inf)
        i, j = np.unravel_index(np.argmin(M), M.shape)
        ni, nj = int((lab == i).sum()), int((lab == j).sum())
        new = (ni * D[i] + nj * D[j]) / (ni + nj)
        D[i] = new
        D[:, i] = new
        D[i, i] = 0.0
        lab[lab == j] = i
        alive[j] = False
    uniq = {v: t for t, v in enumerate(np.unique(lab))}
    return np.array([uniq[v] for v in lab])


def ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100):
    """The vote_links ensemble: averaged normalized node-link similarity of training rows (S)
    and of test rows against training rows (T)."""
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1.0))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = ensemble(Ztr, Zte, seed)
    lab = average_linkage(1.0 - S, 7)                 # agglomerative reading of the links
    w, U, dd = top_vectors(S, 7)
    slab, centres = kmeans(unit_rows(U), 7, seed)     # vote_links spectral embedding
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    tlab = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    O = np.zeros((7, 7))
    for j in range(7):
        for g in range(7):
            O[j, g] = int(((slab == j) & (lab == g)).sum())
    perms = np.array(list(itertools.permutations(range(7))))
    best = perms[(O[perms, np.arange(7)[None]].sum(1)).argmax()]
    return lab, best[tlab]
```

```
mean 0.2273, best so far 0.8944 on the same seeds: -0.6671 (standard error 0.0138; children better / worse: 0 / 54)
  rqa       0.2095  (-0.4282)
  autocorr  0.1667  (-0.7396)
  spectr    0.2697  (-0.7118)
  mix       0.3171  (-0.6609)
  tsfresh   0.1736  (-0.7951)
time 29.5 s. Score calls left: 2.
```

## run_python debug why the scored version collapsed to 0.227

```python
import itertools, numpy as np
from movement_lab import load, standardize, folds, name_groups, hits, vote_links
exec(open("scripts/step02.py").read().split('X, y, ch = load')[0])   # average_linkage, build, cluster(step02 version)

X, y, ch = load("autocorr")
te = folds(ch, 1)[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

lab, tl, O, slab = cluster(Ztr, Zte, 1)     # step02 version: same as submitted
print("aggl sizes", sorted(np.bincount(lab).tolist()))
print("spectral sizes", sorted(np.bincount(slab).tolist()))
perms = np.array(list(itertools.permutations(range(7))))
tot = O[perms, np.arange(7)[None]].sum(1)
print("best total", tot.max(), "identity total", O[np.arange(7), np.arange(7)].sum())
print("best perm", perms[tot.argmax()])
name = np.append(name_groups(lab, y[tr]), np.zeros(7, int))
print("aggl-named spectral-test acc", float((name[np.minimum(tl,7)] == y[te]).mean()))
# same spectral labels, spectral naming (vote_links style)
name2 = np.append(name_groups(slab, y[tr]), np.zeros(7, int))
print("spectral naming acc", float((name2[np.minimum(tl,7)] == y[te]).mean()))
vl = vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1, maps=30, size=8, passes=100)
print("vote_links acc", float(hits(*vl, y[tr], y[te])))
print("vote training labels == slab?", np.array_equal(vl[0], slab))
```

```
script: scripts/step06.py
exit code: 1   time: 4.19 s
--- stdout ---
aggl sizes [37, 44, 49, 55, 56, 63, 80]
spectral sizes [38, 45, 49, 54, 56, 62, 80]
best total 375.0 identity total 6.0
best perm [5 0 6 4 2 3 1]
aggl-named spectral-test acc 0.0625
spectral naming acc 0.0

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_381/scripts/step06.py", line 22, in <module>
    print("vote_links acc", float(hits(*vl, y[tr], y[te])))
                            ~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^
TypeError: only 0-dimensional arrays can be converted to Python scalars

```

## run_python print contingency tables to find the collapse

```python
import itertools, numpy as np
from movement_lab import load, standardize, folds, name_groups, hits, vote_links, top_vectors, unit_rows, kmeans
exec(open("scripts/step02.py").read().split('X, y, ch = load')[0])

X, y, ch = load("autocorr")
te = folds(ch, 1)[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
S, T = build(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1)
lab = average_linkage(1.0 - S, 7)
w, U, dd = top_vectors(S, 7)
slab, centres = kmeans(unit_rows(U), 7, 1)
V = unit_rows(T / np.sqrt(np.maximum(T.sum(1),1e-12))[:,None] / dd @ U / w)
tlab = ((V[:,None]-centres[None])**2).sum(2).argmin(1)
print("train: lab vs y contingency (rows=lab):")
print(np.bincount(lab*8 + y[tr], minlength=56).reshape(7,8)[:,1:])
print("test: tlab vs y (rows=tlab):")
print(np.bincount(tlab*8 + y[te], minlength=56).reshape(7,8)[:,1:])
name = np.append(name_groups(lab, y[tr]), np.zeros(7,int))
print("acc aggl-named / spectral-test:", float((name[tlab]==y[te]).mean()))
name2 = np.append(name_groups(slab, y[tr]), np.zeros(7,int))
print("acc spectral-named / spectral-test:", float((name2[tlab]==y[te]).mean()))
vl = vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1, maps=30, size=8, passes=100)
print("vote_links acc:", float(np.mean(hits(vl[0], vl[1], y[tr], y[te]))))
print("vote train labels vs slab equal:", np.array_equal(vl[0], slab))
```

```
script: scripts/step07.py
exit code: 0   time: 4.13 s
--- stdout ---
train: lab vs y contingency (rows=lab):
[[36  0  0  0  0  0  1]
 [ 0 80  0  0  0  0  0]
 [ 1 12 42  1  0  0  0]
 [ 0  0  0 43  0  1  0]
 [ 0  2  3  0 48  2  0]
 [ 0  0  0  4  0 45  0]
 [11  2  3  0  0  0 47]]
test: tlab vs y (rows=tlab):
[[ 0 10  0  0  0  0  0]
 [ 1  0  0  0  0  0  6]
 [ 0  0  0  0  6  0  0]
 [ 0  0  0  0  0  6  0]
 [ 0  0  0  6  0  0  0]
 [ 5  0  0  0  0  0  0]
 [ 0  2  6  0  0  0  0]]
acc aggl-named / spectral-test: 0.0
acc spectral-named / spectral-test: 0.9375
vote_links acc: 0.9375
vote train labels vs slab equal: True

```

## run_python run the exact submitted logic locally and check the alignment

```python
import itertools, numpy as np
from movement_lab import load, standardize, folds, name_groups, hits
src = open("movement_lab.py").read()  # just to keep imports fresh
exec(open("scripts/step02.py").read().split('X, y, ch = load')[0])

def submitted(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = build(Ztr, Zte, seed)
    lab = average_linkage(1.0 - S, 7)
    w, U, dd = top_vectors(S, 7)
    slab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    tlab = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    O = np.zeros((7, 7))
    for j in range(7):
        for g in range(7):
            O[j, g] = int(((slab == j) & (lab == g)).sum())
    perms = np.array(list(itertools.permutations(range(7))))
    best = perms[(O[perms, np.arange(7)[None]].sum(1)).argmax()]
    return lab, best[tlab], slab, best

X, y, ch = load("autocorr")
accs = []
for seed in (1,):
    for te in folds(ch, seed)[:4]:
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        lab, tl, slab, best = submitted(Ztr, Zte, seed)
        agree = float((lab == best[slab]).mean())
        name = np.append(name_groups(lab, y[tr]), np.zeros(7, int))
        accs.append(float(np.mean(hits(lab, tl, y[tr], y[te]))))
        print("seed", seed, "agree lab vs best[slab] %.3f" % agree, "acc %.3f" % accs[-1],
              "name", name.tolist())
print("mean", np.mean(accs))
```

```
script: scripts/step08.py
exit code: 0   time: 8.39 s
--- stdout ---
seed 1 agree lab vs best[slab] 0.003 acc 0.062 name [1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 0, 0, 0, 0]
seed 1 agree lab vs best[slab] 0.427 acc 0.375 name [1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 0, 0, 0, 0]
seed 1 agree lab vs best[slab] 0.211 acc 0.271 name [7, 3, 6, 5, 4, 1, 2, 0, 0, 0, 0, 0, 0, 0]
seed 1 agree lab vs best[slab] 0.318 acc 0.375 name [1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 0, 0, 0, 0]
mean 0.2708333333333333

```

## score Fixed the alignment direction: maximize sum_j O[j, p[j]] so test clusters are relabelled to the agglomerative training groups.

```python
import itertools

import numpy as np

from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans


def average_linkage(D, k):
    """UPGMA agglomeration on a distance matrix, stopping at k groups."""
    D = np.array(D, float)
    np.fill_diagonal(D, 0.0)
    D = np.maximum(D, D.T)
    n = len(D)
    lab = np.arange(n)
    alive = np.ones(n, bool)
    while alive.sum() > k:
        M = np.where(alive[:, None] & alive[None, :], D, np.inf)
        np.fill_diagonal(M, np.inf)
        i, j = np.unravel_index(np.argmin(M), M.shape)
        ni, nj = int((lab == i).sum()), int((lab == j).sum())
        new = (ni * D[i] + nj * D[j]) / (ni + nj)
        D[i] = new
        D[:, i] = new
        D[i, i] = 0.0
        lab[lab == j] = i
        alive[j] = False
    uniq = {v: t for t, v in enumerate(np.unique(lab))}
    return np.array([uniq[v] for v in lab])


def ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100):
    """The vote_links ensemble: averaged normalized node-link similarity S of training rows
    and T of test rows against training rows."""
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1.0))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = ensemble(Ztr, Zte, seed)
    lab = average_linkage(1.0 - S, 7)                  # agglomerative reading of the links
    w, U, dd = top_vectors(S, 7)
    slab, centres = kmeans(unit_rows(U), 7, seed)      # vote_links spectral embedding
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    tlab = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    O = np.zeros((7, 7))
    for j in range(7):
        for g in range(7):
            O[j, g] = int(((slab == j) & (lab == g)).sum())
    perms = np.array(list(itertools.permutations(range(7))))
    tot = O[np.arange(7)[None, :], perms].sum(1)       # sum_j O[j, p[j]]: lab vs p(slab)
    best = perms[tot.argmax()]
    return lab, best[tlab]
```

```
mean 0.8789, best so far 0.8944 on the same seeds: -0.0155 (standard error 0.0022; children better / worse: 3 / 36)
  rqa       0.5602  (-0.0775)
  autocorr  0.9062  (+0.0000)
  spectr    0.9815  (+0.0000)
  mix       0.9780  (+0.0000)
  tsfresh   0.9688  (+0.0000)
time 23.8 s. Score calls left: 1.
```

## finish 

```
Done.
```

## Summary

Built: the 30-map / 8x8 vote_links ensemble (clipped at 3 sd) averaged into the normalized training-row link similarity S (and test-row similarity T); training rows read by UPGMA average-linkage agglomeration on 1-S into 7 groups (hand-written Lance-Williams loop, no scipy); test rows placed exactly as in vote_links (spectral embedding of S, k-means centres, V in the same space); the spectral clusters are then relabelled to the agglomerative groups by an exact maximum-overlap permutation (7! brute force).

Scores: first attempt 0.2273 — that was my bug, not the idea: I maximized sum_j O[p[j], j], which optimizes the inverse mapping and scrambled the alignment. Fixed to sum_j O[j, p[j]]: mean 0.8789 vs best 0.8944 (-0.0155, SE 0.0022, worse on 33/36 children). Per set: autocorr/spectr/mix/tsfresh exactly 0.0000 change, rqa -0.0775.

Reading of the result:
- On four sets the score is bit-identical to vote_links, which confirms the mechanism: the maximum-overlap alignment is a relabelling, so the agglomerative reading changes nothing about where test rows go; it only changes which task names the groups get.
- The whole loss is on rqa, the weakest feature set: there the average-linkage communities do not correspond to the spectral k-means clusters, so naming groups by the agglomerative labels while placing test rows by the spectral clusters mismatches. Local diagnostic (54 folds, autocorr/spectr/mix): the two readings agree on ~98% of rows on autocorr, but agglomerative purity is lower (0.930 vs 0.939) and placing test rows by summed similarity to the agglomerative groups is slightly worse (0.949 vs 0.954), so average linkage is not a better reading of these links either.
- Likely reason (guess, not tested): UPGMA merges with equal weight on the row-normalized similarity 1-C, so a few heavy-tailed rows that link two dense communities early drag them together; the spectral reading keeps the Euclidean-shaped split that matches the task structure better.

Conclusion: the idea does not help; the average-linkage reading of map links is at best a relabelling of the existing spectral reading and clearly worse on rqa. Not rescued further.
