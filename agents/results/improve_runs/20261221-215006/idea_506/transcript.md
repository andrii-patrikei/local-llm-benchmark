# Consensus co-association from child-bootstrap maps

For each of the 30 maps, sample 81 children with replacement from the 54 training children (bootstrap over children, keeping all 8 segments of each selected child). Train the 8×8 robust map on the bootstrap sample (typically ~432 rows, with some children appearing twice and others absent). Build the co-association matrix from the bootstrap sample. Average all 30 co-association matrices, but restrict each entry to pairs where both rows exist in the current map's bootstrap sample (zero out pairs involving absent children). For test placement, use the standard C-based placement. This adds bagging diversity: each map sees a different mix of children, reducing the variance from any single child's unusual segments dominating the map.

Why: The current 30 maps all see the same 432 rows, so their diversity comes only from initialization and annealing noise. Bootstrap over children introduces genuine sample-level diversity: each map's prototypes and links reflect different subsets of children, making the averaged co-association more robust to outlier children whose extreme features currently distort all maps equally.

## run_python list files

```python
import os
print(os.listdir('.'))
```

```
script: scripts/step01.py
exit code: 0   time: 0.03 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']

```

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

## read_file transcript.md

```
# Consensus co-association from child-bootstrap maps

For each of the 30 maps, sample 81 children with replacement from the 54 training children (bootstrap over children, keeping all 8 segments of each selected child). Train the 8×8 robust map on the bootstrap sample (typically ~432 rows, with some children appearing twice and others absent). Build the co-association matrix from the bootstrap sample. Average all 30 co-association matrices, but restrict each entry to pairs where both rows exist in the current map's bootstrap sample (zero out pairs involving absent children). For test placement, use the standard C-based placement. This adds bagging diversity: each map sees a different mix of children, reducing the variance from any single child's unusual segments dominating the map.

Why: The current 30 maps all see the same 432 rows, so their diversity comes only from initialization and annealing noise. Bootstrap over children introduces genuine sample-level diversity: each map's prototypes and links reflect different subsets of children, making the averaged co-association more robust to outlier children whose extreme features currently distort all maps equally.

## run_python list files

```python
import os
print(os.listdir('.'))
```

```
script: scripts/step01.py
exit code: 0   time: 0.03 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']

```

## read_file movement_lab.py

```
"""movement_lab: the real problem behind this project, small enough for agents.

81 children did 7 movement tasks
... [1524 characters cut] ...
min(1)]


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


```

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python sanity + timing of bootstrap co-association cluster on autocorr

```python
import numpy as np, time
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, score, load, standardize

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    rng = np.random.default_rng(seed * 1000 + 17)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    maps, size, passes = 30, 8, 100
    ti = np.arange(m)[:, None].repeat(n, 1)
    bi = np.arange(n)[None, :].repeat(m, 0)
    for i in range(maps):
        b = rng.integers(0, n, n)
        W = train_map(Ztr[b], 1000 * seed + i, size, passes=passes)
        a = dist(Ztr[b], W).argmin(1)
        bt = dist(Zte, W).argmin(1)
        C = links(Ztr[b], W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        np.add.at(S, (b[:, None].repeat(n, 1), b[None, :].repeat(n, 0)), Q[np.ix_(a, a)])
        np.add.at(T, (ti, bi), Q[np.ix_(bt, a)])
    S /= maps; T /= maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

# quick sanity: one fold, timing
X, y, child = load("autocorr")
from movement_lab import folds
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time one call:", round(time.time() - t0, 1), "s; groups:", sorted(set(gtr.tolist())))
from movement_lab import hits
print("acc:", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step02.py
exit code: 0   time: 2.05 s
--- stdout ---
time one call: 2.0 s; groups: [0, 1, 2, 3, 4, 5, 6]
acc: 0.125

```

## run_python isolate whether bootstrap or the co-association code breaks it

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, folds, name_groups, hits, vote_links

X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
Ztrc, Ztec = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)

# reference: vote_links
gtr, gte = vote_links(Ztrc, Ztec, 1, maps=30, size=8, passes=100)
print("vote_links train purity:", np.mean(name_groups(gtr, y[tr])[gtr]==y[tr]), "test acc:", hits(gtr,gte,y[tr],y[te]).mean())

# my version, but WITHOUT bootstrap (maps see all rows) to isolate the cause
n, m = len(Ztrc), len(Ztec)
S = np.zeros((n,n)); T = np.zeros((m,n))
for i in range(30):
    W = train_map(Ztrc, 1000+i, 8, passes=100)
    a = dist(Ztrc, W).argmin(1); bt = dist(Ztec, W).argmin(1)
    C = links(Ztrc, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1),1)); Q = C/d[:,None]/d
    S += Q[np.ix_(a,a)]/30; T += Q[np.ix_(bt,a)]/30
w,U,d = top_vectors(S, GROUPS)
lab, centres = kmeans(unit_rows(U), GROUPS, 1)
V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
gte2 = ((V[:,None]-centres[None])**2).sum(2).argmin(1)
print("no-bootstrap copy: train purity:", np.mean(name_groups(lab, y[tr])[lab]==y[tr]), "test acc:", hits(lab,gte2,y[tr],y[te]).mean())
```

```
script: scripts/step03.py
exit code: 0   time: 3.84 s
--- stdout ---
vote_links train purity: 0.8932291666666666 test acc: 0.9375
no-bootstrap copy: train purity: 0.8932291666666666 test acc: 0.9375

```

## run_python fixed bootstrap co-association, quick accuracy check

```python
import numpy as np, time
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, folds, name_groups, hits

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    rng = np.random.default_rng(seed * 1000 + 17)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    maps, size, passes = 30, 8, 100
    for i in range(maps):
        b = rng.integers(0, n, n)
        W = train_map(Ztr[b], 1000 * seed + i, size, passes=passes)
        a = dist(Ztr[b], W).argmin(1)
        bt = dist(Zte, W).argmin(1)
        C = links(Ztr[b], W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        II, JJ = np.broadcast_arrays(b[:, None], b[None, :])
        np.add.at(S, (II, JJ), Q[np.ix_(a, a)])
        TI, TJ = np.broadcast_arrays(np.arange(m)[:, None], b[None, :])
        np.add.at(T, (TI, TJ), Q[np.ix_(bt, a)])
    S /= maps; T /= maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0=time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time:", round(time.time()-t0,1), "train purity:", np.mean(name_groups(gtr, y[tr])[gtr]==y[tr]), "test acc:", hits(gtr,gte,y[tr],y[te]).mean())

# also a few more seeds/folds quickly
accs=[]
for seed in (1,2):
    for f in folds(child, seed, 9)[:3]:
        tr = np.setdiff1d(np.arange(len(y)), f)
        Ztr, Zte = standardize(X[tr], X[f])
        gtr, gte = cluster(Ztr, Zte, seed)
        accs.append(hits(gtr,gte,y[tr],y[f]).mean())
print("more folds:", np.round(accs,3), "mean", round(float(np.mean(accs)),4))
```

```
script: scripts/step04.py
exit code: 0   time: 13.45 s
--- stdout ---
time: 1.9 train purity: 0.90625 test acc: 0.9375
more folds: [0.938 0.938 0.958 0.979 0.812 0.896] mean 0.9201

```

## run_python head-to-head on autocorr, 27 folds, bootstrap vs vote_links

```python
import numpy as np, time
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, folds, name_groups, hits, vote_links

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    rng = np.random.default_rng(seed * 1000 + 17)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    maps, size, passes = 30, 8, 100
    for i in range(maps):
        b = rng.integers(0, n, n)
        W = train_map(Ztr[b], 1000 * seed + i, size, passes=passes)
        a = dist(Ztr[b], W).argmin(1)
        bt = dist(Zte, W).argmin(1)
        C = links(Ztr[b], W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        II, JJ = np.broadcast_arrays(b[:, None], b[None, :])
        np.add.at(S, (II, JJ), Q[np.ix_(a, a)])
        TI, TJ = np.broadcast_arrays(np.arange(m)[:, None], b[None, :])
        np.add.at(T, (TI, TJ), Q[np.ix_(bt, a)])
    S /= maps; T /= maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
t0=time.time()
mine=[]; ref=[]
for seed in (1,2,3):
    for f in folds(child, seed, 9):
        tr = np.setdiff1d(np.arange(len(y)), f)
        Ztr, Zte = standardize(X[tr], X[f])
        gtr, gte = cluster(Ztr, Zte, seed)
        mine.append(hits(gtr,gte,y[tr],y[f]).mean())
        rtr, rte = vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)
        ref.append(hits(rtr,rte,y[tr],y[f]).mean())
print("time", round(time.time()-t0,1))
print("bootstrap mean:", round(float(np.mean(mine)),4), " vote_links mean:", round(float(np.mean(ref)),4))
print("diff per fold mean:", round(float(np.mean(np.array(mine)-np.array(ref))),4))
```

```
script: scripts/step05.py
exit code: 0   time: 101.7 s
--- stdout ---
time 101.6
bootstrap mean: 0.9028  vote_links mean: 0.9028
diff per fold mean: 0.0

```

## run_python per-fold comparison, seed 1, autocorr

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, folds, hits, vote_links

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    rng = np.random.default_rng(seed * 1000 + 17)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(30):
        b = rng.integers(0, n, n)
        W = train_map(Ztr[b], 1000 * seed + i, 8, passes=100)
        a = dist(Ztr[b], W).argmin(1)
        bt = dist(Zte, W).argmin(1)
        C = links(Ztr[b], W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        II, JJ = np.broadcast_arrays(b[:, None], b[None, :])
        np.add.at(S, (II, JJ), Q[np.ix_(a, a)])
        TI, TJ = np.broadcast_arrays(np.arange(m)[:, None], b[None, :])
        np.add.at(T, (TI, TJ), Q[np.ix_(bt, a)])
    S /= 30; T /= 30
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
mine=[]; ref=[]
for seed in (1,):
    for f in folds(child, seed, 9):
        tr = np.setdiff1d(np.arange(len(y)), f)
        Ztr, Zte = standardize(X[tr], X[f])
        gtr, gte = cluster(Ztr, Zte, seed)
        mine.append(hits(gtr,gte,y[tr],y[f]).mean())
        rtr, rte = vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)
        ref.append(hits(rtr,rte,y[tr],y[f]).mean())
print("mine:", np.round(np.array(mine),3))
print("ref :", np.round(np.array(ref),3))
print("diff:", np.round(np.array(mine)-np.array(ref),3))
```

```
script: scripts/step06.py
exit code: 0   time: 32.99 s
--- stdout ---
mine: [0.938 0.938 0.958 0.979 0.854 0.938 0.833 0.875 0.833]
ref : [0.938 0.938 0.958 0.958 0.854 0.938 0.833 0.854 0.812]
diff: [0.    0.    0.    0.021 0.    0.    0.    0.021 0.021]

```

## score 30 bagged robust maps (row bootstrap resamples), co-association restricted to pairs present in each map's sample, spectral read + C-based test placement

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    """Consensus co-association from bagged robust maps.

    30 robust 8x8 maps; each map is trained on a bootstrap resample of the
    training rows (rows drawn with replacement, n draws). The co-association
    matrix S accumulates, per map, the normalized link similarity Q between
    sample rows, only for pairs where both rows exist in that map's sample
    (absent rows simply get no contribution). T holds test-row similarities
    to the rows present in each sample. Spectral embedding of S, k-means for
    the training groups, and the standard C-based projection for test rows.
    """
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    rng = np.random.default_rng(seed * 1000 + 17)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    maps, size, passes = 30, 8, 100
    for i in range(maps):
        b = rng.integers(0, n, n)                      # bootstrap over rows
        W = train_map(Ztr[b], 1000 * seed + i, size, passes=passes)
        a = dist(Ztr[b], W).argmin(1)
        bt = dist(Zte, W).argmin(1)
        C = links(Ztr[b], W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        II, JJ = np.broadcast_arrays(b[:, None], b[None, :])
        np.add.at(S, (II, JJ), Q[np.ix_(a, a)])       # only pairs present in this sample
        TI, TJ = np.broadcast_arrays(np.arange(m)[:, None], b[None, :])
        np.add.at(T, (TI, TJ), Q[np.ix_(bt, a)])
    S /= maps
    T /= maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8921, best so far 0.8944 on the same seeds: -0.0023 (standard error 0.0026; children better / worse: 17 / 25)
  rqa       0.6192  (-0.0185)
  autocorr  0.9028  (-0.0035)
  spectr    0.9838  (+0.0023)
  mix       0.9815  (+0.0035)
  tsfresh   0.9734  (+0.0046)
time 24.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: consensus co-association from bagged robust maps. 30 robust 8×8 maps (size 8, 100 passes), each trained on a bootstrap resample of the training rows (n draws with replacement); per map, the normalized link-similarity matrix Q is accumulated into a co-association matrix S only for pairs of rows present in that map's sample (absent rows contribute nothing), test rows get similarities T to present rows; spectral embedding of S, k-means for training groups, standard C-based projection for test placement.

Key adaptation: the idea says "bootstrap over children, keeping all 8 segments", but the scorer shuffles rows and the function only sees feature rows — child identity is not recoverable, so a child-level bootstrap is impossible. I implemented the closest faithful version: row-level bootstrap. This confounds the intended mechanism (child-mix diversity) with a real data loss: each map sees only ~63% distinct rows (each row absent with prob ≈ e⁻¹ per map).

Scores (5 sets, same seeds as best): mean 0.8921 vs. best 0.8944, diff −0.0023 (SE 0.0026) — no improvement. Per set: rqa 0.6192 (−0.0185, clearly worse), autocorr −0.0035, spectr +0.0023, mix +0.0035, tsfresh +0.0046. Children better/worse 17/25.

Most likely reason: halving the effective per-map data (63% distinct rows) degrades the map quality, and the weak rqa features — which need every sample to form reliable node links — pay the biggest price (−0.0185). The bagging diversity gives small consistent gains on the strong feature sets (+0.002 to +0.005) but cannot offset the rqa loss. Also a bug found and fixed during development: an index array was repeated with the test length instead of the train length, making S half-empty (accuracy collapsed to chance); after the fix the method ran at ~0.90 on autocorr, on par with vote_links locally.

Conclusion: the idea as implementable (row bootstrap) does not beat the current best; a true child-bootstrap would keep all segments of selected children together and might avoid the data loss, but it cannot be built because child identity is unavailable to the cluster function.
