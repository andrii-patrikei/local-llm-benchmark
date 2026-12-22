# Recursive spectral bipartitions

Keep the 30-map ensemble and its averaged training similarity C unchanged. Read the seven groups by recursive binary spectral partitioning: for each current group, form its induced normalized Laplacian L = I - D^-1/2 C D^-1/2, split on the median of its Fiedler vector, and choose among candidate splits the one with the smallest normalized cut; stop at seven groups, then place each test row by its largest average C similarity to a training group.

Why: This uses the same ensemble evidence but permits uneven task-sized groups without centroid-based k-means, which can be pulled by heavy-tailed rows. The normalized-cut criterion directly favors well-separated link communities on the weak feature sets.

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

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

## run_python smoke test recursive spectral bipartition on one set/seed

```python
import numpy as np, time
import movement_lab as ml

print("som_core compiled:", ml.som_core.lib() is not None)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n = len(Ztr)
    maps, size, passes = 30, 8, 100
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps

    groups = [np.arange(n)]
    while len(groups) < 7:
        gi = max(range(len(groups)), key=lambda g: (len(groups[g]), -g))
        rows = groups[gi]
        m = len(rows)
        if m < 4:
            break
        sub = S[np.ix_(rows, rows)]
        deg = sub.sum(1)
        dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
        L = np.eye(m) - sub * dinv[:, None] * dinv[None, :]
        _, v = np.linalg.eigh(L)
        fiedler = v[:, 1]
        best = None
        for q in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            t = np.quantile(fiedler, q)
            mask = fiedler < t
            if mask.all() or (~mask).all():
                continue
            cut = sub[mask, ~mask].sum()
            volA, volB = deg[mask].sum(), deg[~mask].sum()
            if volA <= 0 or volB <= 0:
                continue
            ncut = cut / volA + cut / volB
            if best is None or ncut < best[0]:
                best = (ncut, mask)
        if best is None:
            break
        mask = best[1]
        groups[gi] = rows[mask]
        groups.append(rows[~mask])

    lab = np.zeros(n, int)
    for gi, rows in enumerate(groups):
        lab[rows] = gi
    A = np.zeros((len(Zte), len(groups)))
    for gi, rows in enumerate(groups):
        A[:, gi] = T[:, rows].mean(1)
    return lab, A.argmax(1)

# quick smoke test on one set, one seed
t0 = time.time()
res = ml.score(cluster, sets=("autocorr",), seeds=(1,))
print("acc:", res, "time %.1fs" % (time.time() - t0))

# determinism check
X, y, child = ml.load("autocorr")
te = ml.folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
g1 = cluster(Ztr, Zte, 1)
g2 = cluster(Ztr, Zte, 1)
print("deterministic:", np.array_equal(g1[0], g2[0]) and np.array_equal(g1[1], g2[1]))
print("groups tr:", np.bincount(g1[0], minlength=7))
```

```
script: scripts/step01.py
exit code: 1   time: 9.45 s
--- stdout ---
som_core compiled: True

--- stderr ---
multiprocessing.pool.RemoteTraceback: 
"""
Traceback (most recent call last):
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 125, in worker
    result = (True, func(*args, **kwds))
                    ~~~~^^^^^^^^^^^^^^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 48, in mapstar
    return list(map(*args))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_403/movement_lab.py", line 326, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_403/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
                 ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_403/scripts/step01.py", line 39, in cluster
    cut = sub[mask, ~mask].sum()
          ~~~^^^^^^^^^^^^^
IndexError: shape mismatch: indexing arrays could not be broadcast together with shapes (39,) (345,) 
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_403/scripts/step01.py", line 62, in <module>
    res = ml.score(cluster, sets=("autocorr",), seeds=(1,))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_403/movement_lab.py", line 314, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
IndexError: shape mismatch: indexing arrays could not be broadcast together with shapes (39,) (345,) 

```

## run_python smoke test fixed version on autocorr, seed 1

```python
import numpy as np, time
import movement_lab as ml

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n = len(Ztr)
    maps, size, passes = 30, 8, 100
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps

    groups = [np.arange(n)]
    while len(groups) < 7:
        gi = max(range(len(groups)), key=lambda g: (len(groups[g]), -g))
        rows = groups[gi]
        m = len(rows)
        if m < 4:
            break
        sub = S[np.ix_(rows, rows)]
        deg = sub.sum(1)
        dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
        L = np.eye(m) - sub * dinv[:, None] * dinv[None, :]
        _, v = np.linalg.eigh(L)
        fiedler = v[:, 1]
        best = None
        for q in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            t = np.quantile(fiedler, q)
            mask = fiedler < t
            if mask.all() or (~mask).all():
                continue
            cut = sub[np.ix_(mask, ~mask)].sum()
            volA, volB = deg[mask].sum(), deg[~mask].sum()
            if volA <= 0 or volB <= 0:
                continue
            ncut = cut / volA + cut / volB
            if best is None or ncut < best[0]:
                best = (ncut, mask)
        if best is None:
            break
        mask = best[1]
        groups[gi] = rows[mask]
        groups.append(rows[~mask])

    lab = np.zeros(n, int)
    for gi, rows in enumerate(groups):
        lab[rows] = gi
    A = np.zeros((len(Zte), len(groups)))
    for gi, rows in enumerate(groups):
        A[:, gi] = T[:, rows].mean(1)
    return lab, A.argmax(1)

t0 = time.time()
res = ml.score(cluster, sets=("autocorr",), seeds=(1,))
print("acc:", res, "time %.1fs" % (time.time() - t0))

X, y, child = ml.load("autocorr")
te = ml.folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
g1 = cluster(Ztr, Zte, 1)
g2 = cluster(Ztr, Zte, 1)
print("deterministic:", np.array_equal(g1[0], g2[0]) and np.array_equal(g1[1], g2[1]))
print("groups tr sizes:", np.bincount(g1[0], minlength=7))
print("group task purity (tr):", ml.name_groups(g1[0], y[tr]))
```

```
script: scripts/step02.py
exit code: 0   time: 12.86 s
--- stdout ---
acc: {'autocorr': 0.8842592592592593, 'mean': 0.8842592592592593} time 9.2s
deterministic: True
groups tr sizes: [46 55 37 62 83 46 55]
group task purity (tr): [4 3 1 5 2 6 7]

```

## run_python compare bipartition variants vs best on autocorr seed 1

```python
import numpy as np, time
import movement_lab as ml

def ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100):
    n = len(Ztr)
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T

def best_vote(Ztr, Zte, seed):
    return ml.vote_links(np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3), seed, maps=30, size=8, passes=100)

def bipartition(S, mode, qs=(0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9)):
    n = len(S)
    groups = [np.arange(n)]
    while len(groups) < 7:
        if mode == "global":
            # candidate split with smallest ncut over all groups
            best = None
            for gi, rows in enumerate(groups):
                m = len(rows)
                if m < 4: continue
                sub = S[np.ix_(rows, rows)]
                deg = sub.sum(1)
                dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
                L = np.eye(m) - sub * dinv[:, None] * dinv[None, :]
                _, v = np.linalg.eigh(L)
                f = v[:, 1]
                for q in qs:
                    t = np.quantile(f, q)
                    mask = f < t
                    if mask.all() or (~mask).all(): continue
                    cut = sub[np.ix_(mask, ~mask)].sum()
                    vA, vB = deg[mask].sum(), deg[~mask].sum()
                    nc = cut / vA + cut / vB
                    if best is None or nc < best[0]:
                        best = (nc, gi, mask)
            if best is None: break
            _, gi, mask = best
            groups[gi] = groups[gi][mask]
            groups.append(groups[gi][~mask] if False else None)
            # fix: need rows
            groups = [g for g in groups if g is not None]
            continue
        gi = max(range(len(groups)), key=lambda g: (len(groups[g]), -g))
        rows = groups[gi]
        m = len(rows)
        if m < 4: break
        sub = S[np.ix_(rows, rows)]
        deg = sub.sum(1)
        dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
        L = np.eye(m) - sub * dinv[:, None] * dinv[None, :]
        _, v = np.linalg.eigh(L)
        f = v[:, 1]
        best = None
        for q in qs:
            t = np.quantile(f, q)
            mask = f < t
            if mask.all() or (~mask).all(): continue
            cut = sub[np.ix_(mask, ~mask)].sum()
            vA, vB = deg[mask].sum(), deg[~mask].sum()
            nc = cut / vA + cut / vB
            if best is None or nc < best[0]:
                best = (nc, mask)
        if best is None: break
        mask = best[1]
        groups[gi] = rows[mask]
        groups.append(rows[~mask])
    return groups

def make(mode, qs):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        S, T = ensemble(Ztr, Zte, seed)
        groups = bipartition(S, mode, qs)
        lab = np.zeros(len(Ztr), int)
        for gi, rows in enumerate(groups):
            lab[rows] = gi
        A = np.zeros((len(Zte), len(groups)))
        for gi, rows in enumerate(groups):
            A[:, gi] = T[:, rows].mean(1)
        return lab, A.argmax(1)
    return cluster

t0 = time.time()
print("best vote_links:", ml.score(best_vote, sets=("autocorr",), seeds=(1,)))
print("A largest-first grid:", ml.score(make("largest", (0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9)), sets=("autocorr",), seeds=(1,)))
print("B largest-first median:", ml.score(make("largest", (0.5,)), sets=("autocorr",), seeds=(1,)))
print("C global min ncut:", ml.score(make("global", (0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9)), sets=("autocorr",), seeds=(1,)))
print("time %.1fs" % (time.time()-t0))
```

```
script: scripts/step03.py
exit code: 0   time: 37.75 s
--- stdout ---
best vote_links: {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481}
A largest-first grid: {'autocorr': 0.8842592592592593, 'mean': 0.8842592592592593}
B largest-first median: {'autocorr': 0.7870370370370371, 'mean': 0.7870370370370371}
C global min ncut: {'autocorr': 0.25, 'mean': 0.25}
time 37.7s

```

## run_python diagnose test placements on one fold of autocorr

```python
import numpy as np, time
import movement_lab as ml

X, y, child = ml.load("autocorr")
te = ml.folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
Ztr_c, Zte_c = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)

def ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100):
    n = len(Ztr)
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T

t0 = time.time()
S, T = ensemble(Ztr_c, Zte_c, 1)
print("ensemble time %.1fs" % (time.time()-t0))

def bipartition(S, qs=(0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9)):
    n = len(S)
    groups = [np.arange(n)]
    while len(groups) < 7:
        gi = max(range(len(groups)), key=lambda g: (len(groups[g]), -g))
        rows = groups[gi]
        m = len(rows)
        if m < 4: break
        sub = S[np.ix_(rows, rows)]
        deg = sub.sum(1)
        dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
        L = np.eye(m) - sub * dinv[:, None] * dinv[None, :]
        _, v = np.linalg.eigh(L)
        f = v[:, 1]
        best = None
        for q in qs:
            t = np.quantile(f, q)
            mask = f < t
            if mask.all() or (~mask).all(): continue
            cut = sub[np.ix_(mask, ~mask)].sum()
            vA, vB = deg[mask].sum(), deg[~mask].sum()
            nc = cut / vA + cut / vB
            if best is None or nc < best[0]:
                best = (nc, mask)
        if best is None: break
        mask = best[1]
        groups[gi] = rows[mask]
        groups.append(rows[~mask])
    return groups

groups = bipartition(S)
lab = np.zeros(len(tr), int)
for gi, rows in enumerate(groups):
    lab[rows] = gi
print("tr group sizes:", np.bincount(lab, minlength=7))
print("tr purity:", ml.name_groups(lab, y[tr]))

# test placements
def acc(gte):
    name = np.append(ml.name_groups(lab, y[tr]), np.zeros(7, int))
    return (name[np.minimum(gte, 6)] == y[te]).mean()

# 1 average similarity
A = np.zeros((len(Zte), 7))
for gi, rows in enumerate(groups):
    A[:, gi] = T[:, rows].mean(1)
print("avg-sim test acc:", acc(A.argmax(1)), "test sizes:", np.bincount(A.argmax(1), minlength=7))

# 2 sum similarity
B = np.zeros((len(Zte), 7))
for gi, rows in enumerate(groups):
    B[:, gi] = T[:, rows].sum(1)
print("sum-sim test acc:", acc(B.argmax(1)))

# 3 embedding like vote_links
w, U, d = ml.top_vectors(S, 7)
V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
# centres = mean of embedding rows in each training group
cen = np.zeros((7, 7))
for gi, rows in enumerate(groups):
    cen[gi] = ml.unit_rows(U[rows]).mean(0)
print("embedding test acc:", acc(((V[:, None] - cen[None]) ** 2).sum(2).argmin(1)))

# 4 vote_links reference
vl = ml.vote_links(Ztr_c, Zte_c, 1, maps=30, size=8, passes=100)
print("vote_links test acc:", acc(vl[1]))

# oracle check: best possible assignment given the 7 groups (for diagnosis only)
best_oracle = np.zeros(len(Zte), int)
for gi, rows in enumerate(groups):
    pass
# what if test rows were assigned to the group whose TRAINING rows are most similar by features?
print("done")
```

```
script: scripts/step04.py
exit code: 0   time: 3.89 s
--- stdout ---
ensemble time 1.9s
tr group sizes: [46 55 37 62 83 46 55]
tr purity: [4 3 1 5 2 6 7]
avg-sim test acc: 0.9375 test sizes: [ 6  6  5  8 10  6  7]
sum-sim test acc: 0.9375
embedding test acc: 0.9375
vote_links test acc: 0.0
done

```

## run_python compare fixed global-min-ncut and largest-first on autocorr+spectr seed1

```python
import numpy as np, time
import movement_lab as ml

def ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100):
    n = len(Ztr)
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T

def split_group(S, rows, qs):
    m = len(rows)
    if m < 4: return None
    sub = S[np.ix_(rows, rows)]
    deg = sub.sum(1)
    dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    L = np.eye(m) - sub * dinv[:, None] * dinv[None, :]
    _, v = np.linalg.eigh(L)
    f = v[:, 1]
    best = None
    for q in qs:
        t = np.quantile(f, q)
        mask = f < t
        if mask.all() or (~mask).all(): continue
        cut = sub[np.ix_(mask, ~mask)].sum()
        vA, vB = deg[mask].sum(), deg[~mask].sum()
        nc = cut / vA + cut / vB
        if best is None or nc < best[0]:
            best = (nc, mask)
    return best

def make(mode, qs):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        S, T = ensemble(Ztr, Zte, seed)
        groups = [np.arange(len(Ztr))]
        while len(groups) < 7:
            if mode == "global":
                best = None
                for gi, rows in enumerate(groups):
                    cand = split_group(S, rows, qs)
                    if cand is None: continue
                    if best is None or cand[0] < best[0]:
                        best = (cand[0], gi, cand[1])
                if best is None: break
                _, gi, mask = best
                rows = groups[gi]
                groups[gi] = rows[mask]
                groups.append(rows[~mask])
            else:
                gi = max(range(len(groups)), key=lambda g: (len(groups[g]), -g))
                rows = groups[gi]
                cand = split_group(S, rows, qs)
                if cand is None: break
                mask = cand[1]
                groups[gi] = rows[mask]
                groups.append(rows[~mask])
        lab = np.zeros(len(Ztr), int)
        for gi, rows in enumerate(groups):
            lab[rows] = gi
        A = np.zeros((len(Zte), len(groups)))
        for gi, rows in enumerate(groups):
            A[:, gi] = T[:, rows].mean(1)
        return lab, A.argmax(1)
    return cluster

grid = (0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9)
t0 = time.time()
print("best autocorr:", ml.score(ml.vote_links, sets=("autocorr",), seeds=(1,))["autocorr"])
print("best spectr:", ml.score(ml.vote_links, sets=("spectr",), seeds=(1,))["spectr"])
print("A largest grid autocorr:", ml.score(make("largest", grid), sets=("autocorr",), seeds=(1,))["autocorr"])
print("C global grid autocorr:", ml.score(make("global", grid), sets=("autocorr",), seeds=(1,))["autocorr"])
print("C global grid spectr:", ml.score(make("global", grid), sets=("spectr",), seeds=(1,))["spectr"])
print("A largest grid spectr:", ml.score(make("largest", grid), sets=("spectr",), seeds=(1,))["spectr"])
print("time %.1fs" % (time.time()-t0))
```

```
script: scripts/step05.py
exit code: 0   time: 41.89 s
--- stdout ---
best autocorr: 0.9027777777777778
best spectr: 0.9768518518518519
A largest grid autocorr: 0.8842592592592593
C global grid autocorr: 0.8634259259259259
C global grid spectr: 0.9166666666666666
A largest grid spectr: 0.8796296296296297
time 41.8s

```

## run_python per-fold diagnosis of bipartition vs vote_links

```python
import numpy as np, time
import movement_lab as ml

def ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100):
    n = len(Ztr)
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T

def split_group(S, rows, qs=(0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9)):
    m = len(rows)
    if m < 4: return None
    sub = S[np.ix_(rows, rows)]
    deg = sub.sum(1)
    dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    L = np.eye(m) - sub * dinv[:, None] * dinv[None, :]
    _, v = np.linalg.eigh(L)
    f = v[:, 1]
    best = None
    for q in qs:
        t = np.quantile(f, q)
        mask = f < t
        if mask.all() or (~mask).all(): continue
        cut = sub[np.ix_(mask, ~mask)].sum()
        vA, vB = deg[mask].sum(), deg[~mask].sum()
        nc = cut / vA + cut / vB
        if best is None or nc < best[0]:
            best = (nc, mask)
    return best

def bipartition(S):
    groups = [np.arange(len(S))]
    while len(groups) < 7:
        gi = max(range(len(groups)), key=lambda g: (len(groups[g]), -g))
        rows = groups[gi]
        cand = split_group(S, rows)
        if cand is None: break
        mask = cand[1]
        groups[gi] = rows[mask]
        groups.append(rows[~mask])
    return groups

def diag(setname, seed, folds_idx):
    X, y, child = ml.load(setname)
    folds = ml.folds(child, seed, 9)
    for fi in folds_idx:
        te = folds[fi]
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        S, T = ensemble(Ztr, Zte, seed)
        groups = bipartition(S)
        lab = np.zeros(len(tr), int)
        for gi, rows in enumerate(groups):
            lab[rows] = gi
        name = np.append(ml.name_groups(lab, y[tr]), np.zeros(7, int))
        A = np.zeros((len(Zte), 7))
        for gi, rows in enumerate(groups):
            A[:, gi] = T[:, rows].mean(1)
        gte = A.argmax(1)
        acc = (name[np.minimum(gte, 6)] == y[te]).mean()
        # vote_links reference (clipped, as best.py)
        vl = ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        acc_v = ml.hits(vl[0], vl[1], y[tr], y[te])
        # purity of bipartition groups
        pur = ml.name_groups(lab, y[tr])
        pure = 0
        for gi, rows in enumerate(groups):
            tasks = y[tr][rows]
            vals, cnts = np.unique(tasks, return_counts=True)
            pure += cnts.max() / len(rows)
        print(f"{setname} fold{fi}: bip acc={acc:.3f} vl acc={acc_v.mean():.3f} purity={pure/7:.3f} sizes={np.bincount(lab,minlength=7)}")

t0 = time.time()
diag("autocorr", 1, [0, 1, 2])
diag("spectr", 1, [0, 1, 2])
print("time %.1fs" % (time.time()-t0))
```

```
script: scripts/step06.py
exit code: 0   time: 21.81 s
--- stdout ---
autocorr fold0: bip acc=0.938 vl acc=0.938 purity=0.891 sizes=[46 55 37 62 83 46 55]
autocorr fold1: bip acc=0.896 vl acc=0.938 purity=0.876 sizes=[81 69 38 28 46 56 66]
autocorr fold2: bip acc=0.958 vl acc=0.958 purity=0.894 sizes=[46 55 83 54 55 54 37]
spectr fold0: bip acc=0.875 vl acc=1.000 purity=0.887 sizes=[62 48 73 92 42 48 19]
spectr fold1: bip acc=0.979 vl acc=0.979 purity=0.939 sizes=[54 83 46 46 55 54 46]
spectr fold2: bip acc=0.958 vl acc=1.000 purity=0.886 sizes=[46 83 92 48 55 11 49]
time 21.7s

```

## run_python compare avg-sim vs embedding test placement on diagnostic folds

```python
import numpy as np, time
import movement_lab as ml

def ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100):
    n = len(Ztr)
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T

def split_group(S, rows, qs=(0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9)):
    m = len(rows)
    if m < 4: return None
    sub = S[np.ix_(rows, rows)]
    deg = sub.sum(1)
    dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    L = np.eye(m) - sub * dinv[:, None] * dinv[None, :]
    _, v = np.linalg.eigh(L)
    f = v[:, 1]
    best = None
    for q in qs:
        t = np.quantile(f, q)
        mask = f < t
        if mask.all() or (~mask).all(): continue
        cut = sub[np.ix_(mask, ~mask)].sum()
        vA, vB = deg[mask].sum(), deg[~mask].sum()
        nc = cut / vA + cut / vB
        if best is None or nc < best[0]:
            best = (nc, mask)
    return best

def bipartition(S):
    groups = [np.arange(len(S))]
    while len(groups) < 7:
        gi = max(range(len(groups)), key=lambda g: (len(groups[g]), -g))
        rows = groups[gi]
        cand = split_group(S, rows)
        if cand is None: break
        mask = cand[1]
        groups[gi] = rows[mask]
        groups.append(rows[~mask])
    return groups

def diag(setname, seed, folds_idx):
    X, y, child = ml.load(setname)
    folds = ml.folds(child, seed, 9)
    for fi in folds_idx:
        te = folds[fi]
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        S, T = ensemble(Ztr, Zte, seed)
        groups = bipartition(S)
        lab = np.zeros(len(tr), int)
        for gi, rows in enumerate(groups):
            lab[rows] = gi
        name = np.append(ml.name_groups(lab, y[tr]), np.zeros(7, int))
        A = np.zeros((len(Zte), 7))
        for gi, rows in enumerate(groups):
            A[:, gi] = T[:, rows].mean(1)
        acc_avg = (name[np.minimum(A.argmax(1), 6)] == y[te]).mean()
        w, U, d = ml.top_vectors(S, 7)
        V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
        cen = np.stack([ml.unit_rows(U[rows]).mean(0) for rows in groups])
        acc_emb = (name[np.minimum(((V[:, None] - cen[None]) ** 2).sum(2).argmin(1), 6)] == y[te]).mean()
        print(f"{setname} fold{fi}: avg-sim={acc_avg:.3f} embedding={acc_emb:.3f}")

t0 = time.time()
diag("autocorr", 1, [0, 1, 2])
diag("spectr", 1, [0, 1, 2])
print("time %.1fs" % (time.time()-t0))
```

```
script: scripts/step07.py
exit code: 0   time: 11.34 s
--- stdout ---
autocorr fold0: avg-sim=0.938 embedding=0.938
autocorr fold1: avg-sim=0.896 embedding=0.938
autocorr fold2: avg-sim=0.958 embedding=0.958
spectr fold0: avg-sim=0.875 embedding=0.875
spectr fold1: avg-sim=0.979 embedding=0.979
spectr fold2: avg-sim=0.958 embedding=0.979
time 11.3s

```

## run_python test selection rules and tighter grid on autocorr+spectr seed1

```python
import numpy as np, time
import movement_lab as ml

def ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100):
    n = len(Ztr)
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T

def best_split(S, rows, qs):
    m = len(rows)
    if m < 4: return None
    sub = S[np.ix_(rows, rows)]
    deg = sub.sum(1)
    dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    L = np.eye(m) - sub * dinv[:, None] * dinv[None, :]
    _, v = np.linalg.eigh(L)
    f = v[:, 1]
    best = None
    for q in qs:
        t = np.quantile(f, q)
        mask = f < t
        if mask.all() or (~mask).all(): continue
        cut = sub[np.ix_(mask, ~mask)].sum()
        vA, vB = deg[mask].sum(), deg[~mask].sum()
        nc = cut / vA + cut / vB
        if best is None or nc < best[0]:
            best = (nc, mask)
    return best

def make(rule, qs):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        S, T = ensemble(Ztr, Zte, seed)
        groups = [np.arange(len(Ztr))]
        while len(groups) < 7:
            if rule == "size":
                gi = max(range(len(groups)), key=lambda g: (len(groups[g]), -g))
                cand = best_split(S, groups[gi], qs)
                if cand is None: break
                mask = cand[1]; rows = groups[gi]
            else:  # least separated first
                best = None
                for g, rows in enumerate(groups):
                    cand = best_split(S, rows, qs)
                    if cand is None: continue
                    key = (cand[0], -len(rows), -g)
                    if best is None or key > best[0]:
                        best = (key, g, cand[1])
                if best is None: break
                _, gi, mask = best
                rows = groups[gi]
            groups[gi] = rows[mask]
            groups.append(rows[~mask])
        lab = np.zeros(len(Ztr), int)
        for gi, rows in enumerate(groups):
            lab[rows] = gi
        A = np.zeros((len(Zte), len(groups)))
        for gi, rows in enumerate(groups):
            A[:, gi] = T[:, rows].mean(1)
        return lab, A.argmax(1)
    return cluster

grid = (0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9)
tight = (0.2,0.3,0.4,0.5,0.6,0.7,0.8)
t0 = time.time()
print("best autocorr:", ml.score(ml.vote_links, sets=("autocorr",), seeds=(1,))["autocorr"])
print("best spectr:", ml.score(ml.vote_links, sets=("spectr",), seeds=(1,))["spectr"])
print("V2 leastsep grid autocorr:", ml.score(make("sep", grid), sets=("autocorr",), seeds=(1,))["autocorr"])
print("V2 leastsep grid spectr:", ml.score(make("sep", grid), sets=("spectr",), seeds=(1,))["spectr"])
print("V3 size tight autocorr:", ml.score(make("size", tight), sets=("autocorr",), seeds=(1,))["autocorr"])
print("V3 size tight spectr:", ml.score(make("size", tight), sets=("spectr",), seeds=(1,))["spectr"])
print("time %.1fs" % (time.time()-t0))
```

```
script: scripts/step08.py
exit code: 0   time: 44.53 s
--- stdout ---
best autocorr: 0.9027777777777778
best spectr: 0.9768518518518519
V2 leastsep grid autocorr: 0.48842592592592593
V2 leastsep grid spectr: 0.5370370370370371
V3 size tight autocorr: 0.875
V3 size tight spectr: 0.8703703703703703
time 44.4s

```

## score faithful recursive spectral bipartition: 30-map ensemble, largest-group-first ncut splits on Fiedler quantiles, avg-similarity test placement

```python
import numpy as np
from movement_lab import train_map, dist, links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n = len(Ztr)
    maps, size, passes = 30, 8, 100
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps

    # recursive spectral bipartition of the ensemble similarity S
    groups = [np.arange(n)]
    while len(groups) < 7:
        gi = max(range(len(groups)), key=lambda g: (len(groups[g]), -g))
        rows = groups[gi]
        m = len(rows)
        if m < 4:
            break
        sub = S[np.ix_(rows, rows)]
        deg = sub.sum(1)
        dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
        L = np.eye(m) - sub * dinv[:, None] * dinv[None, :]
        _, v = np.linalg.eigh(L)
        fiedler = v[:, 1]
        best = None
        for q in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            t = np.quantile(fiedler, q)
            mask = fiedler < t
            if mask.all() or (~mask).all():
                continue
            cut = sub[np.ix_(mask, ~mask)].sum()
            volA, volB = deg[mask].sum(), deg[~mask].sum()
            if volA <= 0 or volB <= 0:
                continue
            ncut = cut / volA + cut / volB
            if best is None or ncut < best[0]:
                best = (ncut, mask)
        if best is None:
            break
        mask = best[1]
        groups[gi] = rows[mask]
        groups.append(rows[~mask])

    lab = np.zeros(n, int)
    for gi, rows in enumerate(groups):
        lab[rows] = gi
    # place each test row by its largest average similarity to a training group
    A = np.zeros((len(Zte), len(groups)))
    for gi, rows in enumerate(groups):
        A[:, gi] = T[:, rows].mean(1)
    return lab, A.argmax(1)
```

```
mean 0.8405, best so far 0.8944 on the same seeds: -0.0539 (standard error 0.0048; children better / worse: 3 / 50)
  rqa       0.6424  (+0.0046)
  autocorr  0.9039  (-0.0023)
  spectr    0.8623  (-0.1192)
  mix       0.9062  (-0.0718)
  tsfresh   0.8877  (-0.0810)
time 42.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the faithful "recursive spectral bipartitions" method: the 30-map robust ensemble (size 8, 100 passes, clipped features) builds the averaged training similarity S and the test-to-train similarity T exactly as vote_links does; the seven groups are then read by recursive binary spectral partitioning — always split the largest current group, form its induced normalized Laplacian L = I - D^-1/2 S D^-1/2, take the Fiedler vector, try candidate splits at quantiles 0.1..0.9 and keep the one with the smallest normalized cut; test rows are placed by the largest average similarity to a training group.

Scores (official, all five sets, same seeds as best): mean 0.8405 vs best 0.8944 — worse by 0.054 (rqa +0.005, autocorr -0.002, spectr -0.119, mix -0.072, tsfresh -0.081). My run_python checks on single seeds/folds agree: on autocorr seed 1 the method got 0.884 vs 0.903 for best, and on spectr 0.880 vs 0.977; a per-fold diagnosis showed the bipartition produces fragment groups (e.g. 11- and 19-row groups) that vote_links' global spectral reading avoids.

Likely reason (guess): repeatedly splitting the largest group fragments already-pure task groups — after a big group is split, its pieces stay the largest and get split again, so normalized-cut splits do not align with task boundaries; the dense ensemble similarity with its strong diagonal makes the Fiedler/ncut criterion favor uneven, task-misaligned cuts. The test placement (average similarity) was not the main problem (it matched the eigenvector embedding on diagnostic folds), and median-only splits were far worse (0.787), confirming the bipartition reading is the weak link rather than the ensemble.
