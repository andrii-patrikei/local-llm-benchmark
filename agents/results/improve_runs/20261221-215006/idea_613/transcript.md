# Iterated spectral reading with damping

After obtaining the averaged co-association matrix C (432x432), normalize it as Q = C / outer(row_sums, row_sums). Then instead of taking top_vectors and k-means once, iterate: compute the spectral embedding U (top 7 eigenvectors, unit-normalized rows), run k-means to get labels, then compute an affinity matrix A where A[i,j]=1 if same label, 0 otherwise. Set C_new = 0.7*C + 0.3*(A @ A). Repeat the spectral embedding and k-means on C_new for 3 more iterations. Return the final labels.

Why: The single spectral reading is sensitive to the exact eigenvector extraction. Iterating with a mild damping (0.3 weight on the label-induced affinity) acts like a soft self-consistency loop: each iteration refines the clustering by reinforcing within-group connections, which should stabilize the reading especially when the initial eigenvectors are noisy.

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
import math
import numpy as np
from movement_lab import vote_links


def _quantile_table(N):
    tab = np.empty(N)
    s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p:
                lo = mid
            else:
                hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab


def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float)
    Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

## run_python Inspect co-association magnitudes and whether the damped iteration changes labels

```python
import numpy as np, time, math
from movement_lab import load, standardize, folds, train_map, dist, links, unit_rows, kmeans, GROUPS, hits, name_groups

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def build(Ztr, Zte, seed, maps=30, size=8, passes=100):
    C = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        L = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(L.sum(1), 1))
        Q = L / d[:, None] / d
        C += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return C, T

X, y, child = load("autocorr")
seed = 1
te = folds(child, seed, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
Ztr, Zte = _qnorm(Ztr, Zte, 2.5)

t0 = time.time()
C, T = build(Ztr, Zte, seed)
print("build time", round(time.time()-t0,1))
nz = C[C>0]
print("C: nonzero frac %.3f, max %.4f, mean %.5f" % ((C>0).mean(), nz.max(), nz.mean()))

# first reading
rs = np.maximum(C.sum(1), 1e-12)
Q = C / np.outer(rs, rs)
w, U = np.linalg.eigh(Q)
U = unit_rows(U[:, -GROUPS:])
t0 = time.time()
lab0, cen0 = kmeans(U, GROUPS, seed)
print("kmeans time", round(time.time()-t0,1), "group sizes", np.bincount(lab0, minlength=7))
print("eigenvalues (top7):", np.round(w[-7:], 4))

A = (lab0[:, None] == lab0[None, :]).astype(float)
AA = A @ A
print("AA within-block mean %.2f, C mean %.5f -> ratio %.0f" % (AA[lab0[:,None]==lab0[None,:]].mean(), C[C>0].mean(), AA[lab0[:,None]==lab0[None,:]].mean()/C[C>0].mean()))

# iterate and watch label changes
lab = lab0
Cw = C.copy()
for it in range(3):
    rs = np.maximum(Cw.sum(1), 1e-12)
    Q = Cw / np.outer(rs, rs)
    w, U = np.linalg.eigh(Q)
    U = unit_rows(U[:, -GROUPS:])
    lab_new, cen_new = kmeans(U, GROUPS, seed)
    # compare partitions (best matching by size overlap)
    agree = 0
    for g in range(GROUPS):
        m1 = lab == g; m2 = lab_new == g
        agree += min(m1.sum(), m2.sum())
    print("iter", it+1, "exact-match frac with previous:", (lab_new == lab).mean().round(3), "same-size overlap:", agree/len(lab))
    A = (lab_new[:, None] == lab_new[None, :]).astype(float)
    Cw = 0.7*C + 0.3*(A @ A)
    lab = lab_new
print("final group sizes", np.bincount(lab, minlength=7))
print("train hits", hits(lab, lab, y[tr], y[tr]))
```

```
script: scripts/step01.py
exit code: 0   time: 2.16 s
--- stdout ---
build time 2.0
C: nonzero frac 0.212, max 0.6306, mean 0.08529
kmeans time 0.0 group sizes [130  32  48  46  38  47  43]
eigenvalues (top7): [0.1307 0.1326 0.1369 0.1396 0.1517 0.1618 0.1655]
AA within-block mean 96.10, C mean 0.08529 -> ratio 1127
iter 1 exact-match frac with previous: 1.0 same-size overlap: 1.0
iter 2 exact-match frac with previous: 0.438 same-size overlap: 0.9557291666666666
iter 3 exact-match frac with previous: 1.0 same-size overlap: 1.0
final group sizes [130  47  43  48  38  46  32]
train hits [ True  True False False  True  True  True  True False False False False
 False  True  True False  True  True  True False  True  True  True  True
  True  True  True False  True  True  True  True False  True False False
  True  True False  True  True  True  True False  True  True  True  True
  True  True False False False  True  True False  True  True  True False
  True  True  True  True  True  True  True False  True  True  True  True
  True  True  True False  True  True  True  True  True  True  True False
 False  True  True  True  True  True  True False  True  True  True  True
  True  True  True False  True  True  True  True  True  True  True False
  True  True False  True  True  True False False  True  True  True  True
  True  True  True False  True  True  True  True  True False  True False
  True  True  True False  True  True  True False False  True  True False
  True  True False False  True  True  True  True False  True  True False
  True  True  True  True  True  True False False False  True  True  True
  True  True  True False  True  True  True  True  True  True  True False
  True  True False  True  True  True False False  True  True  True  True
  True  True False False  True  True  True  True  True  True  True False
  True  True  True False  True  True False False  True  True  True  True
  True  True  True False  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True False  True  True  True  True
  True  True  True False  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True False  True  True  True  True
  True  True  True False  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True False  True  True  True  True
  True  True False False  True  True  True False  True  True False False
  True  True  True  True False  True  True False  True  True  True  True
  True  True  True False  True  True  True  True  True  True  True False
  True  True  True False False False False False False  True  True False
 False False False False  True  True  True False False  True  True False
  True  True  True False  True  True  True False  True  True  True  True
 False False False False  True  True False False False  True False False
  True  True  True  True False  True False False  True  True  True  True]

```

## run_python Run the iterated-spectral candidate on one feature set and one seed

```python
import math, time
import numpy as np
from movement_lab import train_map, dist, links, unit_rows, kmeans, GROUPS, score

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, iters=4, damp=0.3):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    C = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        L = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(L.sum(1), 1))
        Q = L / d[:, None] / d
        C += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    Cw = C
    U = w = None
    for it in range(iters):
        rs = np.maximum(Cw.sum(1), 1e-12)
        Q = Cw / np.outer(rs, rs)
        w, U = np.linalg.eigh(Q)
        U = unit_rows(U[:, -GROUPS:])
        lab, cen = kmeans(U, GROUPS, seed)
        if it < iters - 1:
            A = (lab[:, None] == lab[None, :]).astype(float)
            Cw = (1.0 - damp) * C + damp * (A @ A)
    rs = np.maximum(Cw.sum(1), 1e-12)
    Tq = T / np.outer(np.maximum(T.sum(1), 1e-12), rs)
    V = unit_rows(Tq @ U / w[-GROUPS:])
    gte = ((V[:, None] - cen[None]) ** 2).sum(2).argmin(1)
    return lab, gte

t0 = time.time()
res = score(cluster, sets=("autocorr",), seeds=(1,))
print(res, "time", round(time.time()-t0, 1))
```

```
script: scripts/step02.py
exit code: 0   time: 10.63 s
--- stdout ---
{'autocorr': 0.7175925925925926, 'mean': 0.7175925925925926} time 10.6

```

## run_python Head-to-head on autocorr and rqa, seed 1, against the current best

```python
import time
import numpy as np
from movement_lab import score, load, standardize, folds
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

# rebuild the candidate inline (same as before)
import math
from movement_lab import train_map, dist, links, unit_rows, kmeans, GROUPS

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cand(Ztr, Zte, seed, maps=30, size=8, passes=100, iters=4, damp=0.3):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    C = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        L = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(L.sum(1), 1))
        Q = L / d[:, None] / d
        C += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    Cw = C
    U = w = None
    for it in range(iters):
        rs = np.maximum(Cw.sum(1), 1e-12)
        Q = Cw / np.outer(rs, rs)
        w, U = np.linalg.eigh(Q)
        U = unit_rows(U[:, -GROUPS:])
        lab, cen = kmeans(U, GROUPS, seed)
        if it < iters - 1:
            A = (lab[:, None] == lab[None, :]).astype(float)
            Cw = (1.0 - damp) * C + damp * (A @ A)
    rs = np.maximum(Cw.sum(1), 1e-12)
    Tq = T / np.outer(np.maximum(T.sum(1), 1e-12), rs)
    V = unit_rows(Tq @ U / w[-GROUPS:])
    gte = ((V[:, None] - cen[None]) ** 2).sum(2).argmin(1)
    return lab, gte

for s in ("autocorr", "rqa"):
    t0 = time.time()
    rb = score(best.cluster, sets=(s,), seeds=(1,))
    t1 = time.time()
    rc = score(cand, sets=(s,), seeds=(1,))
    print(s, "best:", round(rb[s], 4), "cand:", round(rc[s], 4), "times", round(t1-t0), round(time.time()-t1))
```

```
script: scripts/step03.py
exit code: 0   time: 40.45 s
--- stdout ---
autocorr best: 0.9005 cand: 0.7176 times 10 10
rqa best: 0.6597 cand: 0.6088 times 10 10

```

## run_python Isolate whether the drop comes from the iteration or the normalization/test projection

```python
import math, time
import numpy as np
from movement_lab import train_map, dist, links, unit_rows, kmeans, GROUPS, score

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def make(iters, damp=0.3, proj="eig"):
    def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
        C = np.zeros((len(Ztr), len(Ztr)))
        T = np.zeros((len(Zte), len(Ztr)))
        for i in range(maps):
            W = train_map(Ztr, 1000*seed + i, size, passes=passes)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            L = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(L.sum(1), 1))
            Q = L / d[:, None] / d
            C += Q[np.ix_(a, a)] / maps
            T += Q[np.ix_(b, a)] / maps
        Cw = C
        U = w = None
        for it in range(iters):
            rs = np.maximum(Cw.sum(1), 1e-12)
            Q = Cw / np.outer(rs, rs)
            w, U = np.linalg.eigh(Q)
            U = unit_rows(U[:, -GROUPS:])
            lab, cen = kmeans(U, GROUPS, seed)
            if it < iters - 1:
                A = (lab[:, None] == lab[None, :]).astype(float)
                Cw = (1.0 - damp) * C + damp * (A @ A)
        if proj == "eig":
            rs = np.maximum(Cw.sum(1), 1e-12)
            Tq = T / np.outer(np.maximum(T.sum(1), 1e-12), rs)
            V = unit_rows(Tq @ U / w[-GROUPS:])
            gte = ((V[:, None] - cen[None]) ** 2).sum(2).argmin(1)
        else:  # nearest training row
            gte = lab[dist(Zte, Ztr, False).argmin(1)]
        return lab, gte
    return cluster

t0 = time.time()
r1 = score(make(1), sets=("autocorr",), seeds=(1,))          # single reading, outer normalization
r1n = score(make(1, proj="nn"), sets=("autocorr",), seeds=(1,))  # single reading, nearest-row test
r4n = score(make(4, proj="nn"), sets=("autocorr",), seeds=(1,))  # iterated, nearest-row test
print("iters=1 eig-proj:", round(r1["autocorr"], 4))
print("iters=1 nn-proj: ", round(r1n["autocorr"], 4))
print("iters=4 nn-proj: ", round(r4n["autocorr"], 4))
print("time", round(time.time()-t0))
```

```
script: scripts/step04.py
exit code: 0   time: 30.74 s
--- stdout ---
iters=1 eig-proj: 0.7176
iters=1 nn-proj:  0.7199
iters=4 nn-proj:  0.7199
time 31

```

## score Iterated spectral reading with damping: co-association normalized by outer(row sums), 4 spectral readings with C <- 0.7C + 0.3(A@A)

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, unit_rows, kmeans, GROUPS


def _quantile_table(N):
    tab = np.empty(N)
    s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p:
                lo = mid
            else:
                hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab


def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float)
    Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, iters=4, damp=0.3):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    C = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        L = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(L.sum(1), 1))
        Q = L / d[:, None] / d
        C += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    Cw = C
    U = w = None
    for it in range(iters):
        rs = np.maximum(Cw.sum(1), 1e-12)
        Q = Cw / np.outer(rs, rs)
        w, U = np.linalg.eigh(Q)
        U = unit_rows(U[:, -GROUPS:])
        lab, cen = kmeans(U, GROUPS, seed)
        if it < iters - 1:
            A = (lab[:, None] == lab[None, :]).astype(float)
            Cw = (1.0 - damp) * C + damp * (A @ A)
    rs = np.maximum(Cw.sum(1), 1e-12)
    Tq = T / np.outer(np.maximum(T.sum(1), 1e-12), rs)
    V = unit_rows(Tq @ U / w[-GROUPS:])
    gte = ((V[:, None] - cen[None]) ** 2).sum(2).argmin(1)
    return lab, gte
```

```
mean 0.7611, best so far 0.9009 on the same seeds: -0.1398 (standard error 0.0047; children better / worse: 0 / 54)
  rqa       0.5880  (-0.0660)
  autocorr  0.7465  (-0.1528)
  spectr    0.7859  (-0.2037)
  mix       0.8530  (-0.1354)
  tsfresh   0.8322  (-0.1412)
time 38.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed iterated spectral reading: 30 short robust maps give the segment co-association matrix C (432x432); C is normalized as Q = C/outer(row_sums, row_sums); then 4 rounds of {eigh -> top 7 unit-normalized eigenvectors -> k-means}, updating C <- 0.7*C + 0.3*(A@A) after the first three; test rows projected via T/outer(row sums) @ U/w and nearest centre. Same quantile normalization (clip 2.5) as the best method.

Scores (fixed scorer, same seeds): mean 0.7611 vs best 0.9009 — worse on all five sets (rqa -0.066, autocorr -0.153, spectr -0.204, mix -0.135, tsfresh -0.141), 0/54 children better. Clearly worse; not rescued.

Likely reasons (verified locally on autocorr/rqa seed 1):
1. The damping is not mild in effect: the within-group entries of A@A average ~96 while C's nonzero entries average ~0.085 (ratio ~1000), so C_new is essentially the label-indicator matrix. The loop is a near-fixed point that only reinforces the first (noisy) reading — a single reading (iters=1) and the full iteration (iters=4) gave identical accuracy (0.72 on autocorr, seed 1), so the iteration contributes nothing.
2. The main loss comes from the Q = C/outer(row_sums,row_sums) normalization itself: even one reading with it scores ~0.72 vs 0.90 for the best method's top_vectors sqrt(row-sum) scaling. Dividing each entry by sqrt(r_i*r_j) additionally suppresses hub rows and changes the spectral geometry.
Guess: a damping term scaled to be comparable to C's magnitude (or the sqrt-normalized reading kept while only iterating) might behave differently, but that would be a different idea.
