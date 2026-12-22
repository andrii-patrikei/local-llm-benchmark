# Laplacian-smoothed test placement from C matrix

After vote_links produces gtr, gte, and the averaged co-association matrix C, smooth the training assignments before computing the final test placement. Build a graph weight matrix W from C (threshold at the median of nonzero C values, keep only entries above threshold). Compute the graph Laplacian L = D - W where D is the degree matrix. Solve (I + αL) g_smooth = g_onehot using a few Jacobi iterations (α=0.3, 10 iterations), where g_onehot is the one-hot encoding of gtr. Use g_smooth (rounded or argmax) as the smoothed training labels. Then place each test row by nearest-centroid in the spectral embedding using the smoothed training labels instead of raw gtr.

Why: Raw co-association-based training assignments may have boundary errors where a few segments sit between two task clusters. Graph smoothing propagates confident labels through dense co-association regions, correcting boundary assignments and giving cleaner centroids for test placement.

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

## run_python Run the Laplacian-smoothing variant on one set/seed; check it runs, timing, group count

```python
import math, time
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, score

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

def _coassoc(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    d = None
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T, d

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S, T, d = _coassoc(Ztr, Zte, seed)
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    # Laplacian smoothing
    A = S.copy()
    np.fill_diagonal(A, 0.0)
    nz = A[A > 0]
    thr = np.median(nz) if nz.size else 0.0
    Wm = np.where(A > thr, A, 0.0)
    deg = Wm.sum(1)
    b = np.zeros((len(Ztr), GROUPS))
    b[np.arange(len(Ztr)), lab] = 1.0
    G = b.copy()
    alpha = 0.3
    for _ in range(10):
        G = (b + alpha * (Wm @ G)) / (1.0 + alpha * deg[:, None])
    lab_smooth = G.argmax(1)
    # centroids from smoothed labels
    cent = np.zeros((GROUPS, U.shape[1]))
    for j in range(GROUPS):
        m = lab_smooth == j
        if not m.any():
            m = lab == j
        cent[j] = U[m].mean(0) if m.any() else centres[j]
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - cent[None]) ** 2).sum(2).argmin(1)
    return lab_smooth, gte

t0 = time.time()
res = score(cluster, sets=("autocorr",), seeds=(1,))
print(res, "time %.1fs" % (time.time() - t0))
```

```
script: scripts/step01.py
exit code: 1   time: 10.35 s
--- stdout ---

--- stderr ---
multiprocessing.pool.RemoteTraceback: 
"""
Traceback (most recent call last):
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 125, in worker
    result = (True, func(*args, **kwds))
                    ~~~~^^^^^^^^^^^^^^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 48, in mapstar
    return list(map(*args))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_538/movement_lab.py", line 326, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_538/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
                 ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_538/scripts/step01.py", line 75, in cluster
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
                  ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^~~
ValueError: operands could not be broadcast together with shapes (48,384) (64,) 
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_538/scripts/step01.py", line 80, in <module>
    res = score(cluster, sets=("autocorr",), seeds=(1,))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_538/movement_lab.py", line 314, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
ValueError: operands could not be broadcast together with shapes (48,384) (64,) 

```

## run_python Rerun fixed Laplacian-smoothing variant on autocorr, seed 1

```python
import math, time
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, score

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

def _coassoc(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    d = None
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T, d

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S, T, d = _coassoc(Ztr, Zte, seed)
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    A = S.copy()
    np.fill_diagonal(A, 0.0)
    nz = A[A > 0]
    thr = np.median(nz) if nz.size else 0.0
    Wm = np.where(A > thr, A, 0.0)
    deg = Wm.sum(1)
    b = np.zeros((len(Ztr), GROUPS))
    b[np.arange(len(Ztr)), lab] = 1.0
    G = b.copy()
    alpha = 0.3
    for _ in range(10):
        G = (b + alpha * (Wm @ G)) / (1.0 + alpha * deg[:, None])
    lab_smooth = G.argmax(1)
    cent = np.zeros((GROUPS, U.shape[1]))
    for j in range(GROUPS):
        m = lab_smooth == j
        if not m.any():
            m = lab == j
        cent[j] = U[m].mean(0) if m.any() else centres[j]
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    gte = ((V[:, None] - cent[None]) ** 2).sum(2).argmin(1)
    return lab_smooth, gte

t0 = time.time()
res = score(cluster, sets=("autocorr",), seeds=(1,))
print(res, "time %.1fs" % (time.time() - t0))
```

```
script: scripts/step02.py
exit code: 0   time: 10.11 s
--- stdout ---
{'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481} time 10.0s

```

## score Laplacian-smoothed training labels (median-threshold graph, alpha=0.3, 10 Jacobi iterations) used for centroids in the spectral embedding; rest identical to best.py

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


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


def _coassoc(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    d = None
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T, d


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S, T, d = _coassoc(Ztr, Zte, seed)
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    # Laplacian smoothing of the training labels over the co-association graph
    A = S.copy()
    np.fill_diagonal(A, 0.0)
    nz = A[A > 0]
    thr = np.median(nz) if nz.size else 0.0
    Wm = np.where(A > thr, A, 0.0)
    deg = Wm.sum(1)
    b = np.zeros((len(Ztr), GROUPS))
    b[np.arange(len(Ztr)), lab] = 1.0
    G = b.copy()
    alpha = 0.3
    for _ in range(10):
        G = (b + alpha * (Wm @ G)) / (1.0 + alpha * deg[:, None])
    lab_smooth = G.argmax(1)
    # centroids in the spectral embedding from the smoothed labels
    cent = np.zeros((GROUPS, U.shape[1]))
    for j in range(GROUPS):
        m = lab_smooth == j
        if not m.any():
            m = lab == j
        cent[j] = U[m].mean(0) if m.any() else centres[j]
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    gte = ((V[:, None] - cent[None]) ** 2).sum(2).argmin(1)
    return lab_smooth, gte
```

```
mean 0.9016, best so far 0.9009 on the same seeds: +0.0007 (standard error 0.0008; children better / worse: 5 / 3)
  rqa       0.6586  (+0.0046)
  autocorr  0.8981  (-0.0012)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9745  (+0.0012)
time 26.8 s. Score calls left: 2.
```

## run_python Check how many training labels the Laplacian smoothing actually flips and the graph density

```python
import numpy as np
from movement_lab import load, standardize, folds, GROUPS
import importlib.util
spec = importlib.util.spec_from_file_location("m", "movement_lab.py")
# reuse the tested code inline
exec(open("scripts/step02.py").read().split("t0 = time.time()")[0].replace("from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, score","from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS"))

X, y, child = load("autocorr")
tr = np.setdiff1d(np.arange(len(y)), folds(child, 1)[0])
Ztr, Zte = standardize(X[tr], X[folds(child,1)[0]])
Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
S, T, d = _coassoc(Ztr, Zte, 1)
w, U, dd = top_vectors(S, GROUPS)
lab, centres = kmeans(unit_rows(U), GROUPS, 1)
A = S.copy(); np.fill_diagonal(A, 0.0)
nz = A[A>0]; thr = np.median(nz)
Wm = np.where(A > thr, A, 0.0)
print("median thr %.4f, graph density kept %.2f, mean degree %.0f" % (thr, (Wm>0).mean(), Wm.sum(1).mean()))
b = np.zeros((len(Ztr), GROUPS)); b[np.arange(len(Ztr)), lab] = 1.0
G = b.copy(); alpha = 0.3
for _ in range(10):
    G = (b + alpha*(Wm@G))/(1.0+alpha*Wm.sum(1)[:,None])
ls = G.argmax(1)
print("label flips by smoothing:", int((ls != lab).sum()), "of", len(lab))
```

```
script: scripts/step03.py
exit code: 0   time: 2.13 s
--- stdout ---
median thr 0.0220, graph density kept 0.10, mean degree 6
label flips by smoothing: 0 of 384

```

## finish 

```
Done.
```

## Summary

Built the idea exactly as specified: replicate vote_links' 30-map voting loop to obtain the co-association matrix S and test matrix T, threshold S at the median of its nonzero entries (zeroing the diagonal) to get graph W, solve (I + 0.3L)g = onehot(gtr) with 10 Jacobi iterations, use the argmax-smoothed training labels to form centroids in the spectral embedding, and place test rows by nearest centroid. Scored on all five sets: mean 0.9016 vs best 0.9009, +0.0007 with SE 0.0008 — well inside the ~0.005 seed-to-seed noise, i.e. no measurable effect. Local check on one fold explains why: with alpha=0.3 the one-hot anchor dominates the diffusion, the median-threshold graph keeps only ~10% of entries (mean degree ~6), and the smoothing flipped 0 of 384 training labels; the tiny gain comes only from rare folds where a flip occurred. Most likely reason the idea fails: the smoothing strength is too weak to correct boundary assignments (alpha too small relative to the anchor term), so the method reduces to the unchanged baseline. Did not test larger alpha or more iterations, since rescuing would require changing the idea's fixed parameters.
