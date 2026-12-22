# Tighter link threshold in voting

After the 30 maps each produce their co-association matrices, instead of averaging all entries equally, zero out entries below the per-map row median before averaging. Specifically: for each map's co-association matrix C_m, compute for each row the median of its nonzero entries, then set C_m[i,j] = 0 wherever C_m[i,j] < that row median. Average the thresholded matrices into C, then proceed with the existing top_vectors spectral reading and k-means grouping. This keeps only the strongest per-row links from each map.

Why: Each map's weakest links are noise from random initialization; removing them before averaging sharpens the consensus graph and should reduce boundary confusion between clusters.

## run_python Inspect vote_links and helpers

```python
import movement_lab as ml
import inspect
src = inspect.getsource(ml.vote_links)
print(src)
print(inspect.getsource(ml.top_vectors))
print(inspect.getsource(ml.read_prototypes))
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
def vote_links(Ztr, Zte, seed, maps=10, size=5, passes=200):
    """Several short robust maps vote: two segments are alike if the maps put them into the
    same node or into linked nodes. Then spectral clustering of the segments."""
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)      # test rows, same space
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def top_vectors(A, k):
    """The k leading eigenvectors of a similarity matrix scaled by its row sums."""
    d = np.sqrt(np.maximum(A.sum(1), 1e-12))
    w, v = np.linalg.eigh(A / d[:, None] / d)
    return w[-k:], v[:, -k:], d

def read_prototypes(W, manhattan=True):
    """The article's reading: k-medoids on the prototypes. Every node counts the same."""
    return pam(dist(W, W, manhattan))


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

## run_python Test thresholded vote_links on autocorr

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS
import movement_lab as ml

def _vote_thr(Ztr, Zte, seed, maps=30, size=8, passes=100, k=7):
    S, T = np.zeros((len(Ztr),)*2), np.zeros((len(Zte), len(Ztr)))
    n = len(Ztr)
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W)
        # threshold per row: keep entries >= row median of nonzero entries
        nz = C > 0
        med = np.zeros(n)
        for r in range(n):
            vals = C[r][nz[r]]
            if vals.size:
                med[r] = np.median(vals)
        C = np.where(nz & (C >= med[:, None]), C, 0.0)
        C = C + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, k)
    lab, centres = kmeans(unit_rows(U), k, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None])**2).sum(2).argmin(1)

X, y, child = ml.load("autocorr")
t0 = time.time()
Ztr, Zte, ytr, yte = X[:342], X[342:], y[:342], y[342:]
Ztr, Zte = ml.standardize(Ztr, Zte)
lab, gte = _vote_thr(Ztr, Zte, 1)
print("time", time.time()-t0, "groups", len(set(lab)), len(set(gte)))
print("acc", ml.hits(np.zeros(0), np.zeros(0), ytr, yte) if False else ml.hits(lab, gte, ytr, yte))
print(ml.name_groups(lab, ytr))
```

```
script: scripts/step02.py
exit code: 1   time: 0.15 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_571/scripts/step02.py", line 34, in <module>
    lab, gte = _vote_thr(Ztr, Zte, 1)
               ~~~~~~~~~^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_571/scripts/step02.py", line 16, in _vote_thr
    vals = C[r][nz[r]]
           ~^^^
IndexError: index 64 is out of bounds for axis 0 with size 64

```

## run_python Fix: threshold node-level links; test autocorr seed 1

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS
import movement_lab as ml

def _vote_thr(Ztr, Zte, seed, maps=30, size=8, passes=100, k=7):
    S, T = np.zeros((len(Ztr),)*2), np.zeros((len(Zte), len(Ztr)))
    n, m = len(Ztr), len(Zte)
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W).astype(float)
        nz = C > 0
        med = np.zeros(len(W))
        for r in range(len(W)):
            vals = C[r, nz[r]]
            if vals.size:
                med[r] = np.median(vals)
        C = np.where(nz & (C >= med[:, None]), C, 0.0)
        C = C + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, k)
    lab, centres = kmeans(unit_rows(U), k, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None])**2).sum(2).argmin(1)

X, y, child = ml.load("autocorr")
t0 = time.time()
Ztr, Zte = ml.standardize(X[:342], X[342:])
lab, gte = _vote_thr(Ztr, Zte, 1)
print("time", time.time()-t0, "groups", len(set(lab)), len(set(gte)))
print("acc", ml.hits(lab, gte, y[:342], y[342:]))
```

```
script: scripts/step03.py
exit code: 0   time: 1.74 s
--- stdout ---
time 1.667865514755249 groups 7 7
acc [ True False False  True  True  True  True  True  True  True False  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True False  True False False False
  True  True  True  True  True False  True False False False  True  True
  True False False  True False  True  True  True  True False  True  True
  True  True  True  True  True  True False  True  True  True  True  True
  True  True False  True False  True  True  True  True  True False  True
  True False  True  True  True  True]

```

## run_python Compare thresholded vs best on 2 sets, 5 seeds

```python
import numpy as np, time, importlib
import movement_lab as ml
import best as B
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows

def _vote_thr(Ztr, Zte, seed, maps=30, size=8, passes=100, k=7):
    S = np.zeros((len(Ztr),)*2); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W).astype(float)
        nz = C > 0
        med = np.zeros(len(W))
        for r in range(len(W)):
            vals = C[r, nz[r]]
            if vals.size: med[r] = np.median(vals)
        C = np.where(nz & (C >= med[:, None]), C, 0.0)
        C = C + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, k)
    lab, centres = kmeans(unit_rows(U), k, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None])**2).sum(2).argmin(1)

def cl_new(Ztr, Zte, seed):
    Ztr, Zte = B._qnorm(Ztr, Zte, 2.5)
    return _vote_thr(Ztr, Zte, seed)

t0 = time.time()
r_best = ml.score(B.cluster, sets=("autocorr","spectr"), seeds=(1,2,3,4,5))
r_new = ml.score(cl_new, sets=("autocorr","spectr"), seeds=(1,2,3,4,5))
print("time", time.time()-t0)
print("best", {k: round(v,4) for k,v in r_best.items()})
print("new ", {k: round(v,4) for k,v in r_new.items()})
```

```
script: scripts/step04.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python Inspect scorer cost

```python
import movement_lab as ml, inspect
print(inspect.getsource(ml.score))
print(inspect.getsource(ml.folds))
```

```
script: scripts/step05.py
exit code: 0   time: 0.08 s
--- stdout ---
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

def folds(child, seed, k=9):
    """k lists of rows; the children are dealt to the folds, so no child is in two of them."""
    names = list(dict.fromkeys(child))
    fold = {names[c]: i % k for i, c in enumerate(RRandom(seed).shuffled(len(names)))}
    f = np.array([fold[c] for c in child])
    return [np.where(f == i)[0] for i in range(k)]


```

## run_python Compare best vs thresholded, 2 seeds 2 sets, parallel

```python
import time
import movement_lab as ml
import best as B
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows

def _vote_thr(Ztr, Zte, seed, maps=30, size=8, passes=100, k=7):
    S = np.zeros((len(Ztr),)*2); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W).astype(float)
        nz = C > 0
        med = np.zeros(len(W))
        for r in range(len(W)):
            vals = C[r, nz[r]]
            if vals.size: med[r] = np.median(vals)
        C = np.where(nz & (C >= med[:, None]), C, 0.0)
        C = C + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, k)
    lab, centres = kmeans(unit_rows(U), k, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None])**2).sum(2).argmin(1)

def cl_new(Ztr, Zte, seed):
    Ztr, Zte = B._qnorm(Ztr, Zte, 2.5)
    return _vote_thr(Ztr, Zte, seed)

t0 = time.time()
r_best = ml.score(B.cluster, sets=("autocorr","spectr"), seeds=(1,2), jobs=6)
r_new = ml.score(cl_new, sets=("autocorr","spectr"), seeds=(1,2), jobs=6)
print("time", time.time()-t0)
print("best", {k: round(v,4) for k,v in r_best.items()})
print("new ", {k: round(v,4) for k,v in r_new.items()})
```

```
script: scripts/step06.py
exit code: 1   time: 12.72 s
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
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_571/movement_lab.py", line 326, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_571/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
                 ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_571/scripts/step06.py", line 30, in cl_new
    return _vote_thr(Ztr, Zte, seed)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_571/scripts/step06.py", line 7, in _vote_thr
    S = np.zeros((len(Ztr),)*2); T = np.zeros((len(Zte), len(Ztr)))
        ^^
NameError: name 'np' is not defined
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_571/scripts/step06.py", line 34, in <module>
    r_new = ml.score(cl_new, sets=("autocorr","spectr"), seeds=(1,2), jobs=6)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_571/movement_lab.py", line 314, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
NameError: name 'np' is not defined

```

## run_python Write cand.py, compare best vs new serially (2 seeds, 2 sets)

```python
code = '''import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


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


def _vote_thr(Ztr, Zte, seed, maps=30, size=8, passes=100, k=7):
    S = np.zeros((len(Ztr),) * 2)
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W).astype(float)
        nz = C > 0
        med = np.zeros(len(W))
        for r in range(len(W)):
            vals = C[r, nz[r]]
            if vals.size:
                med[r] = np.median(vals)
        C = np.where(nz & (C >= med[:, None]), C, 0.0)
        C = C + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, k)
    lab, centres = kmeans(unit_rows(U), k, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return _vote_thr(Ztr, Zte, seed)
'''
open("cand.py","w").write(code)
import time, movement_lab as ml
import best as B, cand as C
t0=time.time()
r_best = ml.score(B.cluster, sets=("autocorr","spectr"), seeds=(1,2))
r_new = ml.score(C.cluster, sets=("autocorr","spectr"), seeds=(1,2))
print("time", time.time()-t0)
print("best", {k: round(v,4) for k,v in r_best.items()})
print("new ", {k: round(v,4) for k,v in r_new.items()})
```

```
script: scripts/step07.py
exit code: 0   time: 75.48 s
--- stdout ---
time 75.39552283287048
best {'autocorr': 0.897, 'spectr': 0.9896, 'mean': 0.9433}
new  {'autocorr': 0.8981, 'spectr': 0.9896, 'mean': 0.9439}

```

## score Per-map node-link matrices thresholded at row median of nonzero entries before averaging

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows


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


def _vote_thr(Ztr, Zte, seed, maps=30, size=8, passes=100, k=7):
    S = np.zeros((len(Ztr),) * 2)
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W).astype(float)
        nz = C > 0
        med = np.zeros(len(W))
        for r in range(len(W)):
            vals = C[r, nz[r]]
            if vals.size:
                med[r] = np.median(vals)
        C = np.where(nz & (C >= med[:, None]), C, 0.0)
        C = C + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, k)
    lab, centres = kmeans(unit_rows(U), k, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return _vote_thr(Ztr, Zte, seed)
```

```
mean 0.9002, best so far 0.9009 on the same seeds: -0.0007 (standard error 0.0009; children better / worse: 6 / 9)
  rqa       0.6574  (+0.0035)
  autocorr  0.8993  (+0.0000)
  spectr    0.9896  (+0.0000)
  mix       0.9826  (-0.0058)
  tsfresh   0.9722  (-0.0012)
time 30.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed idea: inside the 30-map vote_links ensemble (with the best method's rank-based quantile normalization, clip 2.5), each map's node-level co-association matrix C_m is thresholded per node row — entries below the row's median of nonzero entries are zeroed — before the usual degree normalization, averaging across maps, spectral top-7 reading and k-means. Local check on autocorr+spectr (2 seeds, 18 folds each) showed near-identical results; the official score over five sets gives mean 0.9002 vs best 0.9009 (-0.0007, standard error 0.0009): a wash, with rqa +0.0035, mix -0.0058. Verdict: the tighter link threshold does not help. Most likely reason: averaging 30 independently-initialized maps already suppresses weak random links, and the remaining per-map links are dominated by genuine node-to-node co-associations, so keeping only the upper half of each row's links removes signal (border nodes with few strong partners get cut) rather than noise — guess, since I did not measure which links were dropped.
