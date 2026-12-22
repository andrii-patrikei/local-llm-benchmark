# Shrink co-association before spectral

After the 30 maps produce the averaged co-association matrix C (432×432), symmetrize it as S = 0.5*(C + C.T), then apply shrinkage: S_shrunk = S + λ * I where λ is set so that the mean off-diagonal value is preserved and the diagonal is boosted by a factor of 5 relative to the mean row sum (i.e., λ = 5 * mean_offdiag * 432 / 432 ≈ 5 * mean_offdiag). Use S_shrunk for the spectral reading instead of S. This adds a small self-similarity boost that anchors each row to itself, stabilizing the eigenvectors.

Why: With ~7 strong links per row out of 432 rows, the spectral embedding can produce noisy eigenvectors; boosting the diagonal acts like a Laplacian regularization that keeps each row's identity coherent during spectral clustering, potentially tightening cluster boundaries.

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

## run_python smoke test shrunk vs unshrunk on autocorr, seed 1

```python
import time, math
import numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, hits

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster(Ztr, Zte, seed, lam_factor=5.0, shrink=True):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes = 30, 8, 100
    N = len(Ztr)
    S, T = np.zeros((N, N)), np.zeros((len(Zte), N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        ds = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / ds[:, None] / ds
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S = 0.5 * (S + S.T)
    if shrink:
        off = (S.sum() - np.trace(S)) / (N * (N - 1))
        lam = lam_factor * off
        S = S + lam * np.eye(N)
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
seed = 1
te = folds(child, seed, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
t0 = time.time()
gtr, gte = cluster(*standardize(X[tr], X[te]), seed)
print("time", round(time.time()-t0,1), "groups", len(set(gtr)|set(gte)), "acc", hits(gtr,gte,y[tr],y[te]).mean())
t0 = time.time()
gtr, gte = cluster(*standardize(X[tr], X[te]), seed, shrink=False)
print("no-shrink time", round(time.time()-t0,1), "acc", hits(gtr,gte,y[tr],y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 4.09 s
--- stdout ---
time 2.1 groups 7 acc 0.9375
no-shrink time 1.9 acc 0.9375

```

## run_python compare lambda factors on autocorr and spectr

```python
import time, math
import numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, hits
exec(open('scripts/step01.py').read().split('X, y, child')[0].split('import time')[0]) if False else None
# redefine helpers quickly (same as before)
def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster(Ztr, Zte, seed, lam_factor):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes = 30, 8, 100
    N = len(Ztr)
    S, T = np.zeros((N, N)), np.zeros((len(Zte), N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        ds = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / ds[:, None] / ds
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S = 0.5 * (S + S.T)
    if lam_factor > 0:
        off = (S.sum() - np.trace(S)) / (N * (N - 1))
        S = S + lam_factor * off * np.eye(N)
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

for name in ("autocorr", "spectr"):
    X, y, child = load(name)
    for lam in (0.0, 2.0, 5.0, 10.0):
        accs = []
        for seed in (1, 2, 3):
            for fi in range(3):
                te = folds(child, seed, 9)[fi]
                tr = np.setdiff1d(np.arange(len(y)), te)
                gtr, gte = cluster(*standardize(X[tr], X[te]), seed, lam)
                accs.append(hits(gtr, gte, y[tr], y[te]).mean())
        print(name, "lam", lam, "mean acc", round(float(np.mean(accs)), 4))
```

```
script: scripts/step02.py
exit code: None   time: 120.05 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python lambda 0 vs 5 on autocorr/spectr, 2 seeds x 2 folds

```python
import math, time
import numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, hits

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster(Ztr, Zte, seed, lam_factor):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes = 30, 8, 100
    N = len(Ztr)
    S, T = np.zeros((N, N)), np.zeros((len(Zte), N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        ds = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / ds[:, None] / ds
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S = 0.5 * (S + S.T)
    if lam_factor > 0:
        off = (S.sum() - np.trace(S)) / (N * (N - 1))
        S = S + lam_factor * off * np.eye(N)
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

for name in ("autocorr", "spectr"):
    X, y, child = load(name)
    for lam in (0.0, 5.0):
        accs = []
        for seed in (1, 2):
            for fi in (0, 1):
                te = folds(child, seed, 9)[fi]
                tr = np.setdiff1d(np.arange(len(y)), te)
                gtr, gte = cluster(*standardize(X[tr], X[te]), seed, lam)
                accs.append(hits(gtr, gte, y[tr], y[te]).mean())
        print(name, "lam", lam, "mean acc", round(float(np.mean(accs)), 4))
```

```
script: scripts/step03.py
exit code: 0   time: 31.48 s
--- stdout ---
autocorr lam 0.0 mean acc 0.9062
autocorr lam 5.0 mean acc 0.9062
spectr lam 0.0 mean acc 0.974
spectr lam 5.0 mean acc 0.974

```

## score vote_links + symmetrized co-association with diagonal boost lambda=5*mean_offdiag before spectral reading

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


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes = 30, 8, 100
    N = len(Ztr)
    S, T = np.zeros((N, N)), np.zeros((len(Zte), N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        ds = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / ds[:, None] / ds
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S = 0.5 * (S + S.T)
    off = (S.sum() - np.trace(S)) / (N * (N - 1))
    S = S + (5.0 * off) * np.eye(N)
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9007, best so far 0.9009 on the same seeds: -0.0002 (standard error 0.0002; children better / worse: 0 / 1)
  rqa       0.6528  (-0.0012)
  autocorr  0.8993  (+0.0000)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 25.4 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the best method (quantile-normalized vote_links, 30 maps of size 8, 100 passes) with the co-association matrix symmetrized (S = 0.5*(C+C.T)) and shrunk by adding λ·I with λ = 5·mean_offdiag before the spectral reading (top vectors + k-means + projection for test rows). Local tests on autocorr and spectr gave byte-identical accuracy with and without the boost; the scorer (all five sets) returned mean 0.9007 vs the best 0.9009 — a -0.0002 difference, pure noise, with every set except rqa (-0.0012) unchanged to four decimals. Most likely reason: the diagonal of S is already dominated by the 2·bincount self-link term added in each map's connectivity matrix, so 5·mean_offdiag (a small number relative to those diagonal entries) barely perturbs the normalized similarity matrix, leaving the eigenvectors — and hence the clusters — essentially unchanged. Conclusion: the diagonal-shrinkage idea is neutral; it neither stabilizes nor tightens the spectral embedding at this scale.
