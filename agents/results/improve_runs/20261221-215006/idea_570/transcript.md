# Rank-weighted co-association with soft decay

After averaging 30 co-association matrices into C (432×432), for each row i compute the rank r of each nonzero entry j (1 = highest). Replace C[i,j] with C[i,j] * exp(-(r-1)/(0.3*n_i)) where n_i is the number of nonzero entries in row i. Entries with rank 1 get weight exp(0)≈1, rank 5 get ~exp(-4/0.3·n_i), etc. This softly downweights weak neighbors without a hard cutoff, preserving the graded structure that spectral reading needs.

Why: Unlike the failed top-k hard sparsification, this preserves all entries but smoothly attenuates weak links by their relative rank within each row, reducing noise from distant co-associations while keeping moderate links intact.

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

## run_python Test rank-weighted decay on autocorr, one fold: timing and accuracy vs best

```python
import math, time
import numpy as np
from movement_lab import load, standardize, folds, train_map, links, top_vectors, unit_rows, kmeans, dist, hits, GROUPS

def cluster_rank(Ztr, Zte, seed, maps=30, size=8, passes=100, clip=2.5, decay_scale=0.3):
    # qnorm preprocessing (same as best.py)
    N, d = Ztr.shape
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
    Qtr = np.empty_like(Ztr); Qte = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    Ztr, Zte = np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dn = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dn[:, None] / dn
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps

    # ---- the idea: rank-weighted soft decay on S ----
    n_nz = (S > 0).sum(1)
    S2 = S.copy()
    for i in range(len(S)):
        nz = np.flatnonzero(S[i])
        n_i = len(nz)
        if n_i <= 1:
            continue
        vals = S[i, nz]
        order = np.argsort(-vals, kind="stable")   # rank 1 = highest
        ranks = np.empty(n_i, dtype=np.int64)
        ranks[order] = np.arange(n_i)
        w = np.exp(-(ranks) / (decay_scale * n_i))
        S2[i, nz] = vals * w
    S = S2

    w_e, U, dn = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dn @ U / w_e)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

import best
X, y, child = load("autocorr")
te = folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

t0 = time.time()
gtr, gte = cluster_rank(Ztr, Zte, 1)
t1 = time.time()
h1 = hits(gtr, gte, y[tr], y[te]).mean()
gtr2, gte2 = best.cluster(Ztr, Zte, 1)
t2 = time.time()
h2 = hits(gtr2, gte2, y[tr], y[te]).mean()
print("rank-decay:", h1, f"{t1-t0:.1f}s", "groups:", len(set(gtr)|set(gte)))
print("best:      ", h2, f"{t2-t1:.1f}s")
```

```
script: scripts/step01.py
exit code: 0   time: 4.25 s
--- stdout ---
rank-decay: 0.9375 2.1s groups: 7
best:       0.9375 2.1s

```

## run_python Check nonzero density of S and whether decay changes the reading

```python
import numpy as np, math
from movement_lab import load, standardize, folds, train_map, links, dist

X, y, child = load("autocorr")
te = folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

S = np.zeros((len(Ztr),)*2)
for i in range(30):
    W = train_map(Ztr, 1000 + i, 8, passes=100)
    a = dist(Ztr, W).argmin(1)
    C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
    dn = np.sqrt(np.maximum(C.sum(1), 1))
    Q = C / dn[:, None] / dn
    S += Q[np.ix_(a, a)] / 30

n_nz = (S > 0).sum(1)
print("nonzero per row: min/median/max =", n_nz.min(), int(np.median(n_nz)), n_nz.max())
print("decay factor at rank 5, median n_i:", math.exp(-4/(0.3*np.median(n_nz))))
print("decay factor at rank 50:", math.exp(-49/(0.3*np.median(n_nz))))
# does the reweighted S actually change top vectors?
from movement_lab import top_vectors, unit_rows, kmeans, hits
def read(Smat, seed):
    w,U,dn = top_vectors(Smat, 7)
    lab,_ = kmeans(unit_rows(U), 7, seed)
    return lab
lab0 = read(S, 1)
S2 = S.copy()
for i in range(len(S)):
    nz = np.flatnonzero(S[i]); n_i = len(nz)
    if n_i <= 1: continue
    vals = S[i, nz]
    order = np.argsort(-vals, kind="stable")
    ranks = np.empty(n_i, np.int64); ranks[order] = np.arange(n_i)
    S2[i, nz] = vals * np.exp(-ranks/(0.3*n_i))
lab1 = read(S2, 1)
print("labels identical:", np.array_equal(np.sort(lab0), np.sort(lab1)))
```

```
script: scripts/step02.py
exit code: 0   time: 1.97 s
--- stdout ---
nonzero per row: min/median/max = 37 75 123
decay factor at rank 5, median n_i: 0.8371284313607636
decay factor at rank 50: 0.11329301336363026
labels identical: False

```

## run_python Compare rank-decay vs best on autocorr+mix, 3 seeds, 4 jobs

```python
import math, numpy as np, time
from movement_lab import score, train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS
import best

def cluster_rank(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = best._qnorm(Ztr, Zte, 2.5)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dn = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dn[:, None] / dn
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S2 = S.copy()
    for i in range(len(S)):
        nz = np.flatnonzero(S[i]); n_i = len(nz)
        if n_i <= 1: continue
        vals = S[i, nz]
        order = np.argsort(-vals, kind="stable")
        ranks = np.empty(n_i, np.int64); ranks[order] = np.arange(n_i)
        S2[i, nz] = vals * np.exp(-ranks / (0.3 * n_i))
    w, U, dn = top_vectors(S2, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dn @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
r1 = score(cluster_rank, sets=("autocorr", "mix"), seeds=range(3), jobs=4)
t1 = time.time()
r2 = score(best.cluster, sets=("autocorr", "mix"), seeds=range(3), jobs=4)
print("rank-decay:", {k: round(v,4) for k,v in r1.items()}, f"{t1-t0:.0f}s")
print("best:      ", {k: round(v,4) for k,v in r2.items()}, f"{time.time()-t1:.0f}s")
```

```
script: scripts/step03.py
exit code: 0   time: 57.28 s
--- stdout ---
rank-decay: {'autocorr': 0.8997, 'mix': 0.9792, 'mean': 0.9394} 29s
best:       {'autocorr': 0.8958, 'mix': 0.9884, 'mean': 0.9421} 28s

```

## score vote_links (30 maps, 8x8, qnorm 2.5) + rank-weighted soft decay exp(-r/(0.3*n_i)) on the averaged co-association matrix

```python
import math
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS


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


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, scale=0.3):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dn = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dn[:, None] / dn
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # rank-weighted co-association with soft decay: attenuate weak links by their
    # rank within each row, no hard cutoff
    S2 = S.copy()
    for i in range(len(S)):
        nz = np.flatnonzero(S[i])
        n_i = len(nz)
        if n_i <= 1:
            continue
        vals = S[i, nz]
        order = np.argsort(-vals, kind="stable")
        ranks = np.empty(n_i, dtype=np.int64)
        ranks[order] = np.arange(n_i)
        S2[i, nz] = vals * np.exp(-ranks / (scale * n_i))
    w, U, dn = top_vectors(S2, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dn @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8926, best so far 0.9009 on the same seeds: -0.0083 (standard error 0.0025; children better / worse: 11 / 29)
  rqa       0.6458  (-0.0081)
  autocorr  0.8970  (-0.0023)
  spectr    0.9838  (-0.0058)
  mix       0.9884  (+0.0000)
  tsfresh   0.9479  (-0.0255)
time 26.6 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the rank-weighted co-association with soft decay: same pipeline as best.py (quantile-normalize to 2.5 sd, vote_links with 30 maps of size 8, passes=100), but after averaging the 30 co-association matrices into S, each row's entries were multiplied by exp(-(rank-1)/(0.3*n_i)) where rank is the entry's rank within its row and n_i its number of nonzero entries.

Local checks first: rows of S have ~37-123 nonzero entries (median 75), so the decay is mild (rank 5 → 0.84x, rank 50 → 0.11x). On autocorr+mix, 3 seeds: 0.9394 vs best 0.9421 — a wash. The fixed scorer over all five sets: mean 0.8926 vs best 0.9009 (-0.0083, ~3 standard errors; children better/worse 11/29). Per set: rqa -0.008, autocorr -0.002, spectr -0.006, mix 0.000, tsfresh -0.026.

Conclusion: the idea is clearly worse, mostly on tsfresh (the weakest feature set, guess: the extra attenuation of weak links distorts the spectral embedding where the graded structure already carries little signal, while it changes nothing on mix where strong links dominate). Not rescued further, as instructed.
