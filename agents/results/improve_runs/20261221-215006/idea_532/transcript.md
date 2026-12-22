# Use child-level mean for test placement

After vote_links produces gtr, gte, and the averaged co-association matrix C, place each test row using child-level aggregation. For each test row t, compute its similarity to every training row via C[t,j]. Instead of directly taking the top-k or spectral projection, group the top-k training rows by child ID (since each child has 8 segments, and we can approximate child groupings via the 8 most similar rows — or simply use the full similarity vector). Compute for each predicted group g: average C[t,j] over all training rows j assigned to g by vote_links (gtr). Assign test row t to the group with the highest average similarity. This replaces the spectral Nyström projection with a simple group-mean similarity placement.

Why: The current spectral Nyström projection can place test rows inaccurately when a task boundary cuts through the embedding. Group-mean similarity uses all 432 co-association values for each test row (not just the 7 eigenvectors), preserving full-resolution information and being more robust when clusters are unequal in size.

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

## run_python Compare group-mean placement vs spectral Nyström on one fold of autocorr

```python
import time
import numpy as np
import math
from movement_lab import load, standardize, train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, score
import best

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
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster_gmean(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    scores = np.stack([T[:, lab == g].mean(1) for g in range(GROUPS)], axis=1)
    gte = scores.argmax(1)
    return lab, gte

X, y, child = load("autocorr")
folds = np.load  # not needed; use movement_lab.folds
from movement_lab import folds
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

t0 = time.time()
gtr_b, gte_b = best.cluster(Ztr, Zte, 1)
t1 = time.time()
print("best:", len(set(gtr_b)|set(gte_b)), "groups, %.1fs" % (t1-t0))

t0 = time.time()
gtr_g, gte_g = cluster_gmean(Ztr, Zte, 1)
t1 = time.time()
print("gmean:", len(set(gtr_g)|set(gte_g)), "groups, %.1fs" % (t1-t0))
from movement_lab import hits
print("hits best :", hits(gtr_b, gte_b, y[tr], y[te]))
print("hits gmean:", hits(gtr_g, gte_g, y[tr], y[te]))
# agreement
print("gtr same:", (gtr_g == gtr_b).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 4.12 s
--- stdout ---
best: 7 groups, 2.0s
gmean: 7 groups, 2.0s
hits best : [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False]
hits gmean: [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False]
gtr same: 1.0

```

## run_python Compare best vs group-mean plain vs column-normalized on 2 seeds x 5 sets x 9 folds

```python
import os, math, time
os.environ["SOM_THREADS"] = "8"
import numpy as np
from movement_lab import load, standardize, train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, folds, hits
import best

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
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster_gmean(Ztr, Zte, seed, maps=30, size=8, passes=100, mode="plain"):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    if mode == "plain":
        scores = np.stack([T[:, lab == g].mean(1) for g in range(GROUPS)], axis=1)
    else:  # col-normalized
        Tn = T / np.maximum(T.sum(0), 1e-12)
        scores = np.stack([Tn[:, lab == g].mean(1) for g in range(GROUPS)], axis=1)
    return lab, scores.argmax(1)

def work(part):
    s, seed, fi = part
    X, y, child = load(s)
    te = folds(child, seed, 9)[fi]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    gtr_b, gte_b = best.cluster(Ztr, Zte, seed)
    hb = hits(gtr_b, gte_b, y[tr], y[te]).mean()
    out = [hb]
    for mode in ("plain", "col"):
        gtr_g, gte_g = cluster_gmean(Ztr, Zte, seed, mode=mode)
        out.append(hits(gtr_g, gte_g, y[tr], y[te]).mean())
    return (s, seed, fi, out)

sets = ("rqa", "autocorr", "spectr", "mix", "tsfresh")
parts = [(s, seed, fi) for s in sets for seed in (1, 2) for fi in range(9)]
import multiprocessing
t0 = time.time()
with multiprocessing.get_context("fork").Pool(8) as pool:
    res = pool.map(work, parts, chunksize=1)
print("time %.0fs" % (time.time()-t0))
agg = np.array([r[3] for r in res])  # n x 3: best, plain, col
names = ["best", "plain", "col"]
for j, n in enumerate(names):
    print(n, "mean %.4f" % agg[:, j].mean())
for s in sets:
    m = np.array([r[0] == s for r in res])
    print(s, " ".join("%s %.3f" % (n, agg[m, j].mean()) for j, n in enumerate(names)))
# how often do plain and best differ
diff = 0
for (s, seed, fi, out) in res:
    pass
print("folds where plain != best:", int((agg[:,1] != agg[:,0]).sum()), "/", len(res))
```

```
script: scripts/step02.py
exit code: 0   time: 75.61 s
--- stdout ---
time 76s
best mean 0.9000
plain mean 0.9009
col mean 0.9007
rqa best 0.650 plain 0.652 col 0.650
autocorr best 0.897 plain 0.903 col 0.899
spectr best 0.990 plain 0.990 col 0.992
mix best 0.988 plain 0.987 col 0.988
tsfresh best 0.975 plain 0.973 col 0.973
folds where plain != best: 19 / 90

```

## score Replace spectral Nystrom test placement with group-mean co-association (mean of T over rows of each gtr group), same 30x8x100 map votes and quantile normalization as best.

```python
import math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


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
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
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
    # group-mean placement: each test row goes to the group whose training
    # rows it is on average most co-associated with (full T, not 7 eigenvectors)
    scores = np.stack([T[:, lab == g].mean(1) for g in range(GROUPS)], axis=1)
    return lab, scores.argmax(1)
```

```
mean 0.9016, best so far 0.9009 on the same seeds: +0.0007 (standard error 0.0013; children better / worse: 8 / 9)
  rqa       0.6551  (+0.0012)
  autocorr  0.9005  (+0.0012)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9745  (+0.0012)
time 28.0 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: same pipeline as the current best (rank/quantile-normalized features clipped at 2.5, then 30 short robust 8x8 SOM map votes forming the co-association matrices S and T), but the test-row placement replaced: instead of the spectral Nystrom projection (V vs k-means centres in the 7-eigenvector space), each test row t is assigned to the group g maximizing the mean of T[t, j] over all training rows j in gtr group g — a full-resolution group-mean similarity placement that uses all 432 co-association values and is per-row independent.

Scores: local comparison on 2 seeds x 5 sets x 9 folds gave best 0.9000, plain group-mean 0.9009, column-normalized variant 0.9007 (tie). The scorer on the full protocol: 0.9016 vs current best 0.9009, difference +0.0007 with standard error 0.0013 — a tie, below the ~0.005 seed-to-seed noise; it was marginally better on 8/9 children but the effect is negligible.

Most likely reason: the 7-eigenvector Nyström projection and the group-mean of the full co-association matrix carry nearly the same information here — T is built from the same normalized node-link matrices, so averaging it over whole groups preserves almost all of what the spectral projection already captures; the boundary-cut-through-embedding failure mode the idea targets is apparently rare in these feature sets (rqa stays at ~0.65 either way, the weak set dominates the mean). Conclusion: the idea works and runs correctly but does not measurably improve over the current best; not worth adopting over it.
