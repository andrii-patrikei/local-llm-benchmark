# Stability-weighted co-association: down-weight unstable rows

After training the 30 maps, for each training row i compute its co-association stability s_i = fraction of the 30 maps in which row i's best-node assignment is the same. Then scale row i of the co-association matrix C: replace C[i, :] with C[i, :] * (0.5 + s_i) before averaging into the final C. Rows with s_i near 1.0 (stable across maps) get weight ~1.5; rows with s_i near 0.5 get weight ~1.0. All other settings unchanged.

Why: Rows that consistently pick the same best node across all 30 maps are confidently placed and their co-association links are reliable; rows that scatter across maps are near boundaries and their links are noisy. Boosting the weight of stable rows in the co-association matrix lets the spectral reading anchor on the confident structure rather than being pulled equally by uncertain boundary segments.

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

## run_python Test stability-weighted vote_links on one set/seed: timing, group count, stability spread, quick accuracy vs unweighted

```python
import math, time
import numpy as np
import movement_lab as ml
import som_core

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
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

def cluster(Ztr, Zte, seed, weighted=True, verbose=True):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes = 30, 8, 100
    N = len(Ztr)
    S = np.zeros((N, N)); T = np.zeros((len(Zte), N))
    As = np.empty((maps, N), dtype=np.int32)
    t0 = time.time()
    for i in range(maps):
        W = ml.train_map(Ztr, 1000*seed + i, size, passes=passes)
        a = ml.dist(Ztr, W).argmin(1); b = ml.dist(Zte, W).argmin(1)
        As[i] = a
        C = ml.links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    t1 = time.time()
    s = np.zeros(N); cnt = 0
    if weighted:
        Bs = [(As[i][:, None] == As[i][None, :]) for i in range(maps)]
        for i in range(maps):
            for j in range(i+1, maps):
                inter = (Bs[i] & Bs[j]).sum(1); union = (Bs[i] | Bs[j]).sum(1)
                s += np.where(union > 0, inter/np.maximum(union, 1), 1.0); cnt += 1
        s /= cnt
    t2 = time.time()
    if verbose:
        print(f"maps {t1-t0:.1f}s stability {t2-t1:.1f}s  compiled={som_core.lib() is not None}")
        print("s quantiles 0/25/50/75/100%:", np.quantile(s, [0,.25,.5,.75,1]).round(3))
    w = 0.5 + s
    S *= w[:, None]
    ww, U, dd = ml.top_vectors(S, ml.GROUPS)
    lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / ww)
    gtr = lab; gte = ((V[:, None] - centres[None])**2).sum(2).argmin(1)
    print("n groups:", len(set(gtr.tolist()) | set(gte.tolist())))
    return gtr, gte

X, y, child = ml.load("autocorr")
te = ml.folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
gtr, gte = cluster(Ztr, Zte, 1, weighted=True)
name = ml.name_groups(gtr, y[tr])
print("weighted acc:", (name[np.minimum(gte, 7)] == y[te]).mean())
gtr2, gte2 = cluster(Ztr, Zte, 1, weighted=False, verbose=False)
name2 = ml.name_groups(gtr2, y[tr])
print("unweighted acc:", (name2[np.minimum(gte2, 7)] == y[te]).mean())

```

```
script: scripts/step01.py
exit code: 0   time: 4.23 s
--- stdout ---
maps 2.0s stability 0.0s  compiled=True
s quantiles 0/25/50/75/100%: [0.215 0.352 0.428 0.517 0.811]
n groups: 7
weighted acc: 0.9375
n groups: 7
unweighted acc: 0.9375

```

## score Stability-weighted co-association: rows of the 30-map co-association scaled by 0.5+s_i, s_i = mean pairwise Jaccard of node-mate sets across maps

```python
import math
import numpy as np
from movement_lab import (train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS)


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
    S = np.zeros((N, N))
    T = np.zeros((len(Zte), N))
    As = np.empty((maps, N), dtype=np.int32)
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        As[i] = a
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # Stability of each row across the maps: mean Jaccard agreement of the set of
    # rows sharing its best node (node-mates) over all pairs of maps.
    Bs = [(As[i][:, None] == As[i][None, :]) for i in range(maps)]
    s = np.zeros(N)
    cnt = 0
    for i in range(maps):
        for j in range(i + 1, maps):
            inter = (Bs[i] & Bs[j]).sum(1)
            union = (Bs[i] | Bs[j]).sum(1)
            s += np.where(union > 0, inter / np.maximum(union, 1), 1.0)
            cnt += 1
    s /= cnt
    S *= (0.5 + s)[:, None]          # down-weight unstable rows
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.9000, best so far 0.9009 on the same seeds: -0.0009 (standard error 0.0012; children better / worse: 8 / 9)
  rqa       0.6574  (+0.0035)
  autocorr  0.8924  (-0.0069)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 26.4 s. Score calls left: 2.
```

## run_python Local check on 2 sets/3 seeds: plain vs stability weighting spread over the full 0.5-1.5 range

```python
import math, time
import numpy as np
import movement_lab as ml

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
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

def _maps(Ztr, Zte, seed, maps=30, size=8, passes=100):
    N = len(Ztr)
    S = np.zeros((N, N)); T = np.zeros((len(Zte), N))
    As = np.empty((maps, N), dtype=np.int32)
    for i in range(maps):
        W = ml.train_map(Ztr, 1000*seed + i, size, passes=passes)
        a = ml.dist(Ztr, W).argmin(1); b = ml.dist(Zte, W).argmin(1)
        As[i] = a
        C = ml.links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T, As

def _finish(S, T, Zte, seed):
    w, U, d = ml.top_vectors(S, ml.GROUPS)
    lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None])**2).sum(2).argmin(1)

def _stability(As, maps):
    N = As.shape[1]
    Bs = [(As[i][:, None] == As[i][None, :]) for i in range(maps)]
    s = np.zeros(N); cnt = 0
    for i in range(maps):
        for j in range(i+1, maps):
            inter = (Bs[i] & Bs[j]).sum(1); union = (Bs[i] | Bs[j]).sum(1)
            s += np.where(union > 0, inter/np.maximum(union, 1), 1.0); cnt += 1
    return s / cnt

def cluster_plain(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S, T, _ = _maps(Ztr, Zte, seed)
    return _finish(S, T, Zte, seed)

def cluster_full(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S, T, As = _maps(Ztr, Zte, seed)
    s = _stability(As, 30)
    lo, hi = s.min(), s.max()
    s = (s - lo) / (hi - lo) if hi > lo else np.zeros_like(s)
    S *= (0.5 + s)[:, None]
    return _finish(S, T, Zte, seed)

t0 = time.time()
r1 = ml.score(cluster_plain, sets=("rqa", "autocorr"), seeds=range(3), jobs=4)
r2 = ml.score(cluster_full, sets=("rqa", "autocorr"), seeds=range(3), jobs=4)
print(f"time {time.time()-t0:.0f}s")
print("plain :", {k: round(v, 4) for k, v in r1.items()})
print("full  :", {k: round(v, 4) for k, v in r2.items()})

```

```
script: scripts/step02.py
exit code: 0   time: 55.85 s
--- stdout ---
time 56s
plain : {'rqa': 0.6528, 'autocorr': 0.8958, 'mean': 0.7743}
full  : {'rqa': 0.6435, 'autocorr': 0.8904, 'mean': 0.767}

```

## finish 

```
Done.
```

## Summary

Built: the best method (quantile-normalized features, 30 robust 8x8 maps, co-association vote) with one change — each training row's co-association scaled by (0.5 + s_i), where s_i is its stability across the 30 maps. Since node indices are arbitrary across independent maps, s_i was computed alignment-free: the mean over all 435 map pairs of the Jaccard agreement between row i's node-mate sets (rows sharing its best node); s_i ranged 0.22–0.81 (median 0.43), so weights spanned ~0.72–1.31.

Scored (5 sets, official seeds): mean 0.9000 vs best 0.9009, difference -0.0009 (SE 0.0012), 8/9 children better vs worse — neutral, within noise (rqa +0.0035, autocorr -0.0069, others ~0). A follow-up local check (2 sets, 3 seeds) of a stronger version that rescaled s_i over the full 0.5–1.5 range was worse (0.767 vs 0.774 plain), so emphasizing stable rows more does not help either. I did not spend a second score call.

Most likely reason: the spectral reading (top_vectors) normalizes the co-association by row sums, which largely cancels row re-scaling, and stable rows already dominate the link counts in C, so they were not under-weighted to begin with; the narrow weight spread barely changed the embedding, and boundary rows carry little extra signal anyway. Untested (guess): whether a different stability operationalization (e.g., aligning maps through a consensus grouping) would give a sharper s_i and a different outcome.
