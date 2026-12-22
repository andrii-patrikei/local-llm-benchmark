# Two-round reading: re-vote after first pass

After the first vote_links pass produces gtr, gte, and the co-association matrix C, recompute C by zeroing out entries where gtr[i] != gtr[j] (only keep within-group co-association). Then run spectral clustering on this filtered C to get refined gtr2. For test placement, compute each test row's spectral embedding from C as usual, but assign to the nearest refined group centroid computed from gtr2. Use gtr2 and the test assignments as output.

Why: Zeroing cross-group entries removes inter-task noise from the co-association before the second spectral pass, sharpening the boundary between groups and potentially fixing misclassified borderline training rows before test placement.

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

## run_python test two-round cluster on autocorr, seed 1

```python
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, score

def _co(S_maps, T_maps):
    pass

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, clip=2.5):
    import math
    N = len(Ztr)
    s2 = math.sqrt(2.0)
    tab = np.empty(N)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
    d = Ztr.shape[1]
    Qtr = np.empty_like(Ztr); Qte = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        Qte[:, j] = tab[np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)]
    Ztr, Zte = np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

    S, T = np.zeros((N, N)), np.zeros((len(Zte), N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = np.abs(Ztr[:, None] - W[None]).sum(2).argmin(1), np.abs(Zte[:, None] - W[None]).sum(2).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dd[:, None] / dd
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps

    # first pass
    w, U, dsum = top_vectors(S, 7)
    lab1, _ = kmeans(unit_rows(U), 7, seed)
    # filter: keep only within-group entries
    S2 = S * (lab1[:, None] == lab1[None, :])
    w2, U2, d2 = top_vectors(S2 + 1e-9, 7)
    lab2, cent2 = kmeans(unit_rows(U2), 7, seed)
    V2 = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d2 @ U2 / w2)
    return lab2, ((V2[:, None] - cent2[None]) ** 2).sum(2).argmin(1)

import time
t0 = time.time()
X, y, child = __import__("movement_lab").load("autocorr")
folds = __import__("movement_lab").folds(child, 1, k=9)
te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = __import__("movement_lab").standardize(X[tr], X[te])
gtr, gte = cluster(Ztr, Zte, 1)
from movement_lab import hits
print("acc:", hits(gtr, gte, y[tr], y[te]).mean(), "groups:", len(set(gtr)|set(gte)), "time:", round(time.time()-t0,1))

```

```
script: scripts/step01.py
exit code: 0   time: 2.16 s
--- stdout ---
acc: 0.9375 groups: 7 time: 2.1

```

## run_python compare best vs two-round on autocorr seed1 fold0, check reproducibility

```python
import numpy as np, importlib, time
import movement_lab
import best
X, y, child = movement_lab.load("autocorr")
folds = movement_lab.folds(child, 1, k=9)
te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = movement_lab.standardize(X[tr], X[te])
gtr, gte = best.cluster(Ztr, Zte, 1)
print("best acc:", movement_lab.hits(gtr, gte, y[tr], y[te]).mean())
# reproducibility check of two-round
import scripts.step01 as m
g1 = m.cluster(Ztr, Zte, 1); g2 = m.cluster(Ztr, Zte, 1)
print("repro:", np.array_equal(g1[0], g2[0]) and np.array_equal(g1[1], g2[1]))
print("two-round acc:", movement_lab.hits(g1[0], g1[1], y[tr], y[te]).mean())

```

```
script: scripts/step02.py
exit code: 0   time: 8.11 s
--- stdout ---
best acc: 0.9375
acc: 0.9375 groups: 7 time: 2.0
repro: True
two-round acc: 0.9375

```

## score two-round reading: filter cross-group co-association after first spectral pass, re-embed and place test rows by refined centroids

```python
import math
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans


def _qnorm(Ztr, Zte, clip):
    N = len(Ztr)
    s2 = math.sqrt(2.0)
    tab = np.empty(N)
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
    d = Ztr.shape[1]
    Qtr = np.empty_like(Ztr)
    Qte = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = np.abs(Ztr[:, None] - W[None]).sum(2).argmin(1), np.abs(Zte[:, None] - W[None]).sum(2).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps

    # first spectral pass
    w, U, dsum = top_vectors(S, 7)
    lab1, _ = kmeans(unit_rows(U), 7, seed)

    # second round: keep only within-group co-association, re-embed
    S2 = S * (lab1[:, None] == lab1[None, :])
    w2, U2, d2 = top_vectors(S2 + 1e-9, 7)
    lab2, cent2 = kmeans(unit_rows(U2), 7, seed)

    # test rows through the refined embedding, nearest refined centroid
    V2 = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d2 @ U2 / w2)
    return lab2, ((V2[:, None] - cent2[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.9009, best so far 0.9009 on the same seeds: +0.0000 (standard error 0.0012; children better / worse: 6 / 9)
  rqa       0.6551  (+0.0012)
  autocorr  0.8981  (-0.0012)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 29.0 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the two-round reading on top of the qnorm + vote_links pipeline: first spectral pass gives lab1; the co-association matrix S is zeroed outside lab1 groups; a second spectral pass on the filtered S gives lab2; test rows are projected through the refined embedding and assigned to the nearest refined centroid. Scored on all five sets, same seeds: mean 0.9009, identical to the current best (deltas per set at most ±0.0012, well under the 0.005 noise level); 6 children better, 9 worse. Conclusion: the idea changes nothing measurable. Likely reason: the unfiltered co-association already carries enough within-task structure that spectral clustering recovers the same 7-group partition; zeroing cross-group entries removes mostly information that was already being ignored, so the second pass finds the same grouping and test placement is unchanged. (Reason not directly tested — guess.)
