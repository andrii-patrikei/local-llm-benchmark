# Soft assignment co-association via top-2 nodes

For each map, instead of a binary co-association (1 if two rows share the same best node), give a weight of 1.0 for rows sharing the best node and 0.5 for rows where one's best node equals the other's second-best node or vice versa. Average these soft co-association matrices across all 30 maps, then proceed with the standard spectral reading.

Why: Binary co-association discards near-miss information; rows assigned to adjacent nodes carry partial task similarity. Soft weights preserve this gradient, giving the spectral reading a richer similarity landscape to separate the 7 tasks.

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

## run_python smoke-test soft co-association on one set/seed

```python
import math, time
import numpy as np
from movement_lab import train_map, dist, top_vectors, kmeans, unit_rows, load, standardize, GROUPS

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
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
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes = 30, 8, 100
    N, M = len(Ztr), len(Zte)
    S = np.zeros((N, N)); T = np.zeros((M, N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        two = np.argsort(dist(Ztr, W), axis=1)[:, :2]
        a, b = two[:, 0], two[:, 1]
        te = np.argsort(dist(Zte, W), axis=1)[:, :2]
        tb, t2 = te[:, 0], te[:, 1]
        n = len(W)
        A = np.zeros((n, N)); A[a, np.arange(N)] = 1.0
        B = np.zeros((n, N)); B[b, np.arange(N)] = 1.0
        TA = np.zeros((n, M)); TA[tb, np.arange(M)] = 1.0
        TB = np.zeros((n, M)); TB[t2, np.arange(M)] = 1.0
        C = np.minimum(A.T @ A + 0.5 * (A.T @ B + B.T @ A), 1.0)
        U_ = np.minimum(TA.T @ A + 0.5 * (TA.T @ B + TB.T @ A), 1.0)
        S += C / maps; T += U_ / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
folds_idx = np.where(np.array([c for c in child]) != "child_00")[0]  # dummy
from movement_lab import folds
fl = folds(child, 1, k=9)
te = np.array([i for i in range(len(y)) if child[i] == child[fl[0][0]])
tr = np.setdiff1d(np.arange(len(y)), te)
t0 = time.time()
gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
print("time", time.time()-t0, "groups", len(set(gtr)|set(gte)), "sizes", np.bincount(gtr).tolist())
from movement_lab import name_groups, hits
print("acc", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 1   time: 0.04 s
--- stdout ---

--- stderr ---
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_665/scripts/step01.py", line 58
    te = np.array([i for i in range(len(y)) if child[i] == child[fl[0][0]])
                                                                          ^
SyntaxError: closing parenthesis ')' does not match opening parenthesis '['

```

## run_python smoke-test soft co-association on one set/seed

```python
import math, time
import numpy as np
from movement_lab import train_map, dist, top_vectors, kmeans, unit_rows, load, standardize, GROUPS, folds, hits

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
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
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes = 30, 8, 100
    N, M = len(Ztr), len(Zte)
    S = np.zeros((N, N)); T = np.zeros((M, N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        two = np.argsort(dist(Ztr, W), axis=1)[:, :2]
        a, b = two[:, 0], two[:, 1]
        te = np.argsort(dist(Zte, W), axis=1)[:, :2]
        tb, t2 = te[:, 0], te[:, 1]
        n = len(W)
        A = np.zeros((n, N)); A[a, np.arange(N)] = 1.0
        B = np.zeros((n, N)); B[b, np.arange(N)] = 1.0
        TA = np.zeros((n, M)); TA[tb, np.arange(M)] = 1.0
        TB = np.zeros((n, M)); TB[t2, np.arange(M)] = 1.0
        C = np.minimum(A.T @ A + 0.5 * (A.T @ B + B.T @ A), 1.0)
        U_ = np.minimum(TA.T @ A + 0.5 * (TA.T @ B + TB.T @ A), 1.0)
        S += C / maps; T += U_ / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
fl = folds(child, 1, k=9)
name = child[fl[0][0]]
te = np.where(np.array([c == name for c in child]))[0]
tr = np.setdiff1d(np.arange(len(y)), te)
t0 = time.time()
gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
print("time", round(time.time()-t0, 2), "groups", len(set(gtr)|set(gte)), "sizes", np.bincount(gtr).tolist())
print("acc", round(hits(gtr, gte, y[tr], y[te]).mean(), 3))
```

```
script: scripts/step02.py
exit code: 0   time: 2.21 s
--- stdout ---
time 2.12 groups 7 sizes [43, 52, 51, 58, 87, 60, 73]
acc 0.875

```

## score soft co-association: 1.0 same best node, 0.5 near-miss (best vs second-best), averaged over 30 maps, spectral reading

```python
import math
import numpy as np
from movement_lab import train_map, dist, top_vectors, kmeans, unit_rows, GROUPS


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
    N, M = len(Ztr), len(Zte)
    S = np.zeros((N, N))
    T = np.zeros((M, N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        two = np.argsort(dist(Ztr, W), axis=1)[:, :2]
        a, b = two[:, 0], two[:, 1]
        te = np.argsort(dist(Zte, W), axis=1)[:, :2]
        tb, t2 = te[:, 0], te[:, 1]
        n = len(W)
        A = np.zeros((n, N))
        A[a, np.arange(N)] = 1.0
        B = np.zeros((n, N))
        B[b, np.arange(N)] = 1.0
        TA = np.zeros((n, M))
        TA[tb, np.arange(M)] = 1.0
        TB = np.zeros((n, M))
        TB[t2, np.arange(M)] = 1.0
        C = np.minimum(A.T @ A + 0.5 * (A.T @ B + B.T @ A), 1.0)
        U_ = np.minimum(TA.T @ A + 0.5 * (TA.T @ B + TB.T @ A), 1.0)
        S += C / maps
        T += U_ / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8993, best so far 0.9009 on the same seeds: -0.0016 (standard error 0.0018; children better / worse: 9 / 14)
  rqa       0.6516  (-0.0023)
  autocorr  0.8981  (-0.0012)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9699  (-0.0035)
time 26.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed soft co-association method: for each of 30 short robust maps (size 8, 100 passes) on quantile-normalized features (clip 2.5), each row pair got weight 1.0 when they shared their best node and 0.5 when one's best node equalled the other's second-best (capped at 1.0); matrices were averaged over maps, then read with the standard spectral pipeline (top 7 eigenvectors, k-means, test rows projected via the same normalization). Verified locally on one set/seed: runs in ~2.1 s, 7 groups. Scored on all five sets: mean 0.8993 vs the current best 0.9009 (-0.0016, SE 0.0018), with small losses on rqa, autocorr, spectr and tsfresh and a tie on mix. Verdict: no improvement — the soft near-miss weight is a wash. Most likely reason (guess): with 64 nodes and 432 rows, most rows already share a best node or are one step away, so the binary co-association from vote_links already carries the near-miss information through the links() second-best channel; adding an explicit 0.5 weight mostly densifies the matrix without sharpening the 7-task separation, and the spectral reading then spends its components on within-task spread rather than between-task gaps. Since the result is within noise and slightly negative, I did not tune the weight or rescue it with other changes.
