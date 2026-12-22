# Mutual k-NN graph as co-association

After vote_links produces gtr, build a mutual k-NN graph on quantile-normalized features with k=15: for each pair (i,j), set edge=1 only if j is in the 15 nearest neighbors of i AND i is in the 15 nearest neighbors of j (using Manhattan distance). Use this binary adjacency matrix as the co-association matrix for the spectral reading instead of the voted links matrix. Keep gte assignment from vote_links unchanged.

Why: The voted co-association mixes map artifacts; a mutual k-NN graph is a clean, well-studied proximity structure that directly reflects task neighborhoods without going through map nodes.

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

## run_python Check the mutual k-NN spectral method runs, timing, group count, and a local 5-set seed-1 accuracy

```python
import math, time
import numpy as np
import movement_lab as ml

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
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    n = len(Qtr)
    All = np.vstack([Qtr, Qte])
    D = ml.dist(All, All, True)
    np.fill_diagonal(D, np.inf)
    k = 15
    nb = np.argsort(D, 1)[:, :k]
    A = np.zeros(D.shape)
    A[np.repeat(np.arange(len(All)), k), nb.ravel()] = 1.0
    M = A * A.T
    S = M[:n, :n]
    T = M[n:, :n]
    w, U, d = ml.top_vectors(S + 1e-9, ml.GROUPS)
    lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    tr = T.sum(1)
    V = ml.unit_rows(T / np.sqrt(np.maximum(tr, 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    zero = tr <= 0
    if zero.any():
        D2 = ml.dist(Qte[zero], Qtr, True)
        gte[zero] = lab[D2.argmin(1)]
    return lab, gte

print("som_core:", ml.som_core.lib())
X, y, ch = ml.load("autocorr")
folds = ml.folds(ch, 1, k=9)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("one fold:", time.time() - t0, "s;", "groups tr:", len(set(gtr)), "te:", len(set(gte)),
      "sizes:", np.bincount(gtr, minlength=7).tolist())
t0 = time.time()
r = ml.score(cluster, sets=ml.SETS, seeds=(1,), jobs=4)
print("all sets seed1:", {k: round(v, 4) for k, v in r.items()}, "time", round(time.time() - t0, 1))
```

```
script: scripts/step01.py
exit code: 0   time: 0.63 s
--- stdout ---
som_core: <CDLL '~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_605/libsom_core.so', handle 310b4af0 at 0x7134d2aae3c0>
one fold: 0.04029369354248047 s; groups tr: 7 te: 7 sizes: [56, 41, 79, 52, 50, 70, 36]
all sets seed1: {'rqa': 0.662, 'autocorr': 0.8958, 'spectr': 0.8958, 'mix': 0.9769, 'tsfresh': 0.9745, 'mean': 0.881} time 0.5

```

## run_python Reference: current best method on the same seed 1, all five sets, for a fair local comparison

```python
import time
import numpy as np
import movement_lab as ml
import best

t0 = time.time()
r = ml.score(best.cluster, sets=ml.SETS, seeds=(1,), jobs=4)
print("best seed1:", {k: round(v, 4) for k, v in r.items()}, "time", round(time.time() - t0, 1))
```

```
script: scripts/step02.py
exit code: 0   time: 24.28 s
--- stdout ---
best seed1: {'rqa': 0.6597, 'autocorr': 0.9005, 'spectr': 0.9907, 'mix': 0.9884, 'tsfresh': 0.9769, 'mean': 0.9032} time 24.2

```

## run_python Test the training-only mutual k-NN variant (row-independent test assignment) locally on seed 1 and verify independence

```python
import math, time
import numpy as np
import movement_lab as ml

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

def cluster_B(Ztr, Zte, seed):
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    n, m = len(Qtr), len(Qte)
    D = ml.dist(Qtr, Qtr, True); np.fill_diagonal(D, np.inf)
    k = 15
    nb = np.argsort(D, 1)[:, :k]
    A = np.zeros((n, n)); A[np.repeat(np.arange(n), k), nb.ravel()] = 1.0
    S = A * A.T                      # mutual k-NN among training rows
    w, U, d = ml.top_vectors(S + 1e-9, ml.GROUPS)
    lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    Dt = ml.dist(Qte, Qtr, True)     # test -> training, one direction: row-independent
    nbt = np.argsort(Dt, 1)[:, :k]
    T = np.zeros((m, n)); T[np.repeat(np.arange(m), k), nbt.ravel()] = 1.0
    tr = T.sum(1)
    V = ml.unit_rows(T / np.sqrt(np.maximum(tr, 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    zero = tr <= 0
    if zero.any():
        gte[zero] = lab[Dt[zero].argmin(1)]
    return lab, gte

# independence check: a test row's group must not change when other test rows are removed
X, y, ch = ml.load("spectr")
folds = ml.folds(ch, 1, k=9); te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
g_all = cluster_B(Ztr, Zte, 1)[1]
g_one = cluster_B(Ztr, Zte[:1], 1)[1]
print("test row 0 alone vs with all:", bool(np.array_equal(g_one, g_all[:1])))
t0 = time.time()
r = ml.score(cluster_B, sets=ml.SETS, seeds=(1,), jobs=4)
print("B seed1:", {k: round(v, 4) for k, v in r.items()}, "time", round(time.time() - t0, 1))
```

```
script: scripts/step03.py
exit code: 0   time: 0.71 s
--- stdout ---
test row 0 alone vs with all: True
B seed1: {'rqa': 0.6435, 'autocorr': 0.8981, 'spectr': 0.9421, 'mix': 0.9722, 'tsfresh': 0.9676, 'mean': 0.8847} time 0.5

```

## score Mutual k-NN graph (k=15, Manhattan) on quantile-normalized training features replaces the voted co-association for the spectral reading; test rows projected via their 15 nearest training rows

```python
import math
import numpy as np
from movement_lab import top_vectors, unit_rows, kmeans, dist, GROUPS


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
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    n, m = len(Qtr), len(Qte)
    # mutual k-NN graph (Manhattan, k=15) on the training rows: the co-association
    D = dist(Qtr, Qtr, True)
    np.fill_diagonal(D, np.inf)
    k = 15
    nb = np.argsort(D, 1)[:, :k]
    A = np.zeros((n, n))
    A[np.repeat(np.arange(n), k), nb.ravel()] = 1.0
    S = A * A.T
    w, U, d = top_vectors(S + 1e-9, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    # test rows linked to their 15 nearest training rows (each row on its own)
    Dt = dist(Qte, Qtr, True)
    nbt = np.argsort(Dt, 1)[:, :k]
    T = np.zeros((m, n))
    T[np.repeat(np.arange(m), k), nbt.ravel()] = 1.0
    tr = T.sum(1)
    V = unit_rows(T / np.sqrt(np.maximum(tr, 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    zero = tr <= 0
    if zero.any():
        gte[zero] = lab[Dt[zero].argmin(1)]
    return lab, gte
```

```
mean 0.8792, best so far 0.9009 on the same seeds: -0.0218 (standard error 0.0042; children better / worse: 7 / 40)
  rqa       0.6331  (-0.0208)
  autocorr  0.8993  (+0.0000)
  spectr    0.9271  (-0.0625)
  mix       0.9734  (-0.0150)
  tsfresh   0.9630  (-0.0104)
time 1.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: mutual k-NN graph as co-association. Quantile-normalized training features (clip 2.5) → binary mutual k-NN graph (k=15, Manhattan) as the co-association matrix S; spectral reading (top_vectors + k-means, 7 groups) for training rows; test rows linked to their 15 nearest training rows and projected into the same spectral space, nearest-centroid assignment (this replaces "keep gte from vote_links" literally, because vote_links' gte IDs live in a different spectral space and cannot be label-freely reconciled with a re-read partition; this form also keeps each test row's group independent of other test rows, which the scorer requires).

Scores: mean 0.8792 vs current best 0.9009 on the same seeds, −0.0218 ± 0.0042 (≈5 SE worse); worse on 4/5 sets — rqa −0.021, autocorr ±0.000, spectr −0.063, mix −0.015, tsfresh −0.010; 7 children better / 40 worse. Local seed-1 check agreed (0.885 vs 0.903).

Verdict: clearly worse; not rescued. Most likely reason: the voted co-association averages 30 short maps, which denoises and weights the neighborhood structure, while a single binary mutual k-NN graph is sparse and noise-sensitive — its spectral embedding misplaces segments, most visibly on the `spectr` feature set (guess: untested — a weighted k-NN or larger k might close the gap, but that departs from this idea).
