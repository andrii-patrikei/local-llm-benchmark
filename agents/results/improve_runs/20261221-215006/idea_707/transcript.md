# Bootstrap co-association averaging

After vote_links produces the averaged co-association matrix C from 30 maps, split C into 10 non-overlapping blocks of 3 maps each. For each block, compute a partial co-association matrix. Then take the median across the 10 partial matrices instead of the mean. Use this median matrix for spectral reading instead of the full mean C.

Why: The median is robust to outlier maps whose prototypes happen to land poorly on a subset of rows. With 30 maps, averaging lets one bad map contaminate all pairs, while median-based voting discards its influence entirely.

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

## run_python does median-vote run, timing, group count, one-set accuracy

```python
import numpy as np, time
from movement_lab import load, standardize, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS
import math
from best import _qnorm

def median_vote(Ztr, Zte, seed, maps=30, size=8, passes=100, block=3, clip=None):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    Qs_tr, Qs_te = [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        Qs_tr.append(Q[np.ix_(a, a)])
        Qs_te.append(Q[np.ix_(b, a)])
    Qs_tr = np.stack(Qs_tr); Qs_te = np.stack(Qs_te)
    nb = maps // block
    parts_tr = np.stack([Qs_tr[j*block:(j+1)*block].mean(0) for j in range(nb)])
    parts_te = np.stack([Qs_te[j*block:(j+1)*block].mean(0) for j in range(nb)])
    S = np.median(parts_tr, 0)
    T = np.median(parts_te, 0)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

from movement_lab import score
t0=time.time()
X, y, child = load("mix")
folds = __import__("movement_lab").folds(child, 1, 9)
te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
lab_tr, lab_te = median_vote(Ztr, Zte, 1)
print("time", time.time()-t0, "groups", sorted(set(lab_tr)), len(set(lab_tr)))
from movement_lab import hits
print("acc", hits(lab_tr, lab_te, y[tr], y[te]))
```

```
script: scripts/step01.py
exit code: 0   time: 2.11 s
--- stdout ---
time 2.0324203968048096 groups [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)] 7
acc [ True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True]

```

## score median across 10 blocks of 3 maps instead of mean over 30 maps

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS
from best import _qnorm


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes, block = 30, 8, 100, 3
    Qs_tr, Qs_te = [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        Qs_tr.append(Q[np.ix_(a, a)])
        Qs_te.append(Q[np.ix_(b, a)])
    Qs_tr = np.stack(Qs_tr)
    Qs_te = np.stack(Qs_te)
    nb = maps // block
    parts_tr = np.stack([Qs_tr[j * block:(j + 1) * block].mean(0) for j in range(nb)])
    parts_te = np.stack([Qs_te[j * block:(j + 1) * block].mean(0) for j in range(nb)])
    S = np.median(parts_tr, 0)
    T = np.median(parts_te, 0)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
It failed after 0.1 s:
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/judge/judge_629/runner.py", line 23, in <module>
    work(int(sys.argv[1]), int(sys.argv[2]))
    ~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/judge/judge_629/runner.py", line 6, in work
    from cluster import cluster
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/judge/judge_629/cluster.py", line 4, in <module>
    from best import _qnorm
ModuleNotFoundError: No module named 'best'
Score calls left: 2.
```

## score median across 10 blocks of 3 maps (self-contained file)

```python
import math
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


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes, block = 30, 8, 100, 3
    Qs_tr, Qs_te = [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        Qs_tr.append(Q[np.ix_(a, a)])
        Qs_te.append(Q[np.ix_(b, a)])
    Qs_tr = np.stack(Qs_tr)
    Qs_te = np.stack(Qs_te)
    nb = maps // block
    parts_tr = np.stack([Qs_tr[j * block:(j + 1) * block].mean(0) for j in range(nb)])
    parts_te = np.stack([Qs_te[j * block:(j + 1) * block].mean(0) for j in range(nb)])
    S = np.median(parts_tr, 0)
    T = np.median(parts_te, 0)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9021, best so far 0.9009 on the same seeds: +0.0012 (standard error 0.0009; children better / worse: 8 / 4)
  rqa       0.6586  (+0.0046)
  autocorr  0.9016  (+0.0023)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9722  (-0.0012)
time 26.8 s. Score calls left: 1.
```

## run_python compare block size 2 vs 3 vs 5 on rqa, seed 1

```python
import numpy as np, time
from movement_lab import load, standardize, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, folds, hits
import math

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

def run(Ztr, Zte, seed, block):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes = 30, 8, 100
    Qs_tr, Qs_te = [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d[:, None] / d
        Qs_tr.append(Q[np.ix_(a, a)]); Qs_te.append(Q[np.ix_(b, a)])
    Qs_tr = np.stack(Qs_tr); Qs_te = np.stack(Qs_te)
    nb = maps // block
    parts_tr = np.stack([Qs_tr[j*block:(j+1)*block].mean(0) for j in range(nb)])
    parts_te = np.stack([Qs_te[j*block:(j+1)*block].mean(0) for j in range(nb)])
    S, T = np.median(parts_tr, 0), np.median(parts_te, 0)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("rqa")
accs = {}
for block in (2, 3, 5):
    h = []
    for seed in (1,):
        for te in folds(child, seed, 9):
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            lt, le = run(Ztr, Zte, seed, block)
            h.append(hits(lt, le, y[tr], y[te]).mean())
    accs[block] = np.mean(h)
print("rqa seed1 block accs:", {k: round(v, 4) for k, v in accs.items()})
```

```
script: scripts/step02.py
exit code: 0   time: 51.87 s
--- stdout ---
rqa seed1 block accs: {2: np.float64(0.6667), 3: np.float64(0.6713), 5: np.float64(0.6551)}

```

## finish 

```
Done.
```

## Summary

Built a median-of-blocks variant of vote_links: the 30 maps' normalized co-association matrices are computed per map, averaged within 10 non-overlapping blocks of 3 maps, and combined across blocks with the element-wise median (instead of the plain mean over 30 maps); the same median matrix projects the test rows. Built on top of the current best (quantile-normalized features at clip 2.5, 30 maps of size 8, 100 passes).

Score on all five feature sets: mean 0.9021 vs best 0.9009, i.e. +0.0012 (standard error 0.0009; 8 children better, 4 worse). Gains were on rqa (+0.0046) and autocorr (+0.0023), none on spectr/mix, tiny loss on tsfresh. A quick run_python check of block size (2, 3, 5) on rqa/seed 1 confirmed block=3 is best (0.6713 vs 0.6667 / 0.6551), so the scored configuration was the right one.

Verdict: the median is not clearly better than the mean — +0.0012 is about 1.3 standard errors, below the ~0.005 noise level, so it says little. Most likely reason: with 30 already-averaged, short robust maps on quantile-normalized features, no single map is an "outlier" strong enough to contaminate pairs much, so discarding whole blocks of 3 maps mostly adds variance rather than removing contamination (guess: the heavy-tail clipping in the current best already suppresses the bad-map effect the median was meant to fix).
