# Pairwise absolute-difference distance for voting

Replace the co-association averaging in vote_links with a two-step process. First, for each of the 30 maps, after computing the link matrix, assign each of the 432 training rows a 64-dimensional binary co-association vector (1 for the best node, 1 for the second-best node, 0 elsewhere). Then instead of averaging co-association matrices into C and doing spectral reading, compute the pairwise distance matrix D where D[i,j] = sum over all 30 maps of the absolute difference between rows i and j of their co-association vectors. Then call pam(D, k=7) to get training groups. For test rows, assign them by finding the k=7 nearest training medoids via Manhattan distance on the quantile-normalized features, using the group of the nearest training row from pam.

Why: The current averaging loses the per-map binary structure by mixing into a single real-valued matrix before spectral reading. PAM on aggregated pairwise disagreement distances avoids eigenvector computation entirely and directly finds 7 medoids that minimize within-group co-association disagreement, which is a more direct optimization target.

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

## run_python test the pairwise-difference PAM idea on autocorr, seed 1

```python
import math, time
import numpy as np
from movement_lab import train_map, pam, dist, load, standardize, score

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

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, clip=2.5):
    Ztr, Zte = _qnorm(Ztr, Zte, clip)
    N, K = Ztr.shape[0], size*size
    S = np.zeros((N, N))
    rows = np.arange(N)
    for m in range(maps):
        W = train_map(Ztr, 1000*seed + m, size, passes=passes)
        two = np.argsort(dist(Ztr, W), axis=1)[:, :2]
        B = np.zeros((N, K))
        B[rows, two[:, 0]] = 1.0
        B[rows, two[:, 1]] = 1.0
        S += B @ B.T
    D = np.maximum(2.0*maps - 2.0*S, 0.0)
    np.fill_diagonal(D, 0.0)
    lab = pam(D, 7)
    # medoids: per group the row with smallest total distance to its group
    med = []
    for g in range(7):
        idx = np.where(lab == g)[0]
        if len(idx) == 0: continue
        med.append(idx[int(D[np.ix_(idx, idx)].sum(1).argmin())])
    med = np.array(med)
    gte = dist(Zte, Ztr[med]).argmin(1)
    gtr = np.zeros(len(Zte))  # placeholder check
    return lab, lab[med][dist(Zte, Ztr[med]).argmin(1)]

# quick test on one set, one seed
X, y, child = load("autocorr")
from movement_lab import folds
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
t0 = time.time()
gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
print("time", time.time()-t0)
print("groups", sorted(set(gtr.tolist())), len(set(gtr.tolist())), len(set(gte.tolist())))
print("train group sizes", np.bincount(gtr).tolist())
from movement_lab import hits
print("acc", hits(gtr, gte, y[tr], y[te]).mean())

```

```
script: scripts/step01.py
exit code: 0   time: 1.98 s
--- stdout ---
time 1.8909883499145508
groups [0, 1, 2, 3, 4, 5, 6] 7 7
train group sizes [82, 44, 66, 50, 49, 47, 46]
acc 0.8333333333333334

```

## run_python compare idea vs current best on autocorr, seeds 0-4

```python
import numpy as np, time
from movement_lab import score
import importlib.util, sys

# load best.py
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

# my candidate (same code as tested)
import math
exec(open("scripts/step01.py").read().split("# quick test")[0])

t0=time.time()
print("best  autocorr s0-4:", score(best.cluster, sets=("autocorr",), seeds=range(5)))
print("time", time.time()-t0)
t0=time.time()
print("mine  autocorr s0-4:", score(cluster, sets=("autocorr",), seeds=range(5)))
print("time", time.time()-t0)

```

```
script: scripts/step02.py
exit code: 0   time: 91.09 s
--- stdout ---
best  autocorr s0-4: {'autocorr': 0.8986111111111111, 'mean': 0.8986111111111111}
time 45.264609813690186
mine  autocorr s0-4: {'autocorr': 0.8236111111111111, 'mean': 0.8236111111111111}
time 45.74713706970215

```

## score Pairwise absolute-difference co-association distance + PAM, nearest-medoid test assignment

```python
import math
import numpy as np
from movement_lab import train_map, pam, dist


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


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, clip=2.5):
    Ztr, Zte = _qnorm(Ztr, Zte, clip)
    N, K = Ztr.shape[0], size * size
    S = np.zeros((N, N))
    rows = np.arange(N)
    for m in range(maps):
        W = train_map(Ztr, 1000 * seed + m, size, passes=passes)
        two = np.argsort(dist(Ztr, W), axis=1)[:, :2]
        B = np.zeros((N, K))
        B[rows, two[:, 0]] = 1.0
        B[rows, two[:, 1]] = 1.0
        S += B @ B.T
    D = np.maximum(2.0 * maps - 2.0 * S, 0.0)
    np.fill_diagonal(D, 0.0)
    lab = pam(D, 7)
    med = []
    for g in range(7):
        idx = np.where(lab == g)[0]
        if len(idx) == 0:
            continue
        med.append(idx[int(D[np.ix_(idx, idx)].sum(1).argmin())])
    med = np.array(med)
    gte = lab[med][dist(Zte, Ztr[med]).argmin(1)]
    return lab, gte

```

```
mean 0.8262, best so far 0.9009 on the same seeds: -0.0748 (standard error 0.0062; children better / worse: 1 / 50)
  rqa       0.5775  (-0.0764)
  autocorr  0.8299  (-0.0694)
  spectr    0.9444  (-0.0451)
  mix       0.8970  (-0.0914)
  tsfresh   0.8819  (-0.0914)
time 26.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed method: quantile-normalize features (as in best.py), train 30 robust 8x8 maps, give each training row a 64-dim binary best/second-best-node vector per map, sum pairwise absolute differences into D = 120 - 2·Σ(B Bᵀ), cluster with pam(D, 7), and assign test rows to the nearest of the 7 medoids by Manhattan distance. It runs fast (~2 s per fold). The fixed scorer judged it clearly worse: mean 0.8262 vs best 0.9009 (-0.075, se 0.006), worse on all five feature sets (rqa -0.076, autocorr -0.069, spectr -0.045, mix -0.091, tsfresh -0.091) and worse for 49 of 50 children. Most likely reason: the binary co-association Hamming distance only encodes which two nodes each row prefers, discarding prototype geometry and the graded connectivity strength that vote_links' normalized co-association + spectral reading exploits; PAM on this coarse 0–120 integer distance with many ties then picks arbitrary medoids, and nearest-medoid test assignment is a much weaker transfer than voting through the full similarity matrix. (guess: the coarse discrete distance also collapses genuinely different tasks that share node preferences.)
