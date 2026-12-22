# Rank-transform co-association entries before reading

After averaging the 30 co-association matrices into C (432x432), replace each entry with its rank among all nonzero entries in its row, divided by the row's number of nonzero entries. This maps each row's link strengths to [0,1] uniformly, removing any residual scale differences between rows that have many strong links vs. few. Then proceed with top_vectors and k-means as before.

Why: Rows with dense vs. sparse link patterns currently have different effective weight in the spectral embedding even after row normalization; rank-transforming equalizes the ordinal information per row without discarding magnitude ordering.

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

## run_python test rank-transformed co-association on autocorr, seed 1

```python
import time
import numpy as np
import movement_lab
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows
import math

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
    Qtr = np.empty_like(Ztr); Qte = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def _rank_rows(S):
    R = np.zeros_like(S)
    for i in range(S.shape[0]):
        nz = np.nonzero(S[i])[0]
        if len(nz) == 0: continue
        vals = S[i, nz]
        order = np.argsort(vals, kind="stable")
        ranks = np.empty(len(nz))
        ranks[order] = np.arange(1, len(nz)+1)
        R[i, nz] = ranks / len(nz)
    return R

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S = _rank_rows(S); T = _rank_rows(T)
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None])**2).sum(2).argmin(1)

t0 = time.time()
res = movement_lab.score(cluster, sets=("autocorr",), seeds=(1,))
print(res, "time %.1fs" % (time.time()-t0))

```

```
script: scripts/step01.py
exit code: 0   time: 9.94 s
--- stdout ---
{'autocorr': 0.8819444444444444, 'mean': 0.8819444444444444} time 9.9s

```

## run_python baseline best.py on autocorr, seed 1

```python
import time, math
import numpy as np
import movement_lab, best

t0 = time.time()
res = movement_lab.score(best.cluster, sets=("autocorr",), seeds=(1,))
print("best:", res, "time %.1fs" % (time.time()-t0))

```

```
script: scripts/step02.py
exit code: 0   time: 9.9 s
--- stdout ---
best: {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629} time 9.8s

```

## run_python compare rank vs best on two more seeds, two sets

```python
import numpy as np, movement_lab, best, time

def _rank_rows(S):
    R = np.zeros_like(S)
    for i in range(S.shape[0]):
        nz = np.nonzero(S[i])[0]
        if len(nz)==0: continue
        order = np.argsort(S[i,nz], kind="stable")
        ranks = np.empty(len(nz)); ranks[order] = np.arange(1,len(nz)+1)
        R[i,nz] = ranks/len(nz)
    return R

# reuse best's helpers but patched vote via monkey-free reimplementation
import math
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows

def cluster_rank(Ztr, Zte, seed):
    Ztr, Zte = best._qnorm(Ztr, Zte, 2.5)
    S = np.zeros((len(Ztr),len(Ztr))); T = np.zeros((len(Zte),len(Ztr)))
    for i in range(30):
        W = train_map(Ztr, 1000*seed+i, 8, passes=100)
        a,b = dist(Ztr,W).argmin(1), dist(Zte,W).argmin(1)
        C = links(Ztr,W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1),1)); Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/30; T += Q[np.ix_(b,a)]/30
    S, T = _rank_rows(S), _rank_rows(T)
    w,U,d = top_vectors(S,7)
    lab, centres = kmeans(unit_rows(U),7,seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

for seed in (2,3):
    r1 = movement_lab.score(cluster_rank, sets=("autocorr","spectr"), seeds=(seed,))
    r0 = movement_lab.score(best.cluster, sets=("autocorr","spectr"), seeds=(seed,))
    print("seed", seed, "rank:", {k: round(v,3) for k,v in r1.items()}, "best:", {k: round(v,3) for k,v in r0.items()})

```

```
script: scripts/step03.py
exit code: 0   time: 73.99 s
--- stdout ---
seed 2 rank: {'autocorr': 0.877, 'spectr': 0.984, 'mean': 0.931} best: {'autocorr': 0.894, 'spectr': 0.988, 'mean': 0.941}
seed 3 rank: {'autocorr': 0.882, 'spectr': 0.981, 'mean': 0.932} best: {'autocorr': 0.905, 'spectr': 0.984, 'mean': 0.944}

```

## score rank-transform co-association rows (S and T) before spectral embedding, otherwise identical to best.py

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


def _rank_rows(S):
    """Replace each nonzero entry by its rank (1..nz) among the row's nonzero entries / nz."""
    R = np.zeros_like(S)
    for i in range(S.shape[0]):
        nz = np.nonzero(S[i])[0]
        if len(nz) == 0:
            continue
        order = np.argsort(S[i, nz], kind="stable")
        ranks = np.empty(len(nz))
        ranks[order] = np.arange(1, len(nz) + 1)
        R[i, nz] = ranks / len(nz)
    return R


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
    S = _rank_rows(S)
    T = _rank_rows(T)
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8806, best so far 0.9009 on the same seeds: -0.0204 (standard error 0.0032; children better / worse: 7 / 42)
  rqa       0.5914  (-0.0625)
  autocorr  0.8762  (-0.0231)
  spectr    0.9861  (-0.0035)
  mix       0.9850  (-0.0035)
  tsfresh   0.9641  (-0.0093)
time 27.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: a copy of the best vote_links pipeline (30 robust maps of size 8, qnorm clip 2.5) in which the averaged co-association matrices S (train) and T (test) are row-wise rank-transformed — each nonzero entry replaced by its rank 1..nz among the row's nonzero entries divided by nz — before top_vectors/k-means, as the idea specified. Result: clearly worse. Fixed scorer: mean 0.8806 vs 0.9009 best (−0.0204, SE 0.0032), worse on 42 of 49 children; losses on all five sets, worst on rqa (−0.0625). Local checks on 3 seeds agreed. Most likely reason: the rank transform discards magnitude information that the spectral step relies on — a strong link and a weak link can end up with nearly the same uniform value, and the smallest nonzero link is pushed toward 0, collapsing the distinction between strongly and weakly co-assigned rows (especially damaging on the weak rqa set, where link counts are small and ranks are coarse). Not rescued further; idea rejected.
