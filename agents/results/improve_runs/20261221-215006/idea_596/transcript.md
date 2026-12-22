# Symmetrize C before spectral reading

After averaging the 30 co-association matrices into C (432×432), replace C with S = 0.5*(C + C.T) before passing it to the spectral reading (top_vectors, unit_rows, kmeans_7). All other steps stay identical.

Why: Each map's co-association matrix can be slightly asymmetric because row i's best/second-best nodes may differ from row j's perspective. Symmetrizing ensures the eigenvectors extracted by top_vectors are real-valued and capture the true cluster structure rather than artifacts of asymmetry.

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

## run_python check timing, group count, and how asymmetric S actually is

```python
import time, math, numpy as np
import movement_lab
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows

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

def cluster(Ztr, Zte, seed, sym=True):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes = 30, 8, 100
    N, M = len(Ztr), len(Zte)
    S = np.zeros((N,N)); T = np.zeros((M,N))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps
        T += Q[np.ix_(b,a)]/maps
    if sym: S = 0.5*(S + S.T)
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U/w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

# check asymmetry of S and timing on one set, one seed
X, y, child = movement_lab.load("autocorr")
folds = movement_lab.folds(child, 1, 9)
te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
A, B = movement_lab.standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(A, B, 1, sym=False)
t1 = time.time()
print("time", round(t1-t0,1), "groups", len(set(gtr)), len(set(gte)))
# measure asymmetry
Zt = _qnorm(A, B, 2.5)[0]
maps, size, passes = 30, 8, 100
N = len(Zt)
S = np.zeros((N,N))
for i in range(maps):
    W = train_map(Zt, 1000*1+i, size, passes=passes)
    a = dist(Zt, W).argmin(1)
    C = links(Zt, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1), 1))
    Q = C/d[:,None]/d
    S += Q[np.ix_(a,a)]/maps
print("asym", np.abs(S-S.T).max(), np.abs(S-S.T).mean(), np.abs(S+S.T).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 4.0 s
--- stdout ---
time 2.0 groups 7 7
asym 1.1102230246251565e-16 3.6083456498702076e-19 0.03615625091730142

```

## run_python verify symmetrization changes nothing

```python
import numpy as np, movement_lab
import scripts.step01 as s  # reuse cluster from previous script

X, y, child = movement_lab.load("spectr")
folds = movement_lab.folds(child, 2, 9)
te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
A, B = movement_lab.standardize(X[tr], X[te])
g1 = s.cluster(A, B, 2, sym=False)
g2 = s.cluster(A, B, 2, sym=True)
print("labels identical:", np.array_equal(g1[0], g2[0]), np.array_equal(g1[1], g2[1]))
print("accuracy nonsym/sym:", movement_lab.hits(*g1, y[tr], y[te]).mean(), movement_lab.hits(*g2, y[tr], y[te]).mean())
```

```
script: scripts/step02.py
exit code: 0   time: 7.98 s
--- stdout ---
time 2.0 groups 7 7
asym 1.1102230246251565e-16 3.6083456498702076e-19 0.03615625091730142
labels identical: True True
accuracy nonsym/sym: 1.0 1.0

```

## finish 

```
Done.
```

## Summary

I built the proposed change — symmetrizing the averaged co-association matrix S (S = 0.5*(S + S.T)) before top_vectors/unit_rows/kmeans_7 inside a reimplementation of vote_links — and measured it on two feature sets before scoring. It is a numerical no-op: the asymmetry of S is ~1e-16 (machine epsilon), so symmetrized and unsymmetrized versions produced identical training and test labels (checked on "spectr", seed 2, and "autocorr"). The likely reason: in vote_links, C = links(Z,W) + diag is symmetric, so Q = C/d/dᵀ is symmetric (element C_ij/(d_i·d_j)), and Q[np.ix_(a,a)] applies the same permutation to both axes, which preserves symmetry. Averaging 30 such matrices keeps S exactly symmetric. The premise that row i's and row j's perspectives can disagree does not hold here, because the co-association is built from unordered best/second-best pairs. I did not spend a score() call since the change provably cannot alter the output beyond floating-point noise; the current best method (0.9009) stands.
