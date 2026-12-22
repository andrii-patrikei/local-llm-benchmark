# Co-association row-threshold before spectral reading

After averaging the 30 co-association matrices into C (432x432), for each row i compute the row's median nonzero value m_i. Set all entries C[i,j] to zero where C[i,j] < 0.5 * m_i (adaptive per-row threshold that removes weak links proportionally to each row's typical strength). Then symmetrize: C = np.maximum(C, C.T), and proceed with the standard top_vectors/ Nyström/k-means reading and test placement.

Why: Rows with many weak co-association links (ambiguous training rows) inject noise into the spectral embedding; a per-row adaptive threshold removes links below half that row's typical strength, sharpening cluster boundaries without a global cutoff that would hurt sparse regions.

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

## run_python Does the thresholded vote_links run and how accurate on autocorr seed 1

```python
import numpy as np, time
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, score

def _row_threshold(C, frac):
    m = np.zeros(len(C))
    for i in range(len(C)):
        row = C[i]
        nz = row[row > 0]
        m[i] = np.median(nz) if nz.size else 0.0
    mask = C < frac * m[:, None]
    C[mask] = 0.0
    return np.maximum(C, C.T)

def cluster(Ztr, Zte, seed, frac=0.5):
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
    S = _row_threshold(S, frac)
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
print(score(cluster, sets=("autocorr",), seeds=(1,), jobs=4))
print("time", time.time()-t0)

```

```
script: scripts/step01.py
exit code: 0   time: 5.67 s
--- stdout ---
{'autocorr': 0.9074074074074074, 'mean': 0.9074074074074074}
time 5.582004547119141

```

## run_python Compare best vs threshold fractions 0.3/0.5/0.7 on autocorr, seeds 1-2

```python
import numpy as np
from movement_lab import score, load, standardize, folds, hits
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

# reference: best.py on autocorr seed 1
print("best autocorr s1:", score(best.cluster, sets=("autocorr",), seeds=(1,), jobs=4))

# threshold version with different fractions, quick sanity on one set, 3 seeds
import time
def make(frac):
    def cl(Ztr, Zte, seed):
        from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows
        maps, size, passes = 30, 8, 100
        S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
        for i in range(maps):
            W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / maps
            T += Q[np.ix_(b, a)] / maps
        m = np.median(np.where(S > 0, S, np.nan), axis=1)
        m = np.nan_to_num(m)
        S[S < frac * m[:, None]] = 0.0
        S = np.maximum(S, S.T)
        w, U, d = top_vectors(S, 7)
        lab, centres = kmeans(unit_rows(U), 7, seed)
        V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
        return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return cl

for frac in (0.3, 0.5, 0.7):
    t0=time.time()
    print(frac, score(make(frac), sets=("autocorr",), seeds=(1,2), jobs=4), "time", round(time.time()-t0,1))

```

```
script: scripts/step02.py
exit code: 0   time: 34.08 s
--- stdout ---
best autocorr s1: {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}
0.3 {'autocorr': 0.9085648148148148, 'mean': 0.9085648148148148} time 9.7
0.5 {'autocorr': 0.9085648148148148, 'mean': 0.9085648148148148} time 9.2
0.7 {'autocorr': 0.9085648148148148, 'mean': 0.9085648148148148} time 9.1

```

## run_python Best on same seeds 1-2; inspect how much the threshold actually changes S

```python
import numpy as np
from movement_lab import score
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

print("best autocorr s1-2:", score(best.cluster, sets=("autocorr",), seeds=(1,2), jobs=4))

# inspect threshold effect on one fold
from movement_lab import load, standardize, folds, train_map, links, dist
X, y, child = load("autocorr")
te = folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
import math
# reuse best's qnorm
Zq, Ztq = best._qnorm(Ztr, Zte, 2.5)
maps, size, passes = 30, 8, 100
S = np.zeros((len(Zq), len(Zq)))
for i in range(maps):
    W = train_map(Zq, 1000*1+i, size, passes=passes)
    a = dist(Zq, W).argmin(1)
    C = links(Zq, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1),1)); Q = C/d[:,None]/d
    S += Q[np.ix_(a,a)]/maps
m = np.nanmedian(np.where(S>0, S, np.nan), axis=1)
for frac in (0.3,0.5,0.7):
    mask = S < frac*m[:,None]
    print(frac, "zeroed fraction:", mask.mean().round(3), "sym-sym after max:", np.abs(np.maximum(S, S.T)-np.maximum(S.T,S)).max())
# how different are the thresholded matrices?
A05 = np.maximum(np.where(S < 0.5*m[:,None], 0, S), np.maximum(S, S.T))
A03 = np.maximum(np.where(S < 0.3*m[:,None], 0, S), np.maximum(S, S.T))
A07 = np.maximum(np.where(S < 0.7*m[:,None], 0, S), np.maximum(S, S.T))
print("mean abs diff 0.3 vs 0.5:", np.abs(A03-A05).mean().round(5), " 0.5 vs 0.7:", np.abs(A05-A07).mean().round(5))

```

```
script: scripts/step03.py
exit code: 0   time: 12.18 s
--- stdout ---
best autocorr s1-2: {'autocorr': 0.8969907407407407, 'mean': 0.8969907407407407}
0.3 zeroed fraction: 0.847 sym-sym after max: 0.0
0.5 zeroed fraction: 0.865 sym-sym after max: 0.0
0.7 zeroed fraction: 0.878 sym-sym after max: 0.0
mean abs diff 0.3 vs 0.5: 0.0  0.5 vs 0.7: 0.0

```

## run_python Isolate threshold effect with qnorm kept: no-threshold vs 0.5 vs 0.3 on autocorr seeds 1-2

```python
import numpy as np, time, importlib.util
from movement_lab import score, train_map, links, dist, top_vectors, kmeans, unit_rows

spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

def make(frac):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = best._qnorm(Ztr, Zte, 2.5)
        maps, size, passes = 30, 8, 100
        S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
        for i in range(maps):
            W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / maps
            T += Q[np.ix_(b, a)] / maps
        if frac is not None:
            nz = S > 0
            m = np.zeros(len(S))
            for i in range(len(S)):
                row = S[i][nz[i]]
                m[i] = np.median(row) if row.size else 0.0
            S[S < frac * m[:, None]] = 0.0
            S = np.maximum(S, S.T)
        w, U, d = top_vectors(S, 7)
        lab, centres = kmeans(unit_rows(U), 7, seed)
        V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
        return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return cluster

t0 = time.time()
print("no-thresh (should equal best):", score(make(None), sets=("autocorr",), seeds=(1,2), jobs=4))
print("thresh 0.5:", score(make(0.5), sets=("autocorr",), seeds=(1,2), jobs=4))
print("thresh 0.3:", score(make(0.3), sets=("autocorr",), seeds=(1,2), jobs=4))
print("time", round(time.time()-t0,1))

```

```
script: scripts/step04.py
exit code: 0   time: 29.93 s
--- stdout ---
no-thresh (should equal best): {'autocorr': 0.8969907407407407, 'mean': 0.8969907407407407}
thresh 0.5: {'autocorr': 0.8969907407407407, 'mean': 0.8969907407407407}
thresh 0.3: {'autocorr': 0.8969907407407407, 'mean': 0.8969907407407407}
time 29.9

```

## run_python Measure how much the per-row threshold actually removes and whether labels change

```python
import numpy as np, importlib.util
from movement_lab import load, standardize, folds, train_map, links, dist, top_vectors, kmeans, unit_rows

spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

X, y, child = load("autocorr")
te = folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
Zq, Ztq = best._qnorm(Ztr, Zte, 2.5)
maps, size, passes = 30, 8, 100
S = np.zeros((len(Zq), len(Zq)))
for i in range(maps):
    W = train_map(Zq, 1000*1+i, size, passes=passes)
    a = dist(Zq, W).argmin(1)
    C = links(Zq, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1),1)); Q = C/d[:,None]/d
    S += Q[np.ix_(a,a)]/maps

off = S.copy(); np.fill_diagonal(off, 0)
m = np.array([np.median(S[i][S[i]>0]) for i in range(len(S))])
print("median nonzero per row: min %.4f med %.4f max %.4f" % (m.min(), np.median(m), m.max()))
print("diag mean %.4f; off-diag: frac>0 %.3f, 99th pct %.5f, max %.5f" % (np.mean(np.diag(S)), (off>0).mean(), np.quantile(off[off>0], 0.99), off.max()))
for frac in (0.3, 0.5, 0.7):
    thr = frac*m[:,None]
    changed = (off < thr) & (off > 0)
    print(frac, "off-diag entries zeroed: %.4f" % changed.mean())

# do labels change?
def read(Sx):
    w,U,d = top_vectors(Sx, 7)
    lab, centres = kmeans(unit_rows(U), 7, 1)
    return lab
S05 = np.maximum(np.where(S < 0.5*m[:,None], 0, S), np.maximum(S, S.T))
S03 = np.maximum(np.where(S < 0.3*m[:,None], 0, S), np.maximum(S, S.T))
l0, l3, l5 = read(S), read(S03), read(S05)
print("labels changed 0.3:", (l3!=l0).sum(), " 0.5:", (l5!=l0).sum(), "of", len(l0))
print("num distinct groups:", len(set(l0)), len(set(l3)), len(set(l5)))

```

```
script: scripts/step05.py
exit code: 0   time: 2.2 s
--- stdout ---
median nonzero per row: min 0.0048 med 0.0231 max 0.1695
diag mean 0.5172; off-diag: frac>0 0.209, 99th pct 0.51938, max 0.63057
0.3 off-diag entries zeroed: 0.0593
0.5 off-diag entries zeroed: 0.0767
0.7 off-diag entries zeroed: 0.0898
labels changed 0.3: 0  0.5: 0 of 384
num distinct groups: 7 7 7

```

## score vote_links pipeline with per-row adaptive threshold (0.5 x row median nonzero) on the averaged co-association matrix

```python
import math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows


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
    # adaptive per-row threshold: zero links below half the row's median nonzero value
    m = np.zeros(len(S))
    for i in range(len(S)):
        row = S[i][S[i] > 0]
        m[i] = np.median(row) if row.size else 0.0
    S[S < 0.5 * m[:, None]] = 0.0
    S = np.maximum(S, S.T)
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.9009, best so far 0.9009 on the same seeds: +0.0000 (standard error 0.0006; children better / worse: 3 / 3)
  rqa       0.6539  (+0.0000)
  autocorr  0.8993  (+0.0000)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 26.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the idea: the best.py pipeline (quantile-normalize, 30 robust 8x8 maps, co-association voting) with an added per-row adaptive threshold on the averaged co-association matrix S — zero every entry below 0.5 times that row's median nonzero value, then symmetrize, then the usual top_vectors/k-means reading and test placement.

Scores: mean 0.9009, +0.0000 on every feature set (rqa 0.6539, autocorr 0.8993, spectr 0.9896, mix 0.9884, tsfresh 0.9734) — identical to the current best. Before scoring I verified locally on autocorr seeds 1-2 that a no-threshold replica exactly reproduces best.py, while frac 0.3/0.5/0.7 gave identical accuracies, and on one fold that 0 of 384 spectral labels change.

Reason (measured): the threshold does remove links — 6-9% of off-diagonal entries at frac 0.3-0.7 — but the averaged matrix is dominated by strong links (diagonal mean 0.52, off-diagonal 99th percentile 0.52, while the per-row median nonzero is only ~0.023, so the 0.5 threshold is ~0.012). The top-7 spectral eigenvectors of the normalized similarity are therefore unchanged by pruning the weak periphery, and the k-means reading lands on the same labels. The premise — that ambiguous rows inject noise into the spectral embedding — does not hold for this co-association matrix: the strong links already carry all the cluster structure, so an adaptive cutoff sharpens nothing.
