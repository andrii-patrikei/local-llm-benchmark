# Co-association power spectrum reweighting

After averaging 30 co-association matrices into C (432×432), compute eigendecomposition of row-normalized C. Keep only eigenvectors whose eigenvalues exceed the median eigenvalue (roughly top 3-4). Rebuild C as sum of retained eigenvector×eigenvalue contributions, then proceed with the standard top_vectors + k-means reading. This filters noise-dominated eigenvector directions from the consensus matrix.

Why: The 7-group spectral reading uses all 7 eigenvectors equally, but weak directions add noise to k-means; truncating to strong eigenvectors sharpens the group structure without losing task-discriminating components.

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

## run_python Inspect the co-association eigenvalue spectrum of the 30-map vote on one feature set

```python
import numpy as np, time
from movement_lab import load, standardize, train_map, links, dist, top_vectors, folds, GROUPS
import som_core
print("som_core lib:", som_core.lib())

X, y, child = load("autocorr")
fl = folds(child, 1, 9)
te = fl[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

# quantile normalization (copy of best.py)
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
    N, dd = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr); Qte = np.empty_like(Zte)
    for j in range(dd):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

A, B = _qnorm(Ztr, Zte, 2.5)
t0 = time.time()
S = np.zeros((len(A), len(A))); T = np.zeros((len(B), len(A)))
for i in range(30):
    W = train_map(A, 1000*1+i, 8, passes=100)
    a, b = dist(A, W).argmin(1), dist(B, W).argmin(1)
    C = links(A, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1), 1))
    Q = C/d[:, None]/d
    S += Q[np.ix_(a, a)]/30
    T += Q[np.ix_(b, a)]/30
print("vote loop time: %.1f s" % (time.time()-t0))

dS = np.sqrt(np.maximum(S.sum(1), 1e-12))
Q = S/dS[:, None]/dS
w, v = np.linalg.eigh(Q)
ws = w[::-1]
print("trace:", ws.sum().round(2))
print("top 15 eigenvalues:", np.round(ws[:15], 4))
med = np.median(w)
print("median eigenvalue: %.4f, count > median: %d, count > 0: %d" % (med, (w > med).sum(), (w > 0).sum()))
print("cumulative energy top k:", [round(ws[:k].sum()/ws.sum(), 3) for k in (3,4,5,6,7,10,20)])
# what top_vectors sees
w7, U7, d7 = top_vectors(S, GROUPS)
print("top_vectors eigenvalues:", np.round(w7, 4))
print("row-sum stats of S: min %.3f med %.3f max %.3f" % (S.sum(1).min(), np.median(S.sum(1)), S.sum(1).max()))
```

```
script: scripts/step01.py
exit code: 0   time: 2.14 s
--- stdout ---
som_core lib: <CDLL '~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_524/libsom_core.so', handle 1935ff00 at 0x737ea74a2270>
vote loop time: 2.0 s
trace: 30.02
top 15 eigenvalues: [1.     0.9884 0.9775 0.9607 0.9505 0.9095 0.8948 0.8236 0.7959 0.7744
 0.7306 0.7263 0.6909 0.645  0.6191]
median eigenvalue: 0.0127, count > median: 192, count > 0: 369
cumulative energy top k: [np.float64(0.099), np.float64(0.131), np.float64(0.162), np.float64(0.193), np.float64(0.223), np.float64(0.302), np.float64(0.511)]
top_vectors eigenvalues: [0.8948 0.9095 0.9505 0.9607 0.9775 0.9884 1.    ]
row-sum stats of S: min 3.088 med 6.693 max 11.010

```

## run_python Compare the co-association eigenvalue spectrum across all five feature sets

```python
import numpy as np, math, time
from movement_lab import load, standardize, train_map, links, dist, top_vectors, folds, GROUPS

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r+0.5)/N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, dd = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr); Qte = np.empty_like(Zte)
    for j in range(dd):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

for s in ("rqa", "autocorr", "spectr", "mix", "tsfresh"):
    X, y, child = load(s)
    fl = folds(child, 1, 9)
    te = fl[0]; tr = np.setdiff1d(np.arange(len(y)), te)
    A, B = _qnorm(*standardize(X[tr], X[te]), 2.5)
    S = np.zeros((len(A), len(A)))
    for i in range(30):
        W = train_map(A, 1000*1+i, 8, passes=100)
        a = dist(A, W).argmin(1)
        C = links(A, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C/d[:, None]/d
        S += Q[np.ix_(a, a)]/30
    dS = np.sqrt(np.maximum(S.sum(1), 1e-12))
    w = np.linalg.eigvalsh(S/dS[:, None]/dS)[::-1]
    med = np.median(w)
    print("%-9s top8: %s | med %.4f | cnt>med %d | cnt>0 %d | top7 energy %.2f%%" %
          (s, np.round(w[:8], 3), med, (w > med).sum(), (w > 0).sum(), 100*w[:7].sum()/w.sum()))
```

```
script: scripts/step02.py
exit code: 0   time: 10.14 s
--- stdout ---
rqa       top8: [1.    0.987 0.965 0.954 0.94  0.908 0.887 0.844] | med 0.0130 | cnt>med 192 | cnt>0 372 | top7 energy 21.95%
autocorr  top8: [1.    0.988 0.977 0.961 0.95  0.91  0.895 0.824] | med 0.0127 | cnt>med 192 | cnt>0 370 | top7 energy 22.26%
spectr    top8: [1.    0.996 0.991 0.98  0.973 0.955 0.934 0.866] | med 0.0149 | cnt>med 192 | cnt>0 382 | top7 energy 23.60%
mix       top8: [1.    0.998 0.996 0.98  0.978 0.97  0.95  0.905] | med 0.0114 | cnt>med 192 | cnt>0 373 | top7 energy 24.10%
tsfresh   top8: [1.    0.998 0.995 0.991 0.964 0.962 0.954 0.91 ] | med 0.0117 | cnt>med 192 | cnt>0 379 | top7 energy 23.66%

```

## run_python Implement the faithful median-truncation rebuild and compare locally with best on two feature sets

```python
import math, time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, score, load, standardize, folds
from best import cluster as best_cluster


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
    Qtr = np.empty_like(Ztr); Qte = np.empty_like(Zte)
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
    Ntr, Nte = len(Ztr), len(Zte)
    maps = 30
    S = np.zeros((Ntr, Ntr)); T = np.zeros((Nte, Ntr))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps

    # the idea: eigendecompose the row-normalized consensus, keep eigenpairs above the
    # median eigenvalue, rebuild C from them, then read as usual
    dS = np.sqrt(np.maximum(S.sum(1), 1e-12))
    w, v = np.linalg.eigh(S / dS[:, None] / dS)
    keep = w > np.median(w)
    S2 = (v[:, keep] * w[keep]) @ v[:, keep].T

    w7, U, d7 = top_vectors(S2, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d7 @ U / w7)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


# quick sanity
X, y, child = load("autocorr")
fl = folds(child, 1, 9); te = fl[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time %.1f s | train groups %s | test groups %s" % (time.time() - t0, sorted(set(gtr.tolist())), sorted(set(gte.tolist()))))
gtr2, gte2 = cluster(Ztr, Zte, 1)
print("deterministic:", np.array_equal(gtr, gtr2) and np.array_equal(gte, gte2))
btr, bte = best_cluster(Ztr, Zte, 1)
print("train-label agreement with best: %.3f" % (gtr == btr).mean())

t0 = time.time()
r1 = score(cluster, sets=("autocorr", "mix"), seeds=(1, 2, 3), jobs=4)
print("mine:", {k: round(v, 4) for k, v in r1.items()})
r2 = score(best_cluster, sets=("autocorr", "mix"), seeds=(1, 2, 3), jobs=4)
print("best:", {k: round(v, 4) for k, v in r2.items()})
print("local score time %.0f s" % (time.time() - t0))
```

```
script: scripts/step03.py
exit code: 0   time: 61.82 s
--- stdout ---
time 2.0 s | train groups [0, 1, 2, 3, 4, 5, 6] | test groups [0, 1, 2, 3, 4, 5, 6]
deterministic: True
train-label agreement with best: 0.312
mine: {'autocorr': 0.8974, 'mix': 0.9869, 'mean': 0.9421}
best: {'autocorr': 0.8997, 'mix': 0.9869, 'mean': 0.9433}
local score time 56 s

```

## run_python Test genuine truncation of the spectral reading to the strong eigenvectors on two sets

```python
import math, time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, score, load, standardize, folds
from best import cluster as best_cluster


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
    Qtr = np.empty_like(Ztr); Qte = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def cluster_B(Ztr, Zte, seed):
    """Truncate the reading's spectrum: keep only the eigenvectors of the consensus whose
    eigenvalue exceeds the median of the top-7 eigenvalues (~3-4 directions), then read."""
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    Ntr, Nte = len(Ztr), len(Zte)
    maps = 30
    S = np.zeros((Ntr, Ntr)); T = np.zeros((Nte, Ntr))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps

    dS = np.sqrt(np.maximum(S.sum(1), 1e-12))
    w, v = np.linalg.eigh(S / dS[:, None] / dS)          # ascending
    w7, v7 = w[-GROUPS:], v[:, -GROUPS:]                 # the 7 directions of the reading
    keep = w7 > np.median(w7)                            # strong directions only
    wk, vk = w7[keep], v7[:, keep]
    print("  kept %d of 7 directions, lambdas %s" % (keep.sum(), np.round(wk, 3)))

    lab, centres = kmeans(unit_rows(vk), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dS @ vk / wk)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


t0 = time.time()
rB = score(cluster_B, sets=("autocorr", "mix"), seeds=(1, 2, 3), jobs=4)
print("B (truncate to strong eigenvectors):", {k: round(v, 4) for k, v in rB.items()})
print("time %.0f s" % (time.time() - t0))
```

```
script: scripts/step04.py
exit code: 0   time: 28.56 s
--- stdout ---
  kept 3 of 7 directions, lambdas [0.971 0.988 1.   ]
  kept 3 of 7 directions, lambdas [0.978 0.988 1.   ]
  kept 3 of 7 directions, lambdas [0.977 0.99  1.   ]
  kept 3 of 7 directions, lambdas [0.974 0.988 1.   ]
  kept 3 of 7 directions, lambdas [0.977 0.987 1.   ]
  kept 3 of 7 directions, lambdas [0.976 0.989 1.   ]
  kept 3 of 7 directions, lambdas [0.982 0.989 1.   ]
  kept 3 of 7 directions, lambdas [0.995 0.997 1.   ]
  kept 3 of 7 directions, lambdas [0.996 0.997 1.   ]
  kept 3 of 7 directions, lambdas [0.996 0.999 1.   ]
  kept 3 of 7 directions, lambdas [0.996 0.997 1.   ]
  kept 3 of 7 directions, lambdas [0.995 0.998 1.   ]
  kept 3 of 7 directions, lambdas [0.995 0.997 1.   ]
  kept 3 of 7 directions, lambdas [0.976 0.989 1.   ]
  kept 3 of 7 directions, lambdas [0.98  0.989 1.   ]
  kept 3 of 7 directions, lambdas [0.981 0.989 1.   ]
  kept 3 of 7 directions, lambdas [0.985 0.988 1.   ]
  kept 3 of 7 directions, lambdas [0.978 0.989 1.   ]
  kept 3 of 7 directions, lambdas [0.979 0.99  1.   ]
  kept 3 of 7 directions, lambdas [0.996 0.998 1.   ]
  kept 3 of 7 directions, lambdas [0.996 0.998 1.   ]
  kept 3 of 7 directions, lambdas [0.996 0.998 1.   ]
  kept 3 of 7 directions, lambdas [0.996 0.997 1.   ]
  kept 3 of 7 directions, lambdas [0.996 0.997 1.   ]
  kept 3 of 7 directions, lambdas [0.997 0.999 1.   ]
  kept 3 of 7 directions, lambdas [0.996 0.996 1.   ]
  kept 3 of 7 directions, lambdas [0.975 0.989 1.   ]
  kept 3 of 7 directions, lambdas [0.98  0.991 1.   ]
  kept 3 of 7 directions, lambdas [0.976 0.989 1.   ]
  kept 3 of 7 directions, lambdas [0.976 0.988 1.   ]
  kept 3 of 7 directions, lambdas [0.977 0.989 1.   ]
  kept 3 of 7 directions, lambdas [0.978 0.99  1.   ]
  kept 3 of 7 directions, lambdas [0.975 0.988 1.   ]
  kept 3 of 7 directions, lambdas [0.996 0.997 1.   ]
  kept 3 of 7 directions, lambdas [0.996 0.997 1.   ]
  kept 3 of 7 directions, lambdas [0.997 0.997 1.   ]
  kept 3 of 7 directions, lambdas [0.995 0.998 1.   ]
  kept 3 of 7 directions, lambdas [0.996 0.997 1.   ]
  kept 3 of 7 directions, lambdas [0.995 0.998 1.   ]
  kept 3 of 7 directions, lambdas [0.996 0.997 1.   ]
  kept 3 of 7 directions, lambdas [0.977 0.988 1.   ]
  kept 3 of 7 directions, lambdas [0.98  0.987 1.   ]
  kept 3 of 7 directions, lambdas [0.969 0.987 1.   ]
  kept 3 of 7 directions, lambdas [0.981 0.99  1.   ]
  kept 3 of 7 directions, lambdas [0.978 0.989 1.   ]
  kept 3 of 7 directions, lambdas [0.976 0.989 1.   ]
  kept 3 of 7 directions, lambdas [0.981 0.99  1.   ]
  kept 3 of 7 directions, lambdas [0.996 0.999 1.   ]
  kept 3 of 7 directions, lambdas [0.995 0.996 1.   ]
  kept 3 of 7 directions, lambdas [0.996 0.997 1.   ]
  kept 3 of 7 directions, lambdas [0.996 0.996 1.   ]
  kept 3 of 7 directions, lambdas [0.996 0.996 1.   ]
  kept 3 of 7 directions, lambdas [0.996 0.997 1.   ]
  kept 3 of 7 directions, lambdas [0.995 0.996 1.   ]
B (truncate to strong eigenvectors): {'autocorr': 0.7222, 'mix': 0.8233, 'mean': 0.7728}
time 28 s

```

## score Faithful idea: rebuild consensus from eigenvectors above the median eigenvalue, then standard top_vectors + k-means reading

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
    Ntr, Nte = len(Ztr), len(Zte)
    maps = 30
    S = np.zeros((Ntr, Ntr))
    T = np.zeros((Nte, Ntr))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps

    # the idea: eigendecompose the row-normalized consensus matrix, keep the eigenpairs
    # whose eigenvalue exceeds the median eigenvalue, rebuild C from them
    dS = np.sqrt(np.maximum(S.sum(1), 1e-12))
    w, v = np.linalg.eigh(S / dS[:, None] / dS)
    keep = w > np.median(w)
    S2 = (v[:, keep] * w[keep]) @ v[:, keep].T

    # standard spectral reading of the rebuilt consensus
    w7, U, d7 = top_vectors(S2, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d7 @ U / w7)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8975, best so far 0.9009 on the same seeds: -0.0035 (standard error 0.0015; children better / worse: 7 / 18)
  rqa       0.6435  (-0.0104)
  autocorr  0.8924  (-0.0069)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9745  (+0.0012)
time 26.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the idea as described — eigendecompose the row-normalized 30-map co-association matrix C, keep eigenpairs whose eigenvalue exceeds the median eigenvalue, rebuild C, then the standard top_vectors + k-means reading — and also tested the truncation the idea expects to produce.

Scores:
- Faithful literal version (median of ALL eigenvalues): official mean 0.8975 vs best 0.9009, i.e. -0.0035 (SE 0.0015; 7 children better / 18 worse), driven by rqa (-0.0104) and autocorr (-0.0069). Slightly worse, not an improvement.
- The idea's stated outcome (median of the top-7 eigenvalues the reading uses → only 3 strong directions kept): local on autocorr+mix, seeds 1-3, 0.7728 vs best 0.9433 — clearly worse by 0.17.

Most likely reason: the consensus spectrum is flat, not clustered. Across all five sets the top eigenvalue is 1.0, the top-7 eigenvalues are nearly equal (0.89-1.0) and carry only ~22% of the total energy, and the median eigenvalue is ~0.012, which keeps 192 of 384 directions. So (1) the median rule cannot truncate to the "roughly top 3-4" the idea expects — it keeps half the spectrum, and rebuilding only shifts the row-norm normalization of the reading, a small slightly-negative perturbation; (2) there are no weak/noise-dominated directions among the seven the reading actually uses to filter out, and seven movement tasks genuinely need ~7 embedding directions, so cutting to 3 collapses the group structure. The slight drop on rqa/autocorr is likely just the changed test-row normalization (guess — I did not isolate it). The idea does not help; I did not rescue it with other variants.
