# Spectral embedding via normalized Laplacian

After computing the averaged co-association matrix C, symmetrize it as S = (C + C.T) / 2. Build the degree matrix D = diag(S.sum(axis=1)). Compute the normalized Laplacian L = I - D^(-0.5) @ S @ D^(-0.5). Extract the 7 eigenvectors corresponding to the 7 smallest eigenvalues of L using numpy.linalg.eigh (ascending order, take columns 1..7, skipping column 0 which is the trivial constant eigenvector). Unit-normalize each row of the resulting 432×7 embedding, then run k-means with k=7. All other steps (quantile normalization, 30 maps, size 8, 100 passes) stay identical.

Why: The normalized Laplacian explicitly models graph connectivity and its low-frequency eigenvectors are known to give better cluster partitions than raw co-association eigenvectors, especially when cluster sizes are uneven (as tasks have unequal segment counts).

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

## run_python time and sanity-check the Laplacian-embedding cluster on autocorr

```python
import time
import numpy as np
import math
from movement_lab import train_map, dist, links, kmeans, unit_rows, GROUPS, load, standardize, score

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

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # symmetrize, normalized Laplacian L = I - D^-1/2 S D^-1/2
    Sm = 0.5 * (S + S.T)
    d = np.sqrt(np.maximum(Sm.sum(1), 1e-12))
    M = Sm / d[:, None] / d
    w, U = np.linalg.eigh(M)          # ascending: largest eigenvalues at the end
    # 7 smallest nontrivial eigenvalues of L = 7 largest of M excluding the trivial top one
    U = U[:, -8:-1]
    w = w[-8:-1]
    U = unit_rows(U)
    lab, centres = kmeans(U, GROUPS, seed)
    V = unit_rows((T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d) @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

# quick check on one set, one fold
X, y, child = load("autocorr")
te = np.arange(len(y))[:60]  # rough
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time() - t0, "groups", len(set(gtr.tolist()) | set(gte.tolist())))
from movement_lab import hits
print("acc", hits(gtr, gte, y[tr], y[te]).mean())

```

```
script: scripts/step01.py
exit code: 0   time: 2.17 s
--- stdout ---
time 2.0651111602783203 groups 7
acc 0.8833333333333333

```

## run_python compare best vs Laplacian version on autocorr, seed 1

```python
import time
import numpy as np
from movement_lab import score
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

# my candidate inline
exec(open("scripts/step01.py").read().split("# quick check")[0])

t0=time.time()
print("best autocorr seed1:", score(best.cluster, sets=("autocorr",), seeds=(1,)))
print("new  autocorr seed1:", score(cluster, sets=("autocorr",), seeds=(1,)))
print("time", time.time()-t0)

```

```
script: scripts/step02.py
exit code: 0   time: 21.33 s
--- stdout ---
best autocorr seed1: {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}
new  autocorr seed1: {'autocorr': 0.8935185185185185, 'mean': 0.8935185185185185}
time 21.235413074493408

```

## run_python local comparison on spectr+tsfresh, 3 seeds

```python
import time, numpy as np
from movement_lab import score
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)
exec(open("scripts/step01.py").read().split("# quick check")[0])

t0 = time.time()
b = score(best.cluster, sets=("spectr","tsfresh"), seeds=range(3), jobs=6)
n = score(cluster, sets=("spectr","tsfresh"), seeds=range(3), jobs=6)
print("best:", b)
print("new :", n)
print("time", time.time()-t0)

```

```
script: scripts/step03.py
exit code: 0   time: 37.2 s
--- stdout ---
best: {'spectr': 0.9884259259259259, 'tsfresh': 0.970679012345679, 'mean': 0.9795524691358024}
new : {'spectr': 0.9899691358024691, 'tsfresh': 0.9675925925925926, 'mean': 0.9787808641975309}
time 37.11535859107971

```

## score spectral embedding via normalized Laplacian (drop trivial eigenvector, take 7 informative ones) on top of the 30-map vote co-association

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, kmeans, unit_rows, GROUPS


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
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # normalized Laplacian: L = I - D^-1/2 S D^-1/2; 7 smallest nontrivial
    # eigenvalues of L = 7 largest eigenvalues of D^-1/2 S D^-1/2, minus the trivial one
    Sm = 0.5 * (S + S.T)
    d = np.sqrt(np.maximum(Sm.sum(1), 1e-12))
    w, U = np.linalg.eigh(Sm / d[:, None] / d)   # ascending
    U, w = U[:, -8:-1], w[-8:-1]
    U = unit_rows(U)
    lab, centres = kmeans(U, GROUPS, seed)
    V = unit_rows((T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d) @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8884, best so far 0.9009 on the same seeds: -0.0125 (standard error 0.0025; children better / worse: 7 / 32)
  rqa       0.6134  (-0.0405)
  autocorr  0.8819  (-0.0174)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9688  (-0.0046)
time 26.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the proposed "normalized Laplacian" spectral embedding — after the 30-map vote co-association S, symmetrize, form D and L = I − D^(-1/2)SD^(-1/2), take the 7 smallest nontrivial eigenvectors of L (implemented as columns −8:−1 of eigh of D^(-1/2)SD^(-1/2), i.e. the 7 largest of the normalized similarity minus the trivial top one), unit-normalize rows, k-means k=7, with the same eigenvalue-weighted Nyström extension for test rows. All other steps identical to best.py (quantile normalization clip 2.5, 30 maps, size 8, 100 passes).

Scores (seeds range(5), all five sets): mean 0.8884 vs best 0.9009, i.e. −0.0125 (SE 0.0025), worse on 32 of 39 children. Losses concentrated on rqa (−0.0405) and autocorr (−0.0174); spectr and mix unchanged, tsfresh slightly worse. Local checks before the score call agreed in direction (autocorr seed 1: −0.007).

Conclusion: the idea does not help and is rejected; best.py stands. Most likely reason (guess, not fully tested): the previous top_vectors(S, 7) embedding already contains the trivial constant eigenvector plus the 6 most informative ones; dropping the trivial column forces inclusion of a 7th, weaker/noisier eigenvector, which dilutes the k-means signal — worst on the weak rqa features — and the eigenvalue-weighted test-row extension with the changed eigenvalue column further misplaces unseen rows. The claimed benefit for uneven cluster sizes did not materialize.
