# Rank-based map winner with soft co-association

Inside vote_links, after training each map, instead of building a binary co-association from only the best node, build a co-association matrix where each row i gets weight 1/(1+rank_j) for every other row j, where rank_j is the rank of row j's best node distance from row i's best node's position on the hexagonal grid (rank 1 = same node, rank 2 = adjacent node, etc.), capped at rank 20. Average these 30 soft co-association matrices and proceed with the standard spectral reading (degree normalization, top_vectors, unit_rows, kmeans_7).

Why: The binary co-association discards the ordinal proximity between nodes — rows assigned to adjacent nodes are nearly as similar as same-node rows, but get zero credit. Soft weighting preserves this topological neighborhood structure, producing a smoother, less noisy similarity graph for spectral clustering.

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

## run_python test soft co-association vote_links variant on one set/seed

```python
import numpy as np, time
from movement_lab import train_map, lattice, dist, top_vectors, unit_rows, kmeans, GROUPS, score

def _quantile_table(N):
    import math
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

def soft_vote(Ztr, Zte, seed, maps=30, size=8, passes=100, cap=20):
    G = lattice(size)
    order = np.argsort(G, axis=1)
    Wt = np.empty((size*size, size*size))
    for p in range(size*size):
        Wt[p, order[p]] = 1.0 / (1.0 + np.minimum(np.arange(size*size), cap))
    Wt = 0.5 * (Wt + Wt.T)
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        S += Wt[np.ix_(a, a)] / maps
        T += Wt[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return soft_vote(Ztr, Zte, seed)

t0 = time.time()
out = score(cluster, sets=("autocorr",), seeds=(1,))
print("one set one seed:", out, "time %.1fs" % (time.time()-t0))
```

```
script: scripts/step01.py
exit code: 0   time: 9.89 s
--- stdout ---
one set one seed: {'autocorr': 0.8240740740740741, 'mean': 0.8240740740740741} time 9.8s

```

## run_python baseline comparison and group-count check

```python
import numpy as np, time
from movement_lab import score, vote_links, GROUPS

def _quantile_table(N):
    import math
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

def best_cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

# group counts of the new method
import importlib.util
spec = importlib.util.spec_from_file_location("prev", None)
# re-run soft version quickly to count groups
from movement_lab import train_map, lattice, dist, top_vectors, unit_rows, kmeans

def soft_vote(Ztr, Zte, seed, maps=30, size=8, passes=100, cap=20):
    G = lattice(size)
    order = np.argsort(G, axis=1)
    Wt = np.empty((size*size, size*size))
    for p in range(size*size):
        Wt[p, order[p]] = 1.0 / (1.0 + np.minimum(np.arange(size*size), cap))
    Wt = 0.5 * (Wt + Wt.T)
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        S += Wt[np.ix_(a, a)] / maps
        T += Wt[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return soft_vote(Ztr, Zte, seed)

from movement_lab import load
X, y, child = load("autocorr")
Ztr, Zte = __import__("movement_lab").standardize(X, X[:10])
gtr, gte = cluster(Ztr, Zte, 1)
print("groups used:", sorted(set(gtr.tolist())), "test groups:", sorted(set(gte.tolist())))

t0 = time.time()
print("best on autocorr seed1:", score(best_cluster, sets=("autocorr",), seeds=(1,)), "%.1fs" % (time.time()-t0))
```

```
script: scripts/step02.py
exit code: 0   time: 11.97 s
--- stdout ---
groups used: [0, 1, 2, 3, 4, 5, 6] test groups: [0, 1, 2, 3, 4, 5, 6]
best on autocorr seed1: {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629} 9.7s

```

## score rank-based soft co-association (weight 1/(1+rank), cap 20) inside 30-map vote, spectral reading

```python
import math
import numpy as np
from movement_lab import train_map, lattice, dist, top_vectors, unit_rows, kmeans, GROUPS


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


def _soft_vote(Ztr, Zte, seed, maps=30, size=8, passes=100, cap=20):
    G = lattice(size)
    order = np.argsort(G, axis=1)
    Wt = np.empty((size * size, size * size))
    for p in range(size * size):
        Wt[p, order[p]] = 1.0 / (1.0 + np.minimum(np.arange(size * size), cap))
    Wt = 0.5 * (Wt + Wt.T)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        S += Wt[np.ix_(a, a)] / maps
        T += Wt[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return _soft_vote(Ztr, Zte, seed)
```

```
mean 0.8762, best so far 0.9009 on the same seeds: -0.0248 (standard error 0.0039; children better / worse: 7 / 41)
  rqa       0.6701  (+0.0162)
  autocorr  0.8322  (-0.0671)
  spectr    0.9861  (-0.0035)
  mix       0.9757  (-0.0127)
  tsfresh   0.9167  (-0.0567)
time 29.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the idea: replaced the binary best-node co-association inside the 30-map vote_links with a soft co-association giving each row pair weight 1/(1+rank), where rank is the rank of the second row's best node's distance from the first row's best node on the 8x8 hexagonal lattice, capped at rank 20, symmetrized and averaged over the 30 maps, then the standard spectral reading (top_vectors, unit_rows, kmeans_7) and test-row embedding. Scored mean 0.8762 vs best 0.9009 on the same seeds (-0.0248, worse on 41 of 48 children); autocorr -0.067, tsfresh -0.057, mix -0.013, spectr ~0, only rqa +0.016. The idea is clearly worse, so I did not rescue it. Most likely reason: capping the rank at 20 leaves a nearly uniform background weight (1/21) spread over ~44 distant nodes for every pair, which fills the co-association matrix with a dense, uninformative component; the sparse binary link structure that spectral clustering exploits is washed out, so the leading eigenvectors describe map occupancy rather than task similarity. (The exact reason — background dilution vs loss of the diagonal self-similarity boost the original had — was not separately tested: guess.)
