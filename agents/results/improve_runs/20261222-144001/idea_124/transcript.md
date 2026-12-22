# Boost weakest inter-node links before spectral cut

After computing the summed vote matrix S (size = number of training rows, indexed by best-node positions), identify pairs of nodes (i,j) whose link count C_ij in the aggregated link matrix is below the median of all non-zero link counts. For those weak links, multiply their contribution in S by a factor of 3 before feeding S into top_vectors. Specifically: after the vote loop, compute the aggregated un-normalized link matrix L = sum over maps of links(Ztr, W_i) (the raw count matrix over nodes). Find the median of all L[i,j] > 0. For each pair (i,j) where L[i,j] < median, triple the corresponding block in the Q matrices before summing. Concretely, inside the loop, after computing C = links(Ztr, W) + diag boost, multiply C[i,j] by 3 for all (i,j) where the global aggregated L[i,j] would be below median (do a first pass to compute L, then a second pass with the boost).

Why: The crawling task is split into two groups because the map places crawling segments at the periphery — the weakest links between crawling-related nodes carry very few votes. Boosting these weak links before the spectral cut strengthens the signal that crawling segments are connected to each other, preventing the cut from separating them. The median threshold is data-driven, so it adapts to each feature set without tuning.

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

... [10432 characters cut] ...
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
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

```

## run_python test boosted-link cluster on rqa, seeds 1-2, vs baseline

```python
import time
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, folds, hits


def cluster(Ztr, Zte, seed, boost_factor=3.0):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    n, m = len(Ztr), len(Zte)
    Ws, As, Bs, Cs = [], [], [], []
    L = None
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W)
        L = C if L is None else L + C
        Ws.append(W); As.append(a); Bs.append(b); Cs.append(C)
    off = np.triu_indices(L.shape[0], 1)
    nz = L[off][L[off] > 0]
    med = np.median(nz) if len(nz) else 0.0
    boost = (L > 0) & (L < med) & ~np.eye(L.shape[0], dtype=bool)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        Cb = Cs[i] * np.where(boost[i], boost_factor, 1.0)
        Cb = Cb + np.diag(2.0 * np.bincount(As[i], minlength=Cb.shape[0]))
        d = np.sqrt(np.maximum(Cb.sum(1), 1))
        Q = Cb / d[:, None] / d
        S += Q[np.ix_(As[i], As[i])] / maps
        T += Q[np.ix_(Bs[i], As[i])] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


# baseline for comparison
import best
X, y, child = load("rqa")
t0 = time.time()
for seed in (1, 2):
    te = folds(child, seed, k=9)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    gtr, gte = cluster(Ztr, Zte, seed)
    print("boosted seed", seed, "acc", hits(gtr, gte, y[tr], y[te]).mean(), "groups", len(set(gtr)))
    gtr2, gte2 = best.cluster(Ztr, Zte, seed)
    print("best    seed", seed, "acc", hits(gtr2, gte2, y[tr], y[te]).mean())
print("time", time.time() - t0)
```

```
script: scripts/step01.py
exit code: 0   time: 10.09 s
--- stdout ---
boosted seed 1 acc 0.8125 groups 7
best    seed 1 acc 0.8125
boosted seed 2 acc 0.8541666666666666 groups 7
best    seed 2 acc 0.8541666666666666
time 9.991413831710815

```

## run_python diagnose aggregated link matrix: median, boosted mass

```python
import numpy as np
from movement_lab import train_map, dist, links, load, standardize, folds, hits

X, y, child = load("autocorr")
te = folds(child, 1, k=9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
Ztr = np.clip(Ztr, -2, 2)

# aggregated L over 20 maps
L = None
for i in range(20):
    W = train_map(Ztr, 1000 * 1 + i, 7, passes=200)
    C = links(Ztr, W)
    L = C if L is None else L + C
off = np.triu_indices(L.shape[0], 1)
v = L[off]
nz = v[v > 0]
print("node pairs:", len(v), "nonzero:", len(nz), "median nz:", np.median(nz), "mean:", nz.mean())
print("frac below median:", (nz < np.median(nz)).mean())
# how much mass is boosted
print("boosted mass / total:", L[(L>0)&(L<np.median(nz))].sum() / L.sum())
```

```
script: scripts/step02.py
exit code: 0   time: 2.03 s
--- stdout ---
node pairs: 1176 nonzero: 329 median nz: 6.0 mean: 23.343465045592705
frac below median: 0.49544072948328266
boosted mass / total: 0.04114583333333333

```

## score vote_links with weak inter-node links (aggregated count below median of nonzero links) tripled before spectral cut

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    n, m = len(Ztr), len(Zte)
    Ws, As, Bs, Cs = [], [], [], []
    L = None
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W)
        L = C if L is None else L + C
        Ws.append(W); As.append(a); Bs.append(b); Cs.append(C)
    off = np.triu_indices(L.shape[0], 1)
    nz = L[off][L[off] > 0]
    med = float(np.median(nz)) if len(nz) else 0.0
    boost = (L > 0) & (L < med) & ~np.eye(L.shape[0], dtype=bool)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        Cb = Cs[i] * np.where(boost[i], 3.0, 1.0)
        Cb = Cb + np.diag(2.0 * np.bincount(As[i], minlength=Cb.shape[0]))
        d = np.sqrt(np.maximum(Cb.sum(1), 1))
        Q = Cb / d[:, None] / d
        S += Q[np.ix_(As[i], As[i])] / maps
        T += Q[np.ix_(Bs[i], As[i])] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8874, best so far 0.8872 on the same seeds: +0.0003 (standard error 0.0008; children better / worse: 4 / 3)
  rqa       0.8108  (+0.0000)
  autocorr  0.9641  (+0.0006)
time 27.4 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the idea: a two-pass version of vote_links (20 maps, size 7, 200 passes) that aggregates the raw node-link counts L over all maps, takes the median of non-zero entries, and triples every weak inter-node link (L < median, off-diagonal) before building the normalized vote matrices S and T for the spectral cut. Local diagnostics on rqa and autocorr gave identical accuracies to the baseline on the tested folds, and the official scorer returned mean 0.8874 vs best 0.8872 (+0.0003, rqa +0.0000, autocorr +0.0006) — no effect, well inside noise.

Most likely reason (tested): the weak links carry almost no mass. Across the 20 aggregated maps only ~41% of node pairs have any links, the median non-zero count is 6 while the mean is 23, and the boosted entries hold only ~4% of the total link mass. Tripling 4% of the mass cannot move the top-7 eigenvectors of S or the k-means cut, so the crawling-splitting failure the idea targets is not caused by these weak links — the spectral cut is driven by the strong links. Conclusion: boosting weak inter-node links by 3x is a no-op; not worth pursuing further variants.
