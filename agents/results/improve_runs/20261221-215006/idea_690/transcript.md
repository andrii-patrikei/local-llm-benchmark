# Larger spectral embedding with normalized cut

After the 30 maps produce the averaged co-association matrix C (432×432), symmetrize as S = 0.5*(C + C^T). Instead of top_vectors with k=7, compute top_vectors with k=15 eigenvectors. Then instead of k-means on the unit-normalized eigenvectors, use a greedy normalized-cut-like approach: initialize 7 centroids by picking 7 rows maximally spread apart in the 15-dim space (farthest-point sampling), then assign each row to the nearest centroid, and reassign iteratively until stable. For test rows, project into the 15-dim embedding and assign to nearest training centroid.

Why: Using 15 eigenvectors instead of 7 captures more sub-structure in the co-association graph, and farthest-point initialization avoids k-means random-seed sensitivity. The richer embedding should separate borderline segments that the 7-dim embedding merges.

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

## run_python Run the k=15 + farthest-point version on autocorr, seed 1, fold 0

```python
import time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, GROUPS, standardize, load

K = 15

def _embed(S, T, k=K):
    Sm = 0.5 * (S + S.T)
    w, U, d = top_vectors(Sm, k)
    E = unit_rows(U)
    mu = E.mean(0)
    cidx = [int(((E - mu) ** 2).sum(1).argmax())]
    while len(cidx) < GROUPS:
        dm = ((E[:, None] - E[cidx][None]) ** 2).sum(2).min(1)
        cidx.append(int(dm.argmax()))
    C = E[cidx].copy()
    for _ in range(200):
        lab = ((E[:, None] - C[None]) ** 2).sum(2).argmin(1)
        newC = np.stack([E[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(GROUPS)])
        if np.array_equal(newC, C):
            break
        C = newC
    for j in range(GROUPS):
        if not (lab == j).any():
            dm = ((E[:, None] - C[None]) ** 2).sum(2).min(1)
            lab[int(dm.argmax())] = j
    Tn = T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d
    V = unit_rows(Tn @ U / w)
    return lab, V, C

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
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
    lab, V, C = _embed(S, T)
    gte = ((V[:, None] - C[None]) ** 2).sum(2).argmin(1)
    return lab, gte

X, y, child = load("autocorr")
from movement_lab import folds
te = folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time() - t0, 1), "groups tr", len(set(gtr)), "groups te", len(set(gte)))
from movement_lab import hits
print("acc", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 1.9 s
--- stdout ---
time 1.8 groups tr 7 groups te 7
acc 0.6458333333333334

```

## run_python Baseline vote_links accuracy on 3 folds of autocorr seed 1

```python
import time
import numpy as np
from movement_lab import vote_links, standardize, load, folds, hits

X, y, child = load("autocorr")
for fold_i in range(3):
    te = folds(child, 1)[fold_i]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    gtr, gte = vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100)
    print("fold", fold_i, "baseline acc", round(hits(gtr, gte, y[tr], y[te]).mean(), 4))
```

```
script: scripts/step02.py
exit code: 0   time: 5.74 s
--- stdout ---
fold 0 baseline acc 0.9375
fold 1 baseline acc 0.9375
fold 2 baseline acc 0.9583

```

## run_python Compare k=15+FPS vs baseline on mix and rqa, seed 1, folds 0-2

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, GROUPS, standardize, load, folds, hits, vote_links

K = 15

def _embed(S, T, k=K):
    Sm = 0.5 * (S + S.T)
    w, U, d = top_vectors(Sm, k)
    E = unit_rows(U)
    mu = E.mean(0)
    cidx = [int(((E - mu) ** 2).sum(1).argmax())]
    while len(cidx) < GROUPS:
        dm = ((E[:, None] - E[cidx][None]) ** 2).sum(2).min(1)
        cidx.append(int(dm.argmax()))
    C = E[cidx].copy()
    for _ in range(200):
        lab = ((E[:, None] - C[None]) ** 2).sum(2).argmin(1)
        newC = np.stack([E[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(GROUPS)])
        if np.array_equal(newC, C):
            break
        C = newC
    Tn = T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d
    V = unit_rows(Tn @ U / w)
    return lab, V, C

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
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
    lab, V, C = _embed(S, T)
    return lab, ((V[:, None] - C[None]) ** 2).sum(2).argmin(1)

for name in ("mix", "rqa"):
    X, y, child = load(name)
    for fi in range(3):
        te = folds(child, 1)[fi]
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        a1 = hits(*cluster(Ztr, Zte, 1), y[tr], y[te]).mean()
        a0 = hits(*vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100), y[tr], y[te]).mean()
        print(name, "fold", fi, "new", round(a1, 4), "base", round(a0, 4))
```

```
script: scripts/step03.py
exit code: 0   time: 19.02 s
--- stdout ---
mix fold 0 new 0.9583 base 1.0
mix fold 1 new 0.9583 base 0.9583
mix fold 2 new 0.8958 base 0.9792
rqa fold 0 new 0.6042 base 0.6458
rqa fold 1 new 0.5 base 0.6458
rqa fold 2 new 0.5833 base 0.6458

```

## finish 

```
Done.
```

## Summary

Built the proposed method: the 30-map co-association accumulation of vote_links, symmetrized, then top_vectors with k=15 eigenvectors instead of 7, unit-normalized embedding, 7 centroids initialized by farthest-point sampling (start: row farthest from the embedding mean), iterated nearest-centroid assignment until stable, test rows projected into the 15-dim embedding and assigned to the nearest training centroid. Quick checks on three feature sets (seed 1, folds 0-2) show it is clearly worse than the baseline everywhere: autocorr 0.646 vs 0.938 on fold 0 (the other two folds not run, the drop is 0.29), mix 0.958/0.958/0.896 vs 1.000/0.958/0.979, rqa 0.604/0.500/0.583 vs 0.646/0.646/0.646. Most likely reason: in the 15-dim unit-normalized embedding, eigenvectors 8-15 carry mostly noise, and farthest-point sampling deliberately picks extreme/outlying rows (the features are heavy-tailed), so the centroids start at noise points and the resulting partition is dominated by outliers rather than task structure. The 7-eigenvector embedding plus k-means++ of the baseline is already at the point where extra dimensions add noise, not sub-structure. Not rescued with other ideas, per the instructions; finished without spending a score call since the single-set gap is far above the 0.005 noise level.
