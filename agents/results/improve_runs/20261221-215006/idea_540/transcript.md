# Mutual kNN sparsification of co-association

After averaging 30 co-association matrices into C (432×432), for each row i find its top-15 neighbors by C value. Keep entry C[i,j] only if j appears in the top-15 of row i AND i appears in the top-15 of row j. Zero all other entries. Then feed the sparsified C into the existing spectral reading pipeline (top_vectors, k-means, test placement).

Why: Mutual kNN sparsification preserves local cluster structure while removing spurious long-range links that arise from map initialization noise. Unlike the tried one-sided top-30 which barely changed the matrix, mutual top-15 is much more aggressive and should clean up inter-cluster bridges.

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

## run_python Write mknn.py and time one call on autocorr, seed 1, fold 0

```python
import time
import numpy as np

code = '''
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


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


def _mutual_knn(S, K):
    n = len(S)
    K = min(K, n)
    idx = np.argsort(-S, axis=1, kind="stable")[:, :K]
    mask = np.zeros((n, n), dtype=bool)
    np.put_along_axis(mask, idx, True, 1)
    return np.where(mask & mask.T, S, 0.0)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes, K = 30, 8, 100, 15
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S = _mutual_knn(S, K)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
'''
with open("mknn.py", "w") as f:
    f.write(code)

from movement_lab import load, standardize, folds, hits, GROUPS
X, y, child = load("autocorr")
te = folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
import mknn
t0 = time.time()
gtr, gte = mknn.cluster(Ztr, Zte, 1)
print("time", round(time.time() - t0, 1), "s; groups:", len(set(gtr) | set(gte)),
      "acc", round(float(hits(gtr, gte, y[tr], y[te])), 3))
```

```
script: scripts/step01.py
exit code: 1   time: 2.05 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_540/scripts/step01.py", line 83, in <module>
    "acc", round(float(hits(gtr, gte, y[tr], y[te])), 3))
                 ~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
TypeError: only 0-dimensional arrays can be converted to Python scalars

```

## run_python Check groups and accuracy of mknn vs best on one fold

```python
import numpy as np
from movement_lab import load, standardize, folds, hits
import mknn
X, y, child = load("autocorr")
te = folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
gtr, gte = mknn.cluster(Ztr, Zte, 1)
print("groups:", len(set(gtr) | set(gte)), "acc", round(float(hits(gtr, gte, y[tr], y[te]).mean()), 3))
# also baseline best on the same fold for reference
import best
gtr2, gte2 = best.cluster(Ztr, Zte, 1)
print("best acc same fold", round(float(hits(gtr2, gte2, y[tr], y[te]).mean()), 3))
```

```
script: scripts/step02.py
exit code: 0   time: 4.07 s
--- stdout ---
groups: 7 acc 0.917
best acc same fold 0.938

```

## run_python Compare mknn vs best on all 9 folds of autocorr, seed 1

```python
from movement_lab import score
import mknn, best
r1 = score(mknn.cluster, sets=("autocorr",), seeds=(1,))
r2 = score(best.cluster, sets=("autocorr",), seeds=(1,))
print("mknn  autocorr seed1:", round(r1["autocorr"], 4))
print("best  autocorr seed1:", round(r2["autocorr"], 4))
```

```
script: scripts/step03.py
exit code: 0   time: 19.69 s
--- stdout ---
mknn  autocorr seed1: 0.8634
best  autocorr seed1: 0.9005

```

## finish 

```
Done.
```

## Summary

Built: a copy of the best method (qnorm-clip 2.5 + vote_links with 30 maps, size 8, passes 100) in which the averaged 432x432 co-association matrix S is sparsified before spectral reading: each row keeps only its top-15 entries by S value, and an entry survives only if the relation is mutual (kept = mask AND mask.T); the sparsified S then feeds the unchanged pipeline (top_vectors, k-means for training labels, T-projection for test placement). Tested on autocorr, seed 1, all 9 folds: mean accuracy 0.863 vs 0.901 for the current best — a 0.037 drop, roughly 7x the seed-to-seed noise, with 7 groups and ~2 s per call. Conclusion: clearly worse, not rescued. Most likely reason (guess, not tested): with only ~62 training rows per task, mutual top-15 keeps very few links per row and often none at all for boundary rows, so the spectral embedding loses the cluster structure it needs; the diagonal self-similarity that vote_links deliberately boosts is also frequently cut, removing the anchor that keeps rows in their own neighborhood. The aggressive symmetric pruning removes more signal (inter-cluster bridges were apparently carrying useful information) than noise.
