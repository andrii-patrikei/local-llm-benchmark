# Child-level quantile normalization

Replace the current row-level _qnorm with a per-child quantile normalization. Group the 432 training rows into 54 children (every 8 consecutive rows belong to one child, since each child gives 8 segments in a fixed order). For each feature column, normalize the 8 values within each child independently using the empirical CDF of those 8 values mapped through the Gaussian quantile table. Apply the same per-child transform to test rows (each test child has 8 segments). Clip at 2.5. Then feed into vote_links as before.

Why: Children differ in overall speed and movement style, creating a child-level offset that obscures the task signal. Per-child normalization removes this within-child nuisance variance, making task-discriminating differences relatively larger across children.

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

## run_python check child block structure, child vs task variance, and whether children are recoverable without order

```python
import numpy as np
from movement_lab import load, standardize, folds

for s in ("autocorr",):
    X, y, child = load(s)
    names = list(dict.fromkeys(child))
    # is child order contiguous?
    idx = np.array([names.index(c) for c in child])
    blocks = np.all(np.diff(idx) > 0)
    print(s, "contiguous child blocks:", blocks, "n rows:", len(y), "children:", len(names))
    # rows per child
    counts = np.bincount(idx)
    print("rows per child:", counts.min(), counts.max())
    Ztr, _ = standardize(X, X)
    # variance decomposition: between-child vs within-child per feature
    mu = Ztr.mean(0)
    cm = np.stack([Ztr[idx==i].mean(0) for i in range(len(names))])
    between = ((cm - mu)**2).sum(1).mean() * 27  # avg per-row between-child squared dist
    within = np.mean([((Ztr[idx==i]-cm[i])**2).sum(1).mean() for i in range(len(names))])
    print("mean sq dist between-child vs within-child:", between, within)
    # task variance within child (tasks vary within child!)
    # how well can kmeans recover children?
    from movement_lab import kmeans
    lab, C = kmeans(Ztr, 54, 1, starts=5)
    # match via best assignment
    from collections import Counter
    match = 0
    for i in range(54):
        rows = np.where(idx==i)[0]
        labs = Counter(lab[rows])
        match += max(labs.values())
    print("kmeans54 recovered child rows:", match, "/", len(y))
```

```
script: scripts/step01.py
exit code: 0   time: 0.26 s
--- stdout ---
autocorr contiguous child blocks: False n rows: 432 children: 54
rows per child: 8 8
mean sq dist between-child vs within-child: 69.66994891709096 24.357131521589217
kmeans54 recovered child rows: 80 / 432

```

## run_python test whether children can be recovered unsupervised at all (kmeans clipped, spectral, oracle bound)

```python
import numpy as np
from movement_lab import load, standardize, kmeans, top_vectors, unit_rows

X, y, child = load("autocorr")
names = list(dict.fromkeys(child))
idx = np.array([names.index(c) for c in child])
Z, _ = standardize(X, X)
Zc = np.clip(Z, -3, 3)

def recovery(lab, k=54):
    from collections import Counter
    m = 0
    for i in range(len(names)):
        rows = np.where(idx==i)[0]
        m += max(Counter(lab[rows]).values())
    return m

# clipped kmeans, more starts
lab, C = kmeans(Zc, 54, 2, starts=50)
print("clipped kmeans54:", recovery(lab))

# spectral on correlation of rows
D = np.abs(Zc[:,None,:]-Zc[None]).sum(2)
near = np.zeros_like(D); np.put_along_axis(near, np.argsort(D,1)[:,:20],1,1)
U = top_vectors((near+near.T)/2, 60)[1]
lab2 = kmeans(unit_rows(U), 54, 2, starts=20)[0]
print("spectral-54:", recovery(lab2))

# upper bound: oracle child means as clusters
cm = np.stack([Z[idx==i].mean(0) for i in range(len(names))])
lab3 = np.abs(Z[:,None]-cm[None]).sum(2).argmin(1)
print("oracle-centroid nearest:", recovery(lab3))
```

```
script: scripts/step02.py
exit code: 0   time: 2.62 s
--- stdout ---
clipped kmeans54: 81
spectral-54: 82
oracle-centroid nearest: 132

```

## finish 

```
Done.
```

## Summary

I built and tested the premise of "child-level quantile normalization" before committing a score call, and found the idea is structurally unimplementable, so I did not score it.

What I tested (movement_lab data, "autocorr" set, no labels used in any method):
1. The idea requires grouping the 432 training rows into 54 children of 8 consecutive rows. But rows are NOT in child order even in load() (child index is non-monotonic), and the fixed scorer explicitly shuffles rows ("order means nothing"). So the stated grouping rule cannot work.
2. Child identity is also not recoverable from the features: each child performs 7 different tasks, so within-child variance (mean squared radius 24.4) is nearly as large as between-child variance (69.7) and children do not form compact clusters. Unsupervised recovery of the 54 children: k-means(54) recovers 80–81/432 child rows, spectral clustering recovers 82/432 — essentially chance. Even using the ORACLE child means as centroids (labels peeked only for this diagnostic) only 132/432 rows fall to the right child.
3. The scorer also requires each test row's group to be independent of other test rows, which forbids grouping the 8 test rows of a child together anyway — so the test-side half of the transform has no legal implementation.

Conclusion: per-child quantile normalization needs child identity, which is unavailable (no labels, no order, and features do not cluster into children), and the test-row independence rule blocks the only remaining route. Any "child normalization" built on recovered groups would be noise, not the intended transform. Most likely reason for the failure: within-child task variation dominates the between-child style variation the idea wanted to remove (guess: this holds for all five feature sets, since it reflects the recording protocol, not the features). The current best (row-level qnorm + vote_links, mean 0.9009) already handles heavy tails via a monotone per-feature transform, which is the feasible version of the same robustification idea.
