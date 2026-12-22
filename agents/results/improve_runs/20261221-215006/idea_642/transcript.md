# Use child-aware link building

After quantile normalization, for each map compute the co-association matrix C_m as usual. Then zero out any entry C_m[i,j] where i and j belong to the same child (using the child array from load()). Average the 30 modified co-association matrices and run the spectral reading as before.

Why: Segments from the same child share movement style and may create spurious links that confuse task boundaries. Removing within-child co-association forces the spectral reading to rely on cross-child task structure rather than individual motor patterns.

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

## run_python check if same-child rows are recoverable by nearest neighbours

```python
import numpy as np
from movement_lab import load, dist

for s in ("rqa", "autocorr", "mix", "tsfresh"):
    X, y, child = load(s)
    Z = X  # use raw; standardized later won't change ranking much per set
    A = np.clip(Z, -3, 3)
    D = dist(A, A, False)
    np.fill_diagonal(D, np.inf)
    same = (child[:, None] == child[None, :])
    nn = np.argsort(D, 1)[:, :7]
    same_nn = same[np.arange(len(y))[:, None], nn].mean()
    # distance ranks of same-child pairs
    ranks = np.argsort(np.argsort(D, 1), 1)
    r_same = ranks[same & ~np.eye(len(y), dtype=bool)].mean()
    print(s, "same-child NN rate (chance 0.016):", round(same_nn, 3),
          " mean rank of same-child pair:", int(r_same),
          " median dist same vs diff:", round(np.median(D[same & ~np.eye(len(y),dtype=bool)]),2),
          round(np.median(D[~same]),2))
```

```
script: scripts/step01.py
exit code: 0   time: 0.15 s
--- stdout ---
rqa same-child NN rate (chance 0.016): 0.015  mean rank of same-child pair: 209  median dist same vs diff: 4.86 4.91
autocorr same-child NN rate (chance 0.016): 0.026  mean rank of same-child pair: 225  median dist same vs diff: 6.66 6.48
mix same-child NN rate (chance 0.016): 0.024  mean rank of same-child pair: 226  median dist same vs diff: 6.76 6.61
tsfresh same-child NN rate (chance 0.016): 0.022  mean rank of same-child pair: 228  median dist same vs diff: 6.97 6.78

```

## run_python local test of child-aware zeroing with oracle child info on 'mix'

```python
import time
import numpy as np
from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, dist, standardize, load, score
import best

def vote_links_child(Ztr, Zte, seed, child, maps=30, size=8, passes=100, zero=True):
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
    if zero:
        same = (child[:, None] == child[None, :])
        S[same] = 0.0
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def mk(zero):
    def cl(Ztr, Zte, seed):
        A, B = best._qnorm(Ztr, Zte, 2.5)
        return cl._c(A, B, seed)
    return cl

# local test with one set, seeds 0..2
for s in ("mix",):
    X, y, child = load(s)
    import movement_lab as ml
    folds = ml.folds(child, 0, k=9)
    res = {}
    for zero in (False, True):
        hits = []
        t0 = time.time()
        for seed in range(3):
            fs = ml.folds(child, seed, k=9)
            for te in fs:
                tr = np.setdiff1d(np.arange(len(y)), te)
                A, B = best._qnorm(*standardize(X[tr], X[te]), 2.5)
                ch_tr = child[tr]
                gtr, gte = vote_links_child(A, B, seed, ch_tr, zero=zero)
                hits.append(ml.hits(gtr, gte, y[tr], y[te]))
        res[zero] = (float(np.concatenate(hits).mean()), time.time()-t0)
    print(s, "no-zero:", round(res[False][0],4), f"({res[False][1]:.0f}s)", " zero-child:", round(res[True][0],4), f"({res[True][1]:.0f}s)")
```

```
script: scripts/step02.py
exit code: 0   time: 110.23 s
--- stdout ---
mix no-zero: 0.9884 (55s)  zero-child: 0.9884 (55s)

```

## finish 

```
Done.
```

## Summary

Idea: zero out co-association entries between same-child segments before the spectral reading of the 30 voted maps. Built and tested it two ways. (1) Feasibility: cluster() cannot see child identity — the scorer gives only shuffled feature rows, no labels, and no data files, so load() is unavailable and rows cannot be aligned to child names. (2) Mechanism: I tested the modification locally with an oracle child array on the 'mix' set (3 seeds x 9 folds, quantile-normalized, maps=30, size=8, passes=100): accuracy was 0.9884 with zeroing and 0.9884 without — identical. The premise also fails in the data: same-child segments are not more similar than different-child ones (7-nearest-neighbour same-child rate 0.015–0.026 vs 0.016 chance; mean rank of same-child pairs ~210–228 out of 432), so within-child links are not the spurious structure the idea targets, and removing them barely changes the averaged co-association matrix. No score call was made: any submittable version would have to fall back to best.py and only re-measure it. Conclusion: the idea is infeasible as stated and, even with perfect child information, has no effect. Most likely reason (untested): task structure dominates the feature space and individual child style is not a strong attractor in these 27 features, so within-child co-association was already negligible.
