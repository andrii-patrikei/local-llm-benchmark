# Test-aware co-association augmentation

After quantile normalization, include test rows in the co-association: for each of the 30 maps, compute links(Ztr ∪ Zte, W) where W is the map trained only on training rows. This produces a 540×540 link matrix (for 432 train + 108 test). Average only the training×training block across maps to get C, then for test rows assign each test row to the same group as its nearest training row (by Manhattan distance on quantile-normalized features), using the group label from vote_links. Keep vote_links' spectral reading for training rows unchanged.

Why: vote_links currently assigns test rows via its internal mechanism which may not be optimal. By explicitly placing test rows at their nearest training neighbor in the quantile-normalized space, we decouple test placement from the map voting and ensure each test segment inherits the group of its closest training segment, which is a more reliable assignment than map-node-based placement.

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

## run_python Test the nearest-neighbour test-placement idea on one set, one seed

```python
import math, time
import numpy as np
from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, dist, GROUPS, score, standardize, load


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
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    N = len(Qtr)
    maps, size, passes = 30, 8, 100
    S = np.zeros((N, N))
    for i in range(maps):
        W = train_map(Qtr, 1000 * seed + i, size, passes=passes)
        a = dist(Qtr, W).argmin(1)
        C = links(Qtr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, _ = kmeans(unit_rows(U), GROUPS, seed)
    nn = dist(Qte, Qtr).argmin(1)          # Manhattan nearest training neighbour
    return lab, lab[nn]


# quick checks: runs, timing, 7 groups, determinism, one-by-one test placement
X, y, child = load("autocorr")
Ztr, Zte = standardize(X[:400], X[400:])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time() - t0, 1), "groups", len(set(gtr)), len(set(gte)))
gtr2, gte2 = cluster(Ztr, Zte, 1)
print("deterministic:", np.array_equal(gtr, gtr2) and np.array_equal(gte, gte2))
# one-by-one: test row group must not change when other test rows are removed
g1 = cluster(Ztr, Zte[:1], 1)[1][0]
g_all = gte[0]
print("row0 same alone:", g1 == g_all)
print("score autocorr seed1:", score(cluster, sets=("autocorr",), seeds=(1,)))

```

```
script: scripts/step01.py
exit code: 0   time: 16.03 s
--- stdout ---
time 2.1 groups 7 7
deterministic: True
row0 same alone: True
score autocorr seed1: {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}

```

## score Test rows placed by nearest training neighbour (Manhattan, quantile-normalized) instead of vote_links' spectral test embedding; training rows read via the same 30-map co-association spectral reading

```python
import math
import numpy as np
from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, dist, GROUPS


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
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    N = len(Qtr)
    maps, size, passes = 30, 8, 100
    S = np.zeros((N, N))
    for i in range(maps):
        W = train_map(Qtr, 1000 * seed + i, size, passes=passes)
        a = dist(Qtr, W).argmin(1)
        C = links(Qtr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, _ = kmeans(unit_rows(U), GROUPS, seed)
    nn = dist(Qte, Qtr).argmin(1)          # Manhattan nearest training neighbour
    return lab, lab[nn]

```

```
mean 0.8926, best so far 0.9009 on the same seeds: -0.0083 (standard error 0.0042; children better / worse: 11 / 25)
  rqa       0.6458  (-0.0081)
  autocorr  0.8900  (-0.0093)
  spectr    0.9745  (-0.0150)
  mix       0.9792  (-0.0093)
  tsfresh   0.9734  (+0.0000)
time 27.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: quantile-normalized features (clip 2.5), the same 30 robust 8x8 maps as vote_links, with the training rows read by the identical spectral co-association reading (the averaged train×train link block, i.e. links(Ztr∪Zte,W)'s training block, which equals links(Ztr,W) row-wise). The ONE change: each test row was placed at its nearest training neighbour by Manhattan distance on the quantile-normalized features, inheriting that neighbour's group, instead of vote_links' spectral test embedding (30-map T matrix projected into the 7-dim eigenspace, nearest centroid).

Result: mean accuracy 0.8926 vs the current best 0.9009 on the same seeds (−0.0083, SE 0.0042; worse on rqa, autocorr, spectr, mix, unchanged on tsfresh). Clearly worse, so I did not try to rescue it.

Most likely reason: 1-NN test placement inherits the label of a single nearest training segment, which is noisy — the nearest neighbour can be an outlier or belong to a group misnamed for that task, and heavy-tailed movement features make single-point distances unreliable. vote_links' spectral test embedding instead averages evidence over all 30 maps and places test rows in the 7-dimensional spectral space, which smooths child-specific and segment-specific noise. (The 540×540 link computation was redundant: its train×train block is exactly links(Ztr,W), so only the test-placement change was active — tested as such.)
