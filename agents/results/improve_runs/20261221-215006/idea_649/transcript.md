# Subsample ensemble with 70% of training rows

For each of the 30 maps, train on a random subsample of 70% of the 432 training rows (sampling without replacement, using a seeded RNG). Build the co-association matrix only for the subsample rows (each map's C_m is 304x304). Then for each held-out row (128 rows per map), find its best node and second-best node in the map, and count co-association with subsample rows using the same node IDs. Aggregate across all maps into a full 432x432 co-association matrix. Apply the standard spectral reading.

Why: Subsampling decorrelates the 30 maps (they see different data), making the co-association matrix richer and less biased by any single map's node geometry. It also naturally handles outliers: a row that is an outlier in one subsample's map will still get co-association votes from other maps where it falls in a sensible region.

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

## run_python Check som_core availability and timing of the current best method

```python
import time, numpy as np
import movement_lab, som_core
print("som_core lib:", som_core.lib())
X, y, child = movement_lab.load("autocorr")
tr = np.arange(len(y))[:400]; te = np.arange(len(y))[400:]
Ztr, Zte = movement_lab.standardize(X[tr], X[te])
t0 = time.time()
import best
gtr, gte = best.cluster(Ztr, Zte, 1)
print("best cluster time:", round(time.time()-t0, 2), "groups:", len(set(gtr)), len(set(gte)))
t0 = time.time()
gtr, gte = movement_lab.vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100)
print("vote_links(30,8,100) time:", round(time.time()-t0, 2))
```

```
script: scripts/step01.py
exit code: 0   time: 4.12 s
--- stdout ---
som_core lib: <CDLL '~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_649/libsom_core.so', handle 2c228be0 at 0x790fddfa6270>
best cluster time: 2.16 groups: 7 7
vote_links(30,8,100) time: 1.88

```

## run_python Test the subsample ensemble co-association method on one feature set and seed

```python
import math, time, numpy as np
import movement_lab

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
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

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, frac=0.7):
    from movement_lab import train_map, dist, GROUPS, kmeans, top_vectors, unit_rows
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, T = len(Ztr), len(Zte)
    nn = size * size
    n_sub = int(round(frac * N))
    rng = np.random.default_rng(1000003 + seed)
    S = np.zeros((N, N))
    tr_pairs = np.empty((maps, N), dtype=np.int64)
    te_pairs = np.empty((maps, T), dtype=np.int64)
    t0 = time.time()
    for m in range(maps):
        sub = rng.choice(N, size=n_sub, replace=False)
        W = train_map(Ztr[sub], 1000 * seed + m, size, passes=passes)
        two = np.argsort(dist(Ztr, W), axis=1)[:, :2]
        tr_pairs[m] = np.minimum(two[:, 0], two[:, 1]) * nn + np.maximum(two[:, 0], two[:, 1])
        twot = np.argsort(dist(Zte, W), axis=1)[:, :2]
        te_pairs[m] = np.minimum(twot[:, 0], twot[:, 1]) * nn + np.maximum(twot[:, 0], twot[:, 1])
        for p in np.unique(tr_pairs[m]):
            rows = np.where(tr_pairs[m] == p)[0]
            if len(rows) > 1:
                S[np.ix_(rows, rows)] += 1.0
    S /= maps
    w, U, dsum = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    votes = np.zeros((T, GROUPS))
    for m in range(maps):
        M = np.zeros((nn * nn, GROUPS))
        np.add.at(M, (tr_pairs[m], lab), 1)
        A = np.zeros((T, nn * nn))
        A[np.arange(T), te_pairs[m]] = 1.0
        votes += A @ M
    print("time:", round(time.time() - t0, 2), "S density:", round((S > 0).mean(), 3),
          "groups:", len(set(lab)), "offdiag frac:", round((S.sum() - N) / (N * N - N), 4))
    return lab, votes.argmax(1)

X, y, child = movement_lab.load("autocorr")
folds = movement_lab.folds(child, 1, k=9)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = movement_lab.standardize(X[tr], X[te])
gtr, gte = cluster(Ztr, Zte, 1)
print("acc this fold:", (movement_lab.name_groups(gtr, y[tr])[gte] == y[te]).mean())
t0 = time.time()
out = movement_lab.score(cluster, sets=("autocorr",), seeds=(1,))
print("score autocorr seed1:", out, "total time:", round(time.time()-t0,1))
```

```
script: scripts/step02.py
exit code: 0   time: 8.31 s
--- stdout ---
time: 1.38 S density: 0.054 groups: 7 offdiag frac: 0.0091
acc this fold: 0.9166666666666666
time: 1.35 S density: 0.054 groups: 7 offdiag frac: 0.0091
time: 1.38 S density: 0.055 groups: 7 offdiag frac: 0.0094
time: 1.39 S density: 0.056 groups: 7 offdiag frac: 0.0094
time: 1.4 S density: 0.054 groups: 7 offdiag frac: 0.0096
time: 1.34 S density: 0.055 groups: 7 offdiag frac: 0.01
time: 1.35 S density: 0.055 groups: 7 offdiag frac: 0.0093
time: 1.39 S density: 0.056 groups: 7 offdiag frac: 0.0098
time: 1.38 S density: 0.056 groups: 7 offdiag frac: 0.0098
time: 1.37 S density: 0.057 groups: 7 offdiag frac: 0.0095
score autocorr seed1: {'autocorr': 0.8888888888888888, 'mean': 0.8888888888888888} total time: 6.8

```

## run_python Compare current best on autocorr, seed 1 (same folds)

```python
import movement_lab, best, time
t0 = time.time()
out = movement_lab.score(best.cluster, sets=("autocorr",), seeds=(1,))
print("best autocorr seed1:", out, "time:", round(time.time()-t0,1))
```

```
script: scripts/step03.py
exit code: 0   time: 10.02 s
--- stdout ---
best autocorr seed1: {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629} time: 9.9

```

## score Subsample ensemble: 30 maps each trained on a random 70% of training rows; full 432x432 co-association matrix from shared (best, second-best) node pairs; spectral reading of training rows; test rows by co-association votes per map.

```python
import math
import numpy as np
from movement_lab import train_map, dist, GROUPS, kmeans, top_vectors, unit_rows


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


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, frac=0.7):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, T = len(Ztr), len(Zte)
    nn = size * size
    n_sub = int(round(frac * N))
    rng = np.random.default_rng(1000003 + seed)
    S = np.zeros((N, N))
    tr_pairs = np.empty((maps, N), dtype=np.int64)
    te_pairs = np.empty((maps, T), dtype=np.int64)
    for m in range(maps):
        sub = rng.choice(N, size=n_sub, replace=False)
        W = train_map(Ztr[sub], 1000 * seed + m, size, passes=passes)
        two = np.argsort(dist(Ztr, W), axis=1)[:, :2]
        tr_pairs[m] = np.minimum(two[:, 0], two[:, 1]) * nn + np.maximum(two[:, 0], two[:, 1])
        twot = np.argsort(dist(Zte, W), axis=1)[:, :2]
        te_pairs[m] = np.minimum(twot[:, 0], twot[:, 1]) * nn + np.maximum(twot[:, 0], twot[:, 1])
        for p in np.unique(tr_pairs[m]):
            rows = np.where(tr_pairs[m] == p)[0]
            if len(rows) > 1:
                S[np.ix_(rows, rows)] += 1.0
    S /= maps
    w, U, dsum = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    votes = np.zeros((T, GROUPS))
    for m in range(maps):
        M = np.zeros((nn * nn, GROUPS))
        np.add.at(M, (tr_pairs[m], lab), 1)
        A = np.zeros((T, nn * nn))
        A[np.arange(T), te_pairs[m]] = 1.0
        votes += A @ M
    return lab, votes.argmax(1)
```

```
mean 0.8993, best so far 0.9009 on the same seeds: -0.0016 (standard error 0.0022; children better / worse: 15 / 21)
  rqa       0.6562  (+0.0023)
  autocorr  0.9005  (+0.0012)
  spectr    0.9884  (-0.0012)
  mix       0.9803  (-0.0081)
  tsfresh   0.9711  (-0.0023)
time 20.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the subsample ensemble: the quantile-normalized inputs (clip 2.5) were kept, but each of the 30 robust 8x8 maps (100 passes) was trained on a seeded random 70% subsample (304 of 432 rows). Every row (train and test) was assigned its best and second-best node in each map; the full 432x432 co-association matrix S accumulated votes for rows sharing the same unordered (best, second-best) node pair across maps. Training rows were read with the standard spectral reading (top 7 eigenvectors of the row-sum-normalized S, k-means); each test row was assigned by counting, per map, how many training rows in each spectral group shared its node pair. It runs in ~1.4 s per call and yields 7 groups. Score: mean 0.8993 vs best 0.9009 (-0.0016, SE 0.0022); per set: rqa +0.002, autocorr +0.001, spectr -0.001, mix -0.008, tsfresh -0.002. Conclusion: subsampling does not help — it is a tie, slightly worse. Most likely reason (guess): the 30 full-data maps are already well determined by 432 rows, so decorrelating them mostly adds training noise (each map sees 30% less data and its node geometry shifts), and the hard (best, second-best) pair co-association is sparse (off-diagonal density ~0.01), making the spectral reading weaker than vote_links' normalized-links aggregation; the held-out-row vote assignment for test rows was comparable but not better.
