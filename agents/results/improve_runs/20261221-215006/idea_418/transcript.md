# Co-association rank normalization

After averaging the 30 maps' co-association matrices into C, replace each entry C[i,j] with its rank among all entries in row i (rank 1 = highest similarity), divided by (n-1) where n=432. This maps the co-association to a uniform [0,1] scale per row, preserving within-row ordering but removing the influence of absolute link strength differences. Then run the same spectral reading (top 7 eigenvectors, k-means).

Why: The current co-association has rows with very different total similarity mass (some rows link strongly to many nodes, others weakly), which skews the spectral embedding toward high-degree rows; rank-normalizing equalizes each row's contribution so the spectral reading sees the block structure more evenly.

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
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python time one cluster call and sanity-check rank_norm

```python
import time
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, folds, hits, score

def rank_norm(A):
    """(n - average ascending rank)/(n-1): highest entry -> 1, uniform per row."""
    m, n = A.shape
    order = np.argsort(A, axis=1, kind='stable')
    sa = np.take_along_axis(A, order, axis=1)
    new = sa[:, 1:] != sa[:, :-1]
    gid = np.concatenate([np.zeros((m, 1), dtype=int), np.cumsum(new, axis=1)], axis=1)
    total = int(gid[:, -1]) + 1
    pos = np.tile(np.arange(n), m)
    sums = np.zeros(total); np.add.at(sums, gid.ravel(), pos)
    cnts = np.zeros(total); np.add.at(cnts, gid.ravel(), 1)
    ranks_sorted = (sums / cnts)[gid]
    ranks = np.empty((m, n)); np.put_along_axis(ranks, order, ranks_sorted, 1)
    return (n - ranks) / (n - 1)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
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
    S, T = rank_norm(S), rank_norm(T)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

# quick check on one fold
X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time per call:", round(time.time() - t0, 1), "s")
print("groups train:", len(set(gtr.tolist())), "test:", len(set(gte.tolist())))
print("hit on this fold:", hits(gtr, gte, y[tr], y[te]).mean())

# row-mass check: does rank norm really equalize?
print("S row sums before/after (sample):")
# quick sanity of rank_norm on tiny matrix
A = np.array([[1.0, 1.0, 0.5, 0.0]])
print(rank_norm(A))  # expect [1,1,0.5,0]
```

```
script: scripts/step01.py
exit code: 1   time: 2.01 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_418/scripts/step01.py", line 44, in <module>
    gtr, gte = cluster(Ztr, Zte, 1)
               ~~~~~~~^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_418/scripts/step01.py", line 32, in cluster
    S, T = rank_norm(S), rank_norm(T)
           ~~~~~~~~~^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_418/scripts/step01.py", line 12, in rank_norm
    total = int(gid[:, -1]) + 1
            ~~~^^^^^^^^^^^^
TypeError: only 0-dimensional arrays can be converted to Python scalars

```

## run_python fix rank_norm bug, time one call, sanity check

```python
import time
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, folds, hits

def rank_norm(A):
    m, n = A.shape
    order = np.argsort(A, axis=1, kind='stable')
    sa = np.take_along_axis(A, order, axis=1)
    new = sa[:, 1:] != sa[:, :-1]
    gid = np.concatenate([np.zeros((m, 1), dtype=int), np.cumsum(new, axis=1)], axis=1)
    rows = np.repeat(np.arange(m), n)
    gmax = int(gid.max())
    sums = np.zeros((m, gmax + 1)); np.add.at(sums, (rows, gid.ravel()), pos := np.tile(np.arange(n), m))
    cnts = np.zeros((m, gmax + 1)); np.add.at(cnts, (rows, gid.ravel()), 1)
    ranks_sorted = (sums / np.maximum(cnts, 1))[np.arange(m)[:, None], gid]
    ranks = np.empty((m, n)); np.put_along_axis(ranks, order, ranks_sorted, 1)
    return (n - ranks) / (n - 1)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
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
    S, T = rank_norm(S), rank_norm(T)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

A = np.array([[1.0, 1.0, 0.5, 0.0]])
print("rank_norm sanity:", rank_norm(A))

X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time per call:", round(time.time() - t0, 1), "s")
print("groups train:", len(set(gtr.tolist())), "test:", len(set(gte.tolist())))
print("hit on this fold:", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step02.py
exit code: 0   time: 2.09 s
--- stdout ---
rank_norm sanity: [[0.5        0.5        1.         1.33333333]]
time per call: 2.0 s
groups train: 7 test: 7
hit on this fold: 0.4166666666666667

```

## run_python compare rank-normalized vote vs baseline on 3 folds

```python
import time
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, folds, hits, vote_links

def rank_norm(A):
    m, n = A.shape
    order = np.argsort(A, axis=1, kind='stable')
    sa = np.take_along_axis(A, order, axis=1)
    new = sa[:, 1:] != sa[:, :-1]
    gid = np.concatenate([np.zeros((m, 1), dtype=int), np.cumsum(new, axis=1)], axis=1)
    rows = np.repeat(np.arange(m), n)
    gmax = int(gid.max())
    pos = np.tile(np.arange(n), m)
    sums = np.zeros((m, gmax + 1)); np.add.at(sums, (rows, gid.ravel()), pos)
    cnts = np.zeros((m, gmax + 1)); np.add.at(cnts, (rows, gid.ravel()), 1)
    ranks_sorted = (sums / np.maximum(cnts, 1))[np.arange(m)[:, None], gid]
    ranks = np.empty((m, n)); np.put_along_axis(ranks, order, ranks_sorted, 1)
    return ranks / (n - 1)          # lowest -> 0, highest -> 1, uniform per row

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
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
    S, T = rank_norm(S), rank_norm(T)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

A = np.array([[1.0, 1.0, 0.5, 0.0]])
print("sanity:", rank_norm(A))

X, y, child = load("autocorr")
for f in range(3):
    te = folds(child, 1, 9)[f]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    g1 = hits(*cluster(Ztr, Zte, 1), y[tr], y[te]).mean()
    g2 = hits(*vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100), y[tr], y[te]).mean()
    print(f"fold {f}: rank_norm {g1:.3f}  baseline {g2:.3f}")
```

```
script: scripts/step03.py
exit code: 0   time: 11.57 s
--- stdout ---
sanity: [[0.83333333 0.83333333 0.33333333 0.        ]]
fold 0: rank_norm 0.833  baseline 0.938
fold 1: rank_norm 0.917  baseline 0.938
fold 2: rank_norm 0.958  baseline 0.958

```

## score rank-normalize co-association rows of 30-map vote before spectral reading

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def rank_norm(A):
    """Replace each entry by its average rank in its row / (n-1): uniform [0,1] per row."""
    m, n = A.shape
    order = np.argsort(A, axis=1, kind='stable')
    sa = np.take_along_axis(A, order, axis=1)
    new = sa[:, 1:] != sa[:, :-1]
    gid = np.concatenate([np.zeros((m, 1), dtype=int), np.cumsum(new, axis=1)], axis=1)
    rows = np.repeat(np.arange(m), n)
    gmax = int(gid.max())
    pos = np.tile(np.arange(n), m)
    sums = np.zeros((m, gmax + 1)); np.add.at(sums, (rows, gid.ravel()), pos)
    cnts = np.zeros((m, gmax + 1)); np.add.at(cnts, (rows, gid.ravel()), 1)
    ranks_sorted = (sums / np.maximum(cnts, 1))[np.arange(m)[:, None], gid]
    ranks = np.empty((m, n)); np.put_along_axis(ranks, order, ranks_sorted, 1)
    return ranks / (n - 1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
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
    S, T = rank_norm(S), rank_norm(T)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8757, best so far 0.8944 on the same seeds: -0.0188 (standard error 0.0046; children better / worse: 16 / 35)
  rqa       0.6192  (-0.0185)
  autocorr  0.8738  (-0.0324)
  spectr    0.9803  (-0.0012)
  mix       0.9630  (-0.0150)
  tsfresh   0.9421  (-0.0266)
time 23.4 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: a copy of the current best vote_links (30 short robust maps, size 8, 100 passes) in which the averaged co-association matrices S (train) and T (test→train) are row-rank-normalized — each entry replaced by its average rank within its row divided by (n−1), giving a uniform [0,1] scale per row — before the same spectral reading (top 7 eigenvectors, k-means). Scored on all five sets and 5 seeds: mean 0.8757 vs best 0.8944, a drop of 0.0188 (se 0.0046), worse on autocorr (−0.032), tsfresh (−0.027), rqa (−0.019) and mix (−0.015); only spectr was unchanged. Most likely reason (guess): the rank transform discards the magnitude of co-associations, which carries real information — strong links between segments of the same task are precisely the signal the spectral embedding uses, and equalizing every row's mass also amplifies noise in rows whose true links are weak, so the block structure becomes less distinct rather than more even. The idea did not help; the original vote_links remains best.
