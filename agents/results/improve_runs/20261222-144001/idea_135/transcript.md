# Use element-wise median across map vote matrices

After computing each map's normalized vote matrix Q_i (size 432x432 for S, or 432x432 for T), instead of summing Q_i/maps to get S, take the element-wise median of the 20 matrices Q_0,...,Q_19. For S: stack all 20 matrices into shape (20, n, n), then compute the element-wise median along axis 0. For T: similarly stack and take element-wise median along axis 0. Then proceed with top_vectors and kmeans as before.

Why: The median is insensitive to outlier maps that happen to freeze in a bad configuration (one of several stable end states). Since crawling is split into two groups, a few maps likely reinforce that split while others do not; the median down-weights minority vote patterns, making the spectral cut more likely to keep crawling together.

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

## run_python Run median-vote variant on rqa, seed 1; check runtime and accuracy

```python
import time, numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, score

def median_vote(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Qs, Ts = [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        Qs.append(Q[np.ix_(a, a)])
        Ts.append(Q[np.ix_(b, a)])
    S = np.median(np.stack(Qs), axis=0)
    T = np.median(np.stack(Ts), axis=0)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
out = score(median_vote, sets=("rqa",), seeds=(1,))
print("median_vote rqa seed1:", out, "time %.1fs" % (time.time()-t0))
```

```
script: scripts/step01.py
exit code: 0   time: 8.27 s
--- stdout ---
median_vote rqa seed1: {'rqa': 0.7986111111111112, 'mean': 0.7986111111111112} time 8.2s

```

## run_python Compare median-vote vs best on rqa seed1, check determinism and group count

```python
import numpy as np
from movement_lab import score
from best import cluster as best_cluster
import importlib.util
spec = importlib.util.spec_from_file_location("mv", "scripts/step01.py")
# re-define median_vote here to avoid re-running the whole file
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

def median_vote(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Qs, Ts = [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        Qs.append(Q[np.ix_(a, a)])
        Ts.append(Q[np.ix_(b, a)])
    S = np.median(np.stack(Qs), axis=0)
    T = np.median(np.stack(Ts), axis=0)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

print("best  rqa seed1:", score(best_cluster, sets=("rqa",), seeds=(1,)))
print("median rqa seed1:", score(median_vote, sets=("rqa",), seeds=(1,)))

# determinism + group count on one fold
X, y, child = __import__("movement_lab").load("rqa")
tr = np.setdiff1d(np.arange(len(y)), np.where(child=="x")[0])
g1 = median_vote(X[tr], X[:40], 1)[0]
g2 = median_vote(X[tr], X[:40], 1)[0]
print("deterministic:", np.array_equal(g1, g2), "n groups:", len(set(g1.tolist())))
```

```
script: scripts/step02.py
exit code: 0   time: 20.02 s
--- stdout ---
best  rqa seed1: {'rqa': 0.8055555555555556, 'mean': 0.8055555555555556}
median rqa seed1: {'rqa': 0.7986111111111112, 'mean': 0.7986111111111112}
deterministic: True n groups: 7

```

## run_python Second data point: median vs best on rqa and autocorr, seed 1

```python
import numpy as np
from movement_lab import score, load, standardize, folds
from best import cluster as best_cluster
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

def median_vote(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Qs, Ts = [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        Qs.append(Q[np.ix_(a, a)])
        Ts.append(Q[np.ix_(b, a)])
    S = np.median(np.stack(Qs), axis=0)
    T = np.median(np.stack(Ts), axis=0)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

for s in ("rqa", "autocorr"):
    print(s, "seed1: best %.4f  median %.4f" % (
        score(best_cluster, sets=(s,), seeds=(1,))[s],
        score(median_vote, sets=(s,), seeds=(1,))[s]))
```

```
script: scripts/step03.py
exit code: 0   time: 33.62 s
--- stdout ---
rqa seed1: best 0.8056  median 0.7986
autocorr seed1: best 0.9653  median 0.9653

```

## score Element-wise median of the 20 map vote matrices instead of the mean

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Qs, Ts = [], []
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        Qs.append(Q[np.ix_(a, a)])
        Ts.append(Q[np.ix_(b, a)])
    S = np.median(np.stack(Qs), axis=0)
    T = np.median(np.stack(Ts), axis=0)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8877, best so far 0.8872 on the same seeds: +0.0006 (standard error 0.0014; children better / worse: 6 / 6)
  rqa       0.8096  (-0.0012)
  autocorr  0.9659  (+0.0023)
time 20.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: same as best.py (20 robust 7x7 maps, vote_links style) but aggregating the normalized vote matrices Q_i with the element-wise median instead of the mean, then identical spectral reading (top_vectors + kmeans + test projection). Checks: runs in ~21 s, deterministic, 7 groups. Local check on rqa/autocorr seed 1: median 0.7986 vs best 0.8056 on rqa, identical on autocorr. Official score: mean 0.8877 vs best 0.8872 (+0.0006, se 0.0014; rqa -0.0012, autocorr +0.0023; 6 children better / 6 worse) — no improvement, within noise. Conclusion: the idea does not help. Likely reason: the 20 vote matrices are already averaged over many noisy maps, so there are no frozen outlier maps for the median to suppress; the median only discards the variance reduction of averaging, making the spectral embedding slightly noisier. The crawling split is presumably a property of the data, not of outlier maps (guess, not tested).
