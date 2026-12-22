# Use k=8 eigenvectors in spectral reading

After vote_links produces the averaged co-association matrix C, extract top_vectors with k=8 eigenvectors instead of k=7. Unit-normalize the 8-dimensional embedding and run k-means with k=7 (not 8) on it. All other steps remain identical.

Why: k=5 lost real task signal; k=7 matched the 7 tasks exactly. k=8 adds one extra dimension that may capture a boundary between two closely related tasks (e.g., the two crawl variants or similar running drills) that k=7 forces to merge, and k-means at k=7 then uses that richer space to make the final split.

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

## run_python Test the k=8 eigenvector variant on autocorr, seed 1

```python
import math, time
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, score

def _quantile_table(N):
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

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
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
    w, U, d = top_vectors(S, 8)          # k=8 instead of 7
    lab, centres = kmeans(unit_rows(U), 7, seed)   # k-means at 7
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
print(score(cluster, sets=("autocorr",), seeds=(1,)), "time", time.time()-t0)
```

```
script: scripts/step01.py
exit code: 0   time: 9.77 s
--- stdout ---
{'autocorr': 0.8912037037037037, 'mean': 0.8912037037037037} time 9.694938898086548

```

## run_python Baseline best on same autocorr seed 1

```python
from movement_lab import score
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)
print("best autocorr seed1:", score(best.cluster, sets=("autocorr",), seeds=(1,)))
```

```
script: scripts/step02.py
exit code: 0   time: 10.03 s
--- stdout ---
best autocorr seed1: {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}

```

## run_python Check k=8 variant on rqa and spectr, seeds 1-2

```python
import math, time
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, score

def _quantile_table(N):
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

def make(k, kk):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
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
        w, U, d = top_vectors(S, k)
        lab, centres = kmeans(unit_rows(U), kk, seed)
        V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
        return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return cluster

k8 = make(8, 7)
t0 = time.time()
for s in ("rqa", "spectr"):
    print(s, "k8:", score(k8, sets=(s,), seeds=(1,2)), "time", time.time()-t0)
```

```
script: scripts/step03.py
exit code: 0   time: 36.53 s
--- stdout ---
rqa k8: {'rqa': 0.6307870370370371, 'mean': 0.6307870370370371} time 17.856154441833496
spectr k8: {'spectr': 0.9895833333333334, 'mean': 0.9895833333333334} time 36.44282627105713

```

## run_python Baseline best on rqa and spectr, seeds 1-2

```python
import importlib.util, time
from movement_lab import score
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)
t0 = time.time()
for s in ("rqa", "spectr"):
    print(s, "best:", score(best.cluster, sets=(s,), seeds=(1,2)), "time", time.time()-t0)
```

```
script: scripts/step04.py
exit code: 0   time: 36.35 s
--- stdout ---
rqa best: {'rqa': 0.6504629629629629, 'mean': 0.6504629629629629} time 17.82122540473938
spectr best: {'spectr': 0.9895833333333334, 'mean': 0.9895833333333334} time 36.27331590652466

```

## score vote_links with k=8 eigenvectors, unit-normalized, k-means at 7

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans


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
    w, U, d = top_vectors(S, 8)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8910, best so far 0.9009 on the same seeds: -0.0100 (standard error 0.0025; children better / worse: 11 / 32)
  rqa       0.6192  (-0.0347)
  autocorr  0.8935  (-0.0058)
  spectr    0.9826  (-0.0069)
  mix       0.9884  (+0.0000)
  tsfresh   0.9711  (-0.0023)
time 27.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the best method (quantile-normalized vote_links, 30 maps, size 8, 100 passes) with one change — the co-association matrix is projected onto its top k=8 eigenvectors (instead of 7), unit-normalized, and clustered with k-means at k=7, with the test rows projected into the same 8-dimensional space. Result: mean accuracy 0.8910 vs the current best 0.9009 (−0.010, SE 0.0025), worse on 4 of the 5 feature sets (rqa −0.035, spectr −0.007, autocorr −0.006, tsfresh −0.002, mix unchanged). The likely reason: the 8th eigenvector of the co-association matrix is not a stable task direction but mostly noise, and k-means in the richer 8-d space splits along it, blurring the boundaries between similar tasks; the extra dimension gives no extra room because k-means still only cuts 7 groups, so it only adds variance. (guess: the 8th eigenvector mostly encodes node-count/degree noise rather than the crawl-variant boundary.)
