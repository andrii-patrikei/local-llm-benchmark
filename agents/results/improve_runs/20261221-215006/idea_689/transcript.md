# Distance-weighted co-association matrix

Instead of binary co-association (1 if two training rows share the best node in a map, 0 otherwise), compute for each map a weighted co-association: for rows i and j, the weight is 1.0 minus the Manhattan distance between their prototype vectors divided by the max prototype-to-prototype distance in that map. Rows sharing the same node get high weight; rows assigned to adjacent nodes get moderate weight; distant nodes get near-zero. Average these weighted matrices across all 30 maps, then run spectral clustering as before.

Why: Binary co-association loses the geometric relationship between nodes — two rows one node apart and two rows ten nodes apart both get 0. Distance-weighted co-association preserves this gradient, giving the spectral embedding finer resolution for boundary rows between task clusters.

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

## run_python check runtime, group count, one-fold accuracy of weighted co-association

```python
import time
import numpy as np
from movement_lab import train_map, dist, top_vectors, kmeans, unit_rows, GROUPS, score

def _quantile_table(N):
    import math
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
    maps = 30
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        D = dist(W, W)
        wmat = 1.0 - D / D.max()
        S += wmat[np.ix_(a, a)] / maps
        T += wmat[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

from movement_lab import load, standardize, hits, folds
X, y, child = load("autocorr")
t0 = time.time()
tr = np.setdiff1d(np.arange(len(y)), folds(child, 1, k=9)[0])
gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
print("time", round(time.time()-t0,1), "groups", len(set(gtr)|set(gte)))
print("acc", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 1   time: 0.09 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_689/scripts/step01.py", line 56, in <module>
    gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
                                             ^^
NameError: name 'te' is not defined. Did you mean: 't0'?

```

## run_python rerun fixed check of runtime, group count, one-fold accuracy

```python
import time
import numpy as np
from movement_lab import train_map, dist, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, hits, folds

def _quantile_table(N):
    import math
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

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps = 30
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        D = dist(W, W)
        wmat = 1.0 - D / D.max()
        S += wmat[np.ix_(a, a)] / maps
        T += wmat[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
t0 = time.time()
te = folds(child, 1, k=9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
print("time", round(time.time()-t0,1), "groups", len(set(gtr)|set(gte)))
print("acc", round(hits(gtr, gte, y[tr], y[te]).mean(), 4))
```

```
script: scripts/step02.py
exit code: 0   time: 2.09 s
--- stdout ---
time 2.0 groups 7
acc 0.8125

```

## run_python paired comparison weighted vs best on autocorr, 3 seeds

```python
import numpy as np, math, time
from movement_lab import train_map, dist, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, hits, folds, vote_links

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

def weighted(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps = 30
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        D = dist(W, W)
        wmat = 1.0 - D / D.max()
        S += wmat[np.ix_(a, a)] / maps
        T += wmat[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def best(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, child = load("autocorr")
accs_w, accs_b = [], []
for seed in (1, 2, 3):
    for f in folds(child, seed, k=9):
        te = f; tr = np.setdiff1d(np.arange(len(y)), te)
        A, B = standardize(X[tr], X[te])
        accs_w.append(hits(*weighted(A, B, seed), y[tr], y[te]).mean())
        accs_b.append(hits(*best(A, B, seed), y[tr], y[te]).mean())
print("weighted mean", round(np.mean(accs_w),4), "best mean", round(np.mean(accs_b),4), "n", len(accs_w))
print("paired diff mean", round(np.mean(np.array(accs_w)-np.array(accs_b)),4))
```

```
script: scripts/step03.py
exit code: 0   time: 104.81 s
--- stdout ---
weighted mean 0.8526 best mean 0.8997 n 27
paired diff mean -0.0471

```

## run_python compare sharpness variants of the weighting on autocorr, 2 seeds

```python
import numpy as np, math
from movement_lab import train_map, dist, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, hits, folds, lattice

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

def run(Ztr, Zte, seed, weight):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps = 30
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        wmat = weight(W)
        S += wmat[np.ix_(a, a)] / maps
        T += wmat[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def w_lin(W):
    D = dist(W, W); return 1.0 - D / D.max()

def w_pow4(W):
    D = dist(W, W); return (1.0 - D / D.max()) ** 4

def w_exp(W):
    # sigma = median nearest-neighbour prototype distance
    D = dist(W, W); Dmax = D.max()
    nn = np.median(np.sort(D, axis=1)[:, 1])
    return np.exp(-(D / (2 * nn)) ** 2)

X, y, child = load("autocorr")
res = {"lin": [], "pow4": [], "exp": []}
for seed in (1, 2):
    for f in folds(child, seed, k=9):
        te = f; tr = np.setdiff1d(np.arange(len(y)), te)
        A, B = standardize(X[tr], X[te])
        for name, wf in (("lin", w_lin), ("pow4", w_pow4), ("exp", w_exp)):
            res[name].append(hits(*run(A, B, seed, wf), y[tr], y[te]).mean())
for name in res:
    print(name, round(np.mean(res[name]), 4))
```

```
script: scripts/step04.py
exit code: 0   time: 103.48 s
--- stdout ---
lin 0.8461
pow4 0.8495
exp 0.8438

```

## finish 

```
Done.
```

## Summary

Built the distance-weighted co-association version of the vote pipeline: instead of binary co-association from links(), each of 30 maps contributed weight 1 − d(W_i,W_j)/max prototype distance for every row pair sharing its node assignment (test rows projected through the same node-weight matrix), then spectral clustering of the averaged matrix, as in vote_links. Local paired test on autocorr (3 seeds × 9 folds): weighted 0.853 vs best 0.900, paired difference −0.047 — far beyond seed noise. Sharpened variants (4th power, Gaussian with nearest-neighbour scale) stayed at 0.844–0.850, so the loss is not about the flatness of the linear weight. Conclusion: the idea clearly fails and was not scored; no rescue attempted. Most likely reason (guess): replacing binary links with prototype-distance weights discards the data-driven connectivity signal — links() counts which node pairs the actual data points pair as best/second-best, whereas prototype-to-prototype distance only reflects where the SOM placed the nodes. With 64 prototype pairs and a flat-ish normalized distance, the weight matrix becomes nearly constant (adjacent-node pairs already get ~0.9 of the same-node weight), so the spectral embedding loses the discriminative node-identity information that drives the best method.
