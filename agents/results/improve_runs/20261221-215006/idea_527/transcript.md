# Co-association with group-balanced row scaling

After vote_links produces the averaged co-association matrix C (432x432) and training groups gtr, rescale each row of C so that the sum of entries within each group is equal across groups. Specifically: compute per-group sums S_g = sum of C[i,:] for all i in group g. Then for each group g, multiply all rows in that group by sqrt(median(S)/S_g) where median(S) is the median of all S_g. Use the rescaled C for the spectral reading (top_vectors) and test placement. This prevents large groups from dominating the spectral embedding.

Why: With 432 segments across 7 tasks, group sizes are imbalanced (crawling appears twice). Row-balancing ensures the spectral embedding allocates equal 'energy' to each task, improving minority-task separation in the eigenvector space.

## run_python inspect vote_links source

```python
import movement_lab, inspect
print(inspect.getsource(movement_lab.vote_links))
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
def vote_links(Ztr, Zte, seed, maps=10, size=5, passes=200):
    """Several short robust maps vote: two segments are alike if the maps put them into the
    same node or into linked nodes. Then spectral clustering of the segments."""
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)      # test rows, same space
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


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

## run_python build balanced variant, time one run

```python
import time
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, score, load, standardize, folds, hits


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
    ntr, nte = len(Ztr), len(Zte)
    S, T = np.zeros((ntr, ntr)), np.zeros((nte, ntr))
    maps, size, passes = 30, 8, 100
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    # balance rows of S across groups
    sums = np.array([S[lab == g].sum() for g in range(GROUPS)])
    med = np.median(sums)
    f = np.sqrt(med / np.maximum(sums, 1e-12))
    Sb = S * f[lab][:, None]
    w, U, d = top_vectors(Sb, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


X, y, child = load("autocorr")
t0 = time.time()
tr = np.setdiff1d(np.arange(len(y)), folds(child, 1)[0])
gtr, gte = cluster(*standardize(X[tr], X[tr if False else np.setdiff1d(np.arange(len(y)), tr)]), 1)
print("time one run:", time.time() - t0, "groups:", sorted(set(gtr)), len(set(gtr)), "sizes:", np.bincount(gtr))
```

```
script: scripts/step02.py
exit code: 0   time: 2.09 s
--- stdout ---
time one run: 2.0064332485198975 groups: [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)] 7 sizes: [51 44 39 72 50 48 80]

```

## run_python quick compare best vs balanced on autocorr seed 1

```python
import numpy as np, time
from movement_lab import score
import importlib.util

spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

# balanced variant from previous step, redefined compactly
import math
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS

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
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        Qte[:, j] = tab[np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster_bal(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    ntr, nte = len(Ztr), len(Zte)
    S, T = np.zeros((ntr, ntr)), np.zeros((nte, ntr))
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30; T += Q[np.ix_(b, a)] / 30
    w, U, d = top_vectors(S, GROUPS)
    lab, _ = kmeans(unit_rows(U), GROUPS, seed)
    sums = np.array([S[lab == g].sum() for g in range(GROUPS)])
    f = np.sqrt(np.median(sums) / np.maximum(sums, 1e-12))
    w, U, d = top_vectors(S * f[lab][:, None], GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
print("best   :", score(best.cluster, sets=("autocorr",), seeds=(1,)))
print("balanced:", score(cluster_bal, sets=("autocorr",), seeds=(1,)))
print("time:", time.time() - t0)
```

```
script: scripts/step03.py
exit code: 0   time: 20.38 s
--- stdout ---
best   : {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}
balanced: {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}
time: 20.304523944854736

```

## run_python inspect balancing factors per feature set

```python
import numpy as np, math
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS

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

def _qnorm(Ztr, Zte, clip=2.5):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        Qte[:, j] = tab[np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

for s in ("rqa", "autocorr", "spectr", "mix", "tsfresh"):
    X, y, child = load(s)
    tr = np.setdiff1d(np.arange(len(y)), folds(child, 1)[0])
    te = np.setdiff1d(tr, tr)  # placeholder
    Ztr, Zte = _qnorm(*standardize(X[tr], X[te] if len(te) else X[tr][:5]))
    Ztr, Zte = standardize(X[tr], X[tr][:1])  # dummy test, small
    Ztr = _qnorm(X[tr], X[tr][:1], 2.5)[0]
    Zte = _qnorm(X[tr], X[tr][:1], 2.5)[1]
    ntr = len(Ztr)
    S = np.zeros((ntr, ntr))
    for i in range(5):  # fewer maps just to see f magnitudes
        W = train_map(Ztr, 1000 + i, 8, passes=100)
        a = dist(Ztr, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 5
    w, U, d = top_vectors(S, GROUPS)
    lab, _ = kmeans(unit_rows(U), GROUPS, 1)
    sums = np.array([S[lab == g].sum() for g in range(GROUPS)])
    f = np.sqrt(np.median(sums) / sums)
    print(s, "f:", np.round(f, 3), "sizes:", np.bincount(lab))
```

```
script: scripts/step04.py
exit code: 0   time: 1.89 s
--- stdout ---
rqa f: [0.81  1.046 1.28  1.215 0.937 1.    0.732] sizes: [77 40 32 36 52 49 98]
autocorr f: [1.003 0.978 0.929 1.    0.968 1.131 1.208] sizes: [47 44 76 56 75 49 37]
spectr f: [1.007 0.916 0.779 1.001 0.991 1.044 1.   ] sizes: [46 50 96 47 48 48 49]
mix f: [1.    0.957 0.735 1.022 0.915 1.    1.037] sizes: [47 48 95 48 48 49 49]
tsfresh f: [0.964 1.    0.785 0.927 1.026 1.144 1.041] sizes: [48 46 96 49 52 49 44]

```

## score group-balanced row scaling of co-association matrix before spectral reading (full eval, 5 seeds)

```python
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


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    ntr, nte = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S, T = np.zeros((ntr, ntr)), np.zeros((nte, ntr))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, _ = kmeans(unit_rows(U), GROUPS, seed)
    sums = np.array([S[lab == g].sum() for g in range(GROUPS)])
    f = np.sqrt(np.median(sums) / np.maximum(sums, 1e-12))
    w, U, d = top_vectors(S * f[lab][:, None], GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9000, best so far 0.9009 on the same seeds: -0.0009 (standard error 0.0006; children better / worse: 1 / 5)
  rqa       0.6505  (-0.0035)
  autocorr  0.8981  (-0.0012)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 26.6 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: vote_links pipeline (30 robust 8x8 maps, quantile-normalized features clipped at 2.5 sd) where, after the first spectral reading gives training groups, each row of the co-association matrix S is multiplied by sqrt(median(S_g)/S_g) to balance group energy, and the rescaled S is used for the final top_vectors/k-means and test placement. Scores: mean 0.9000 vs best 0.9009 on the same 5 seeds (-0.0009, ~1.5 standard errors, children better/worse 1/5); rqa -0.0035, autocorr -0.0012, other three sets unchanged. The balancing factors only range ~0.73-1.28, and the rescaling evidently does not change the spectral embedding enough to alter the k-means reading on most sets. Conclusion: the idea does not help — slightly worse on average. Likely reason: the per-map normalization Q = C/d/d already equalizes each node's row mass, so group sums differ only modestly and re-weighting rows barely moves the leading eigenvectors (guess). No rescue attempted; finishing.
