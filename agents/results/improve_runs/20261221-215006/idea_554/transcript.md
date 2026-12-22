# Feature subset diversity across maps

For each of the 30 maps, instead of using all 27 features, randomly select a subset of 20 features (without replacement) using a seed offset of seed*100+m. Train the map and compute the co-association matrix using only those 20 features for both distance and links. Average all 30 co-association matrices as before.

Why: The failed 'exclude worst-performing features' dropped features deterministically by variance; random subsets instead give diversity so that different feature combinations probe different task-discriminating directions, and the averaging recovers the signal. This is a standard random-subspace ensemble technique.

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

## run_python Time and sanity check the random-subspace vote_links on one set/seed

```python
import time, math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS, score

def _vote_sub(Ztr, Zte, seed, maps=30, size=8, passes=100, sub=20):
    d = Ztr.shape[1]
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        cols = np.random.default_rng(seed * 100 + i).choice(d, sub, replace=False)
        Atr, Ate = Ztr[:, cols], Zte[:, cols]
        W = train_map(Atr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Atr, W).argmin(1), dist(Ate, W).argmin(1)
        C = links(Atr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dsum = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dsum[:, None] / dsum
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
res = score(_vote_sub, sets=("autocorr",), seeds=(1,))
print("autocorr seed1:", res, "time %.1fs" % (time.time() - t0))
```

```
script: scripts/step01.py
exit code: 0   time: 6.73 s
--- stdout ---
autocorr seed1: {'autocorr': 0.9050925925925926, 'mean': 0.9050925925925926} time 6.7s

```

## score Random-subspace ensemble: each of 30 maps trains on a random 20-of-27 feature subset

```python
import math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS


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
    d = Ztr.shape[1]
    maps, size, passes, sub = 30, 8, 100, 20
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        cols = np.random.default_rng(seed * 100 + i).choice(d, sub, replace=False)
        Atr, Ate = Ztr[:, cols], Zte[:, cols]
        W = train_map(Atr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Atr, W).argmin(1), dist(Ate, W).argmin(1)
        C = links(Atr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dsum = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dsum[:, None] / dsum
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8956, best so far 0.9009 on the same seeds: -0.0053 (standard error 0.0020; children better / worse: 10 / 25)
  rqa       0.6412  (-0.0127)
  autocorr  0.8958  (-0.0035)
  spectr    0.9850  (-0.0046)
  mix       0.9873  (-0.0012)
  tsfresh   0.9688  (-0.0046)
time 20.4 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the random-subspace ensemble: my own copy of the vote_links loop (30 short robust 8x8 maps, 100 passes, quantile-normalized inputs as in best.py), where each map i trains and links on a random 20-of-27 feature subset drawn with np.random.default_rng(seed*100+i), and the 30 co-association matrices are averaged as before. Runs fast (~20 s for the full score) and produces 7 groups. The scorer judged it worse: mean 0.8956 vs best 0.9009 on the same seeds (-0.0053, standard error 0.0020), and it lost on all five feature sets (rqa -0.013, autocorr -0.004, spectr -0.005, mix -0.001, tsfresh -0.005). Most likely reason: with only 27 features the 30 maps already provide ample randomness, so removing 7 features per map destroys task-discriminating directions faster than the averaging over 30 maps can recover them — the ensemble diversity comes at the price of losing signal, and the dropped features are apparently not redundant (untested guess: which features carry the signal is not stable across the 20-subsets). The failed variance-based exclusion and this random exclusion point the same way: every subset of 27 features loses information here.
