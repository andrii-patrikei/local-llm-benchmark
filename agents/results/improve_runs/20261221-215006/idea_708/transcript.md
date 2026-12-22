# Cosine similarity on co-association rows

After building the averaged co-association matrix C (432×432), symmetrize as S = 0.5*(C + C.T). Compute the cosine similarity between every pair of rows of S: for each pair (i,j), compute dot(S[i],S[j]) / (||S[i]|| * ||S[j]||). Use this 432×432 cosine similarity matrix as input to top_vectors (k=7) for spectral clustering, instead of S directly.

Why: Two rows that co-link to the same neighbourhood have similar co-association profiles even if their absolute counts differ. Cosine normalizes away degree differences and makes the spectral embedding focus on profile shape rather than magnitude, which should help border rows whose co-association counts are diluted.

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

## run_python test cosine co-association variant on one set, one seed, two test-embedding variants

```python
import math, time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, score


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


def cluster(Ztr, Zte, seed, test_var="A"):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps = 30
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S = 0.5 * (S + S.T)
    Mn = unit_rows(S)
    R = Mn @ Mn.T                      # cosine similarity between co-association rows
    w, U, dd = top_vectors(R, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    P = unit_rows(T) @ Mn.T            # cosine profile of each test row vs training rows
    if test_var == "A":
        V = unit_rows(P @ U)
    elif test_var == "B":
        V = unit_rows(P @ U / w)
    g = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, g


t0 = time.time()
print(score(lambda a, b, s: cluster(a, b, s, "A"), sets=("autocorr",), seeds=(1,)))
print("time A:", round(time.time() - t0, 1))
t0 = time.time()
print(score(lambda a, b, s: cluster(a, b, s, "B"), sets=("autocorr",), seeds=(1,)))
print("time B:", round(time.time() - t0, 1))
```

```
script: scripts/step01.py
exit code: 0   time: 19.84 s
--- stdout ---
{'autocorr': 0.9027777777777778, 'mean': 0.9027777777777778}
time A: 10.0
{'autocorr': 0.9027777777777778, 'mean': 0.9027777777777778}
time B: 9.7

```

## run_python baseline best.py on autocorr, seed 1 for comparison

```python
import time
import numpy as np
from movement_lab import score
import best

t0 = time.time()
print("best on autocorr seed1:", score(best.cluster, sets=("autocorr",), seeds=(1,)))
print("time:", round(time.time() - t0, 1))
```

```
script: scripts/step02.py
exit code: 0   time: 9.96 s
--- stdout ---
best on autocorr seed1: {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}
time: 9.9

```

## run_python placeholder check (will rewrite cleanly)

```python
import math, time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, score
import best
exec(open("scripts/step01.py").read().split("t0 =")[0])  # reuse cluster definition? no, redefine cleanly below
```

```
script: scripts/step03.py
exit code: 0   time: 0.08 s
--- stdout ---

```

## run_python compare cosine variant vs best on rqa and mix, seeds 1-2

```python
import math, time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, score
import best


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


def cluster_cos(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps = 30
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S = 0.5 * (S + S.T)
    Mn = unit_rows(S)
    R = Mn @ Mn.T
    w, U, dd = top_vectors(R, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    P = unit_rows(T) @ Mn.T
    V = unit_rows(P @ U)
    g = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, g


t0 = time.time()
print("cos on rqa+mix seeds(1,2):", score(cluster_cos, sets=("rqa", "mix"), seeds=(1, 2)))
print("time:", round(time.time() - t0, 1))
t0 = time.time()
print("best on rqa+mix seeds(1,2):", score(best.cluster, sets=("rqa", "mix"), seeds=(1, 2)))
print("time:", round(time.time() - t0, 1))
```

```
script: scripts/step04.py
exit code: 0   time: 71.06 s
--- stdout ---
cos on rqa+mix seeds(1,2): {'rqa': 0.6504629629629629, 'mix': 0.9861111111111112, 'mean': 0.818287037037037}
time: 35.4
best on rqa+mix seeds(1,2): {'rqa': 0.6504629629629629, 'mix': 0.9884259259259259, 'mean': 0.8194444444444444}
time: 35.5

```

## score cosine similarity of co-association rows feeds top_vectors instead of S; test rows embedded via cosine profiles

```python
import math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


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
    maps = 30
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S = 0.5 * (S + S.T)
    Mn = unit_rows(S)
    R = Mn @ Mn.T                              # cosine similarity between co-association rows
    w, U, dd = top_vectors(R, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    P = unit_rows(T) @ Mn.T                    # cosine profile of each test row vs training rows
    V = unit_rows(P @ U)                       # test rows in the same spectral space
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9009, best so far 0.9009 on the same seeds: -0.0000 (standard error 0.0011; children better / worse: 9 / 9)
  rqa       0.6516  (-0.0023)
  autocorr  0.9005  (+0.0012)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9757  (+0.0023)
time 25.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: kept the best method's pipeline (quantile-normalize features to ±2.5 sd, 30 robust 8x8 maps of 100 passes vote into an averaged co-association matrix S and a test-to-train matrix T), then changed only the spectral step: symmetrized S, replaced it with the 432x432 cosine similarity between its rows (unit-row dot products), fed that matrix to top_vectors(k=7), clustered with k-means, and embedded test rows via their cosine profile against training rows' profiles (nearest-centre assignment). Local checks on autocorr/rqa/mix (seeds 1-2) and the full scorer (5 sets, seeds 1-3) agree. Scores: mean 0.9009 vs current best 0.9009 (diff -0.0000, se 0.0011); per set: rqa -0.0023, autocorr +0.0012, spectr -0.0012, mix 0.0000, tsfresh +0.0023; 9 children better, 9 worse. The idea is neutral — cosine normalization changes nothing measurable. Most likely reason (guess, not tested): the vote accumulation already degree-normalizes the co-association matrix (Q = C/d/d), so row magnitudes are largely removed before the cosine step, and spectral embedding on unit-normalized eigenvectors is insensitive to the further row rescaling — profile shape and magnitude carry the same cluster structure in both matrices.
