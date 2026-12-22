# Tighter spectral embedding dimension

After vote_links returns gtr and gte, extract the spectral embedding with k=5 eigenvectors instead of the default k=7. Call top_vectors with k=5 on the co-association matrix, unit-normalize the 5-d embedding, then assign training and test rows via kmeans with k=7 on the normalized embedding (using the same seed). This reduces noise from weaker eigenvectors 6 and 7.

Why: With 7 clear task clusters, the 7th eigenvector may carry noise rather than signal; dropping it sharpens the spectral partition by removing dimensions that blur cluster boundaries.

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

## run_python Check the k=5 embedding vote_links runs and its speed on one set/seed

```python
import time, numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, score

def vote_links_k5(Ztr, Zte, seed, maps=30, size=8, passes=100, k_emb=5):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, k_emb)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

import best
def cluster(Ztr, Zte, seed):
    Ztr, Zte = best._qnorm(Ztr, Zte, 2.5)
    return vote_links_k5(Ztr, Zte, seed)

t0 = time.time()
res = score(cluster, sets=("autocorr",), seeds=(1,))
print("time", time.time() - t0, res)
```

```
script: scripts/step01.py
exit code: 0   time: 9.91 s
--- stdout ---
time 9.833770513534546 {'autocorr': 0.7986111111111112, 'mean': 0.7986111111111112}

```

## run_python Compare k=5 embedding vs baseline and k=4,6,7 on one set/seed

```python
import numpy as np
from movement_lab import score
import best

# baseline best on same set/seed
res_best = score(best.cluster, sets=("autocorr",), seeds=(1,))
print("best (k=7 embedding):", res_best)

# also check k=4,6 for context on this single set/seed
import time
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows

def vote_links_k(Ztr, Zte, seed, maps=30, size=8, passes=100, k_emb=7):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, k_emb)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def cluster_k(k_emb):
    def f(Ztr, Zte, seed):
        Ztr, Zte = best._qnorm(Ztr, Zte, 2.5)
        return vote_links_k(Ztr, Zte, seed, k_emb=k_emb)
    return f

for k in (4, 6, 7):
    print(k, score(cluster_k(k), sets=("autocorr",), seeds=(1,)))
```

```
script: scripts/step02.py
exit code: 0   time: 42.35 s
--- stdout ---
best (k=7 embedding): {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}
4 {'autocorr': 0.7893518518518519, 'mean': 0.7893518518518519}
6 {'autocorr': 0.8773148148148148, 'mean': 0.8773148148148148}
7 {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}

```

## score vote_links with spectral embedding truncated to k=5 eigenvectors instead of 7, then kmeans(7) on the 5-d normalized embedding

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows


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


def vote_links_kemb(Ztr, Zte, seed, maps=30, size=8, passes=100, k_emb=5):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, k_emb)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links_kemb(Ztr, Zte, seed, k_emb=5)
```

```
mean 0.8361, best so far 0.9009 on the same seeds: -0.0648 (standard error 0.0037; children better / worse: 1 / 52)
  rqa       0.6343  (-0.0197)
  autocorr  0.8056  (-0.0938)
  spectr    0.9074  (-0.0822)
  mix       0.9225  (-0.0660)
  tsfresh   0.9109  (-0.0625)
time 38.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: copied vote_links' co-association voting into my file and replaced its spectral step with a truncated embedding — top_vectors(S, k=5) instead of k=7, unit-normalized 5-d embedding, then kmeans(k=7) on it, keeping the quantile normalization and all other parameters (maps=30, size=8, passes=100) identical. Verified my reimplementation reproduces the baseline exactly at k=7 (0.90046 on autocorr/seed 1), so the comparison isolates the embedding-dimension change.

Scores: mean 0.8361 vs current best 0.9009 (−0.065), worse on all five sets (rqa −0.020, autocorr −0.094, spectr −0.082, mix −0.066, tsfresh −0.063). A single-set probe showed the effect is monotone in the number of eigenvectors (k=4: 0.789, k=5: 0.799, k=6: 0.877, k=7: 0.900 on autocorr/seed 1).

Most likely reason: the premise was wrong — eigenvectors 6 and 7 are not noise but carry task signal. The co-association matrix from the voting maps has 7 meaningful clusters (matching the 7 tasks), so the top-7 eigenspace is exactly the informative subspace; truncating to 5 merges task directions and the k-means on the 5-d embedding cannot separate them. Dropping dimensions loses signal here rather than denoising.
