# Symmetric co-association with degree normalization

After the 30 maps produce the count matrix C, compute row sums d_i = sum of C[i,:] for each row. Then normalize: S[i,j] = C[i,j] / sqrt(d_i * d_j) (cosine-like normalization of the co-association matrix). Set diagonal to 0, symmetrize, then pass to spectral reading with k=7. This down-weights hub nodes that accumulate many links due to being in dense regions.

Why: Without degree normalization, rows in dense feature clusters accumulate disproportionately high co-association counts, creating hub effects that spectral clustering may exploit as spurious structure; degree normalization equalizes the influence of each row's connectivity pattern.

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

## run_python check the new co-association method runs and its timing on one fold

```python
import math, time
import numpy as np
from movement_lab import (train_map, dist, links, top_vectors, unit_rows, kmeans,
                          load, standardize, folds, hits, score)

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
    N, M = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((N, N))
    T = np.zeros((M, N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W)
        S += C[np.ix_(a, a)]
        T += C[np.ix_(b, a)]
    d = np.maximum(S.sum(1), 1e-9)
    S /= np.sqrt(np.outer(d, d))
    np.fill_diagonal(S, 0.0)
    w, U, _ = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    t = np.maximum(T.sum(1), 1e-9)
    Tn = T / np.sqrt(np.outer(t, d))
    V = unit_rows((Tn @ U) / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

# quick single-fold check
X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
dt = time.time() - t0
print("time %.1fs, groups tr=%d te=%d, acc=%.3f" % (dt, len(set(gtr.tolist())), len(set(gte.tolist())), hits(gtr, gte, y[tr], y[te])))
```

```
script: scripts/step01.py
exit code: 1   time: 2.37 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_697/scripts/step01.py", line 67, in <module>
    print("time %.1fs, groups tr=%d te=%d, acc=%.3f" % (dt, len(set(gtr.tolist())), len(set(gte.tolist())), hits(gtr, gte, y[tr], y[te])))
          ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
TypeError: only 0-dimensional arrays can be converted to Python scalars

```

## run_python verify new method runs, timing, group count, and one-fold accuracy vs best

```python
import math, time
import numpy as np
from movement_lab import (train_map, dist, links, top_vectors, unit_rows, kmeans,
                          load, standardize, folds, hits, score, vote_links)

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
    N, M = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((N, N))
    T = np.zeros((M, N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W)
        S += C[np.ix_(a, a)]
        T += C[np.ix_(b, a)]
    d = np.maximum(S.sum(1), 1e-9)
    S /= np.sqrt(np.outer(d, d))
    np.fill_diagonal(S, 0.0)
    w, U, _ = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    t = np.maximum(T.sum(1), 1e-9)
    Tn = T / np.sqrt(np.outer(t, d))
    V = unit_rows((Tn @ U) / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
dt = time.time() - t0
acc_new = float(hits(gtr, gte, y[tr], y[te]).mean())
print("new: time %.1fs, groups=%d/%d, acc=%.3f" % (dt, len(set(gtr.tolist())), len(set(gte.tolist())), acc_new))
gtr2, gte2 = vote_links(_qnorm(X[tr], X[te], 2.5)[0], _qnorm(X[tr], X[te], 2.5)[1], 1, maps=30, size=8, passes=100)
print("best vote_links on same fold: acc=%.3f" % float(hits(gtr2, gte2, y[tr], y[te]).mean()))
```

```
script: scripts/step02.py
exit code: 0   time: 4.29 s
--- stdout ---
new: time 2.1s, groups=7/7, acc=0.938
best vote_links on same fold: acc=0.938

```

## score Raw co-association counts over 30 maps, single degree normalization S[i,j]/sqrt(d_i d_j), zero diagonal, spectral k=7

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
    N, M = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((N, N))
    T = np.zeros((M, N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W)
        S += C[np.ix_(a, a)]
        T += C[np.ix_(b, a)]
    d = np.maximum(S.sum(1), 1e-9)
    S /= np.sqrt(np.outer(d, d))
    np.fill_diagonal(S, 0.0)
    w, U, _ = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    t = np.maximum(T.sum(1), 1e-9)
    Tn = T / np.sqrt(np.outer(t, d))
    V = unit_rows((Tn @ U) / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8998, best so far 0.9009 on the same seeds: -0.0012 (standard error 0.0012; children better / worse: 7 / 10)
  rqa       0.6505  (-0.0035)
  autocorr  0.8970  (-0.0023)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9745  (+0.0012)
time 27.4 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed method: kept the best pipeline (quantile-normalized features, 30 short robust 8x8 SOMs), but instead of normalizing each map's link matrix by its degrees, accumulated the RAW co-association counts C over the 30 maps (train-train S and test-train T), then applied a single symmetric degree normalization S[i,j] = C[i,j]/sqrt(d_i*d_j) with d_i the row sums, zeroed the diagonal (already zero in the raw counts), and read 7 groups via spectral clustering (top eigenvectors, unit rows, k-means); test rows were embedded with the same bipartite normalization T/sqrt(t_i*d_j) and assigned to the nearest centre in the eigenvector space.

Result (score, 5 seeds, all five sets): mean 0.8998 vs current best 0.9009, difference -0.0012 (SE 0.0012; 7 children better, 10 worse) — a statistical tie, with tiny losses on rqa and autocorr and a tiny gain on tsfresh.

Likely reason: the hub effect the idea targets is already largely removed by the per-map degree normalization in the original vote_links (each map's link matrix is divided by its row sums before averaging), so a single global degree normalization on the accumulated counts changes little; the co-association structure that spectral clustering uses is dominated by the map geometry, not by node degrees. Guess: the per-map normalization and the final normalization are redundant, so the extra step is a no-op rather than a fix.
