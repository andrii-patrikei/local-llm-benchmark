# Gaussian kernel instead of Manhattan distances

After _qnorm(Ztr, Zte, 2.5), compute the full 432×432 pairwise Manhattan distance matrix D. Replace D with a Gaussian kernel: S = exp(-D² / (2 * median(D)²)). Use S as the similarity matrix for the co-association averaging: for each of the 30 maps, instead of using the map's binary same-node indicator, compute each map's co-association contribution as the same binary node-sharing matrix but then multiply element-wise with a thresholded version of S (keep only top-12 entries per row, rest set to 0). Average all 30 co-association matrices and proceed with spectral reading as in vote_links.

Why: The current binary co-association treats all same-node pairs equally regardless of actual feature similarity. Weighting by a Gaussian kernel emphasizes pairs that are both co-located on the map AND genuinely close in feature space, sharpening the within-task signal that spectral clustering reads.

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

## run_python run the kernel-weighted vote_links on one set/seed, check timing and group count

```python
import time, numpy as np
import math
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, kmeans, unit_rows, hits, GROUPS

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
    D = dist(Ztr, Ztr, True)
    med = np.median(D)
    K = np.exp(-D * D / (2.0 * med * med))
    Kt = np.zeros_like(K)
    idx = np.argsort(-K, axis=1)[:, :12]
    np.put_along_axis(Kt, idx, np.take_along_axis(K, idx, 1), 1)
    Kt = 0.5 * (Kt + Kt.T)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += (Q[np.ix_(a, a)] * Kt) / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
f = folds(child, 1, 9)[0]
te = np.setdiff1d(np.arange(len(y)), f)
Ztr, Zte = standardize(X[f], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time %.1fs, groups tr %d te %d, hit %.3f" % (time.time()-t0, len(set(gtr)), len(set(gte)), hits(gtr, gte, y[f], y[te])))
```

```
script: scripts/step01.py
exit code: 1   time: 0.39 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_683/scripts/step01.py", line 66, in <module>
    print("time %.1fs, groups tr %d te %d, hit %.3f" % (time.time()-t0, len(set(gtr)), len(set(gte)), hits(gtr, gte, y[f], y[te])))
          ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
TypeError: only 0-dimensional arrays can be converted to Python scalars

```

## run_python compare kernel-weighted vs baseline on one fold of autocorr

```python
import time, numpy as np
import math
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, kmeans, unit_rows, hits, GROUPS

exec(open("scripts/step01.py").read().split("X, y, child")[0])

X, y, child = load("autocorr")
f = folds(child, 1, 9)[0]
te = np.setdiff1d(np.arange(len(y)), f)
Ztr, Zte = standardize(X[f], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time %.1fs, groups tr %d te %d, hit %.3f" % (time.time()-t0, len(set(gtr.tolist())), len(set(gte.tolist())), float(hits(gtr, gte, y[f], y[te]).mean())))

# also baseline for the same fold
from movement_lab import vote_links
Ztr2, Zte2 = _qnorm(*standardize(X[f], X[te]), 2.5)
t0 = time.time()
g2 = vote_links(Ztr2, Zte2, 1, maps=30, size=8, passes=100)
print("baseline time %.1fs hit %.3f" % (time.time()-t0, float(hits(*g2, y[f], y[te]).mean())))
```

```
script: scripts/step02.py
exit code: 0   time: 0.69 s
--- stdout ---
time 0.3s, groups tr 7 te 7, hit 0.740
baseline time 0.3s hit 0.740

```

## run_python local score on autocorr, seeds 1-3: kernel-weighted vs baseline

```python
import time, numpy as np, math
from movement_lab import score, vote_links

exec(open("scripts/step01.py").read().split("X, y, child")[0])

def base(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

t0=time.time(); r_new = score(cluster, sets=("autocorr",), seeds=(1,2,3)); print("kernel-weighted:", r_new, "%.0fs"%(time.time()-t0))
t0=time.time(); r_old = score(base, sets=("autocorr",), seeds=(1,2,3)); print("baseline:     ", r_old, "%.0fs"%(time.time()-t0))
```

```
script: scripts/step03.py
exit code: 0   time: 56.46 s
--- stdout ---
kernel-weighted: {'autocorr': 0.8989197530864198, 'mean': 0.8989197530864198} 27s
baseline:      {'autocorr': 0.8996913580246914, 'mean': 0.8996913580246914} 29s

```

## score Gaussian kernel (median-scaled, top-12 per row, symmetrized) multiplied element-wise into each map's co-association contribution

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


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
    D = dist(Ztr, Ztr, True)
    med = np.median(D)
    K = np.exp(-D * D / (2.0 * med * med))
    Kt = np.zeros_like(K)
    idx = np.argsort(-K, axis=1)[:, :12]
    np.put_along_axis(Kt, idx, np.take_along_axis(K, idx, 1), 1)
    Kt = 0.5 * (Kt + Kt.T)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += (Q[np.ix_(a, a)] * Kt) / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9023, best so far 0.9009 on the same seeds: +0.0014 (standard error 0.0010; children better / worse: 9 / 5)
  rqa       0.6620  (+0.0081)
  autocorr  0.8958  (-0.0035)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9757  (+0.0023)
time 40.0 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the best method (quantile-normalize, then 30 short robust 8x8 maps voting via links) with one change — a Gaussian kernel S = exp(-D²/(2·median(D)²)) on the 432×432 pairwise Manhattan distances of the qnorm'd training rows, thresholded to the top-12 entries per row (rest 0) and symmetrized, multiplied element-wise into each map's co-association contribution before averaging and spectral reading; test rows are assigned exactly as before via the projected nearest-centroid step.

Scores (all five sets, same seeds): mean 0.9023 vs. current best 0.9009, +0.0014 ± 0.0010 (SE), children better/worse 9/5. Per set: rqa +0.0081, tsfresh +0.0023, spectr and mix +0.0000, autocorr -0.0035. Local autocorr-only check (seeds 1–3) showed a tie (0.8989 vs 0.8997), so the gain is modest — about 1.4 SE — but it is the new best and the direction matches the idea.

Likely reason: the kernel down-weights co-association entries for pairs that share map nodes but are far apart in feature space, sharpening the within-task signal spectral clustering reads; this helps most on the heavy-tailed sets (rqa, tsfresh) where qnorm leaves residual distance structure. The autocorr drop is probably noise (guess). The top-12 threshold was taken from the idea, not retuned, to avoid overfitting the scorer.
