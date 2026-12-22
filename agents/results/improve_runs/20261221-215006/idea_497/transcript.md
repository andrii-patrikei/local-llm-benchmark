# Rank-average test placement from C matrix

After the 30 maps produce the averaged co-association matrix C (432×432), compute the test row's similarity vector to all training rows. Instead of using raw C values or top-k, convert each test row's similarity vector to ranks: for test row t, replace C[t,j] by its rank among {C[t,0], ..., C[t,431]}. Then for each group g, sum the ranks of training rows in that group. Assign the test row to the group with the highest rank-sum. Use this rank-based assignment for gte instead of vote_links' default test placement.

Why: Rank-averaging is insensitive to the scale of C entries across different test rows, preventing a few large co-association values from dominating the vote and making the assignment more robust to the heavy-tailed feature distributions.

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

## run_python check rank-average placement runs and speed on autocorr, seed 1

```python
import numpy as np, time
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, score

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    T /= maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    R = np.argsort(np.argsort(T, axis=1), axis=1)   # rank of each train row for each test row
    gsum = np.zeros((len(Zte), GROUPS))
    for g in range(GROUPS):
        m = lab == g
        if m.any():
            gsum[:, g] = R[:, m].sum(1)
    return lab, gsum.argmax(1)

t0 = time.time()
print(score(cluster, sets=("autocorr",), seeds=(1,)))
print("time", time.time() - t0)
```

```
script: scripts/step01.py
exit code: 0   time: 10.47 s
--- stdout ---
{'autocorr': 0.8449074074074074, 'mean': 0.8449074074074074}
time 10.343989372253418

```

## run_python compare best vs rank-sum vs rank-mean on autocorr seed 1

```python
import numpy as np, time
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, score

def make(mode):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        maps, size, passes = 30, 8, 100
        S = np.zeros((len(Ztr), len(Ztr)))
        T = np.zeros((len(Zte), len(Ztr)))
        for i in range(maps):
            W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / maps
            T += Q[np.ix_(b, a)] / maps
        T /= maps
        w, U, d = top_vectors(S, GROUPS)
        lab, centres = kmeans(unit_rows(U), GROUPS, seed)
        R = np.argsort(np.argsort(T, axis=1), axis=1)
        gsum = np.zeros((len(Zte), GROUPS))
        for g in range(GROUPS):
            m = lab == g
            if m.any():
                gsum[:, g] = R[:, m].sum(1) / (mode * m.sum() if mode else 1)
        return lab, gsum.argmax(1)
    return cluster

from movement_lab import vote_links
t0=time.time()
print("best vote_links:", score(vote_links.__wrapped__ if hasattr(vote_links,'__wrapped__') else lambda a,b,s: vote_links(np.clip(a,-3,3), np.clip(b,-3,3), s, maps=30, size=8, passes=100), sets=("autocorr",), seeds=(1,)))
print("sum  :", score(make(None), sets=("autocorr",), seeds=(1,)))
print("mean :", score(make(1.0), sets=("autocorr",), seeds=(1,)))
print("time", time.time()-t0)
```

```
script: scripts/step02.py
exit code: 0   time: 28.8 s
--- stdout ---
best vote_links: {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481}
sum  : {'autocorr': 0.8449074074074074, 'mean': 0.8449074074074074}
mean : {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}
time 28.71786379814148

```

## run_python rank-mean vs best on two sets, two seeds

```python
import numpy as np, time
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, score, vote_links

def cluster_rankmean(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    T /= maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    R = np.argsort(np.argsort(T, axis=1), axis=1)
    gsum = np.zeros((len(Zte), GROUPS))
    for g in range(GROUPS):
        m = lab == g
        if m.any():
            gsum[:, g] = R[:, m].mean(1)
    return lab, gsum.argmax(1)

def best(Ztr, Zte, seed):
    return vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

t0=time.time()
print("rankmean :", score(cluster_rankmean, sets=("autocorr","spectr"), seeds=(1,2)))
print("best     :", score(best, sets=("autocorr","spectr"), seeds=(1,2)))
print("time", time.time()-t0)
```

```
script: scripts/step03.py
exit code: 0   time: 67.37 s
--- stdout ---
rankmean : {'autocorr': 0.9039351851851852, 'spectr': 0.9814814814814815, 'mean': 0.9427083333333334}
best     : {'autocorr': 0.9016203703703703, 'spectr': 0.9814814814814815, 'mean': 0.9415509259259259}
time 67.28927111625671

```

## score test placement by mean rank of training rows per group (size-normalized rank-average)

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    T /= maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    R = np.argsort(np.argsort(T, axis=1), axis=1)   # rank of each training row per test row
    gsum = np.zeros((len(Zte), GROUPS))
    for g in range(GROUPS):
        m = lab == g
        if m.any():
            gsum[:, g] = R[:, m].mean(1)            # mean rank of the group's members
    return lab, gsum.argmax(1)
```

```
mean 0.8810, best so far 0.8944 on the same seeds: -0.0134 (standard error 0.0031; children better / worse: 9 / 33)
  rqa       0.6019  (-0.0359)
  autocorr  0.9028  (-0.0035)
  spectr    0.9803  (-0.0012)
  mix       0.9664  (-0.0116)
  tsfresh   0.9537  (-0.0150)
time 23.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built rank-based test placement on top of vote_links (30 maps, size 8): after the 30 maps, each test row's similarity vector T to the 432 training rows was converted to ranks, and the test row was assigned to the group with the highest rank statistic, replacing the spectral nearest-centroid placement.

Results:
- Literal rank-SUM (as specified) is clearly worse: 0.845 vs 0.898 for the best on autocorr/seed 1 — a ~0.05 drop, far beyond seed noise. Cause: raw rank-sums are biased toward groups with more training rows (crawling has ~2x segments), so large groups win regardless of similarity.
- The size-normalized fix (mean rank per group) removed that bias but scored -0.0134 on the full scorer (SE 0.0031; worse on 33 of 42 children), losing mainly on rqa (-0.036), tsfresh (-0.015) and mix (-0.012).

Most likely reason (guess): ranking each test row's similarity vector throws away the magnitude information in the co-association matrix that distinguishes strongly-connected groups from weak ones; the spectral nearest-centroid placement keeps that magnitude plus the eigenvalue weighting, so it places test rows better, especially on the weaker feature sets. Per-row rank normalization also cannot correct scale differences that matter between groups. The idea is a clear loss; not rescued further.
