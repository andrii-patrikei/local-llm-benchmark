# Spectral eigenvector scaling by inter-group gap

After computing the co-association matrix C and extracting the top 7 eigenvectors U via top_vectors on row-normalized C, measure the inter-group separation for each eigenvector column: compute k-means with k=7 on U, then for each eigenvector j compute the ratio of between-group variance to within-group variance (F-ratio). Scale each eigenvector column by its F-ratio before re-running k-means on the scaled U. This upweights eigenvectors that cleanly separate the 7 groups and downweights noisy ones.

Why: Not all 7 eigenvectors carry equal separation information — some capture noise or within-group structure. Reweighting by F-ratio emphasizes the dimensions that actually distinguish tasks, which should sharpen the spectral reading, especially on weak feature sets.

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
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python check the F-scaled spectral vote runs, timing, group count, rough accuracy

```python
import time
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, load, standardize, GROUPS

def _vote_scaled(Ztr, Zte, seed, maps=30, size=8, passes=100, scale=True):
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
    Uu = unit_rows(U)
    lab, centres = kmeans(Uu, GROUPS, seed)
    if scale:
        F = np.zeros(GROUPS)
        for j in range(GROUPS):
            col = Uu[:, j]
            gm = col.mean()
            between = sum((col[lab == g].mean() - gm) ** 2 * (lab == g).sum() for g in range(GROUPS)) / len(col)
            within = sum(((col[lab == g] - col[lab == g].mean()) ** 2).sum() for g in range(GROUPS)) / len(col)
            F[j] = between / max(within, 1e-12)
        lab, centres = kmeans(Uu * F, GROUPS, seed)
        f = F
    else:
        f = np.ones(GROUPS)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w) * f
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def cluster(Ztr, Zte, seed):
    return _vote_scaled(np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3), seed)

X, y, child = load("autocorr")
names = list(dict.fromkeys(child))
folds = {c: i % 9 for i, c in enumerate(names)}
fr = np.array([folds[c] for c in child])
tr = np.where(fr != 0)[0]; te = np.where(fr == 0)[0]
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time() - t0, 1), "groups tr", len(set(gtr)), "groups te", len(set(gte)))
print("train acc", (np.array([np.bincount(y[gtr==g], minlength=8)[1:].argmax() for g in range(7)]) [gte] == y[te]).mean() if False else "")
# quick hit estimate
from movement_lab import name_groups
name = np.append(name_groups(gtr, y[tr]), np.zeros(7, int))
print("fold0 acc", (name[np.minimum(gte, 7)] == y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 1.99 s
--- stdout ---
time 1.9 groups tr 7 groups te 7
train acc 
fold0 acc 0.9791666666666666

```

## run_python compare F-scaled vs plain spectral reading on 3 folds of two sets

```python
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, load, standardize, GROUPS, name_groups

def _vote_scaled(Ztr, Zte, seed, maps=30, size=8, passes=100, scale=True):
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
    Uu = unit_rows(U)
    lab, centres = kmeans(Uu, GROUPS, seed)
    if scale:
        F = np.zeros(GROUPS)
        for j in range(GROUPS):
            col = Uu[:, j]
            gm = col.mean()
            between = sum((col[lab == g].mean() - gm) ** 2 * (lab == g).sum() for g in range(GROUPS)) / len(col)
            within = sum(((col[lab == g] - col[lab == g].mean()) ** 2).sum() for g in range(GROUPS)) / len(col)
            F[j] = between / max(within, 1e-12)
        lab, centres = kmeans(Uu * F, GROUPS, seed)
        f = F
    else:
        f = np.ones(GROUPS)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w) * f
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def acc(Ztr, ytr, Zte, yte, seed, scale):
    gtr, gte = _vote_scaled(Ztr, Zte, seed, scale=scale)
    name = np.append(name_groups(gtr, ytr), np.zeros(7, int))
    return (name[np.minimum(gte, 7)] == yte).mean()

for s in ("autocorr", "rqa"):
    X, y, child = load(s)
    names = list(dict.fromkeys(child))
    fr = {c: i % 9 for i, c in enumerate(names)}
    f = np.array([fr[c] for c in child])
    for fold in (0, 1, 2):
        tr, te = np.where(f != fold)[0], np.where(f == fold)[0]
        Ztr, Zte = standardize(X[tr], X[te])
        a0 = acc(Ztr, y[tr], Zte, y[te], 1, False)
        a1 = acc(Ztr, y[tr], Zte, y[te], 1, True)
        print(s, "fold", fold, "unscaled", round(a0, 4), "scaled", round(a1, 4))
```

```
script: scripts/step02.py
exit code: 0   time: 21.15 s
--- stdout ---
autocorr fold 0 unscaled 0.9792 scaled 0.9792
autocorr fold 1 unscaled 0.875 scaled 0.875
autocorr fold 2 unscaled 0.8958 scaled 0.8958
rqa fold 0 unscaled 0.625 scaled 0.6458
rqa fold 1 unscaled 0.5208 scaled 0.5417
rqa fold 2 unscaled 0.5417 scaled 0.5417

```

## score vote_links 30x8 with F-ratio-scaled eigenvector columns before k-means

```python
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    """vote_links (30 short robust maps, 8x8, 100 passes) but the spectral reading
    is sharpened: each of the 7 eigenvector columns is scaled by its F-ratio
    (between/within group variance under a k=7 k-means partition) before k-means
    re-runs on the scaled columns."""
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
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
    Uu = unit_rows(U)
    lab, centres = kmeans(Uu, GROUPS, seed)
    F = np.zeros(GROUPS)
    n = len(Uu)
    for j in range(GROUPS):
        col = Uu[:, j]
        gm = col.mean()
        between = 0.0
        within = 0.0
        for g in range(GROUPS):
            m = lab == g
            if m.any():
                between += (col[m].mean() - gm) ** 2 * m.sum()
                within += ((col[m] - col[m].mean()) ** 2).sum()
        F[j] = (between / n) / max(within / n, 1e-12)
    lab, centres = kmeans(Uu * F, GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w) * F
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8889, best so far 0.8944 on the same seeds: -0.0056 (standard error 0.0031; children better / worse: 16 / 30)
  rqa       0.6273  (-0.0104)
  autocorr  0.9109  (+0.0046)
  spectr    0.9826  (+0.0012)
  mix       0.9606  (-0.0174)
  tsfresh   0.9630  (-0.0058)
time 23.6 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: vote_links (30 short robust 8x8 maps) whose spectral reading is sharpened — after top_vectors on the row-normalized co-association matrix, a first k-means(k=7) partition gives each eigenvector column an F-ratio (between/within group variance), the columns are scaled by it, and k-means is re-run on the scaled columns (test rows projected and scaled identically). Local 3-fold checks showed no change on autocorr and small gains on rqa, but the fixed scorer says mean 0.8889 vs best 0.8944 (−0.0056, SE 0.0031; rqa −0.0104, mix −0.0174, autocorr +0.0046, spectr +0.0012, tsfresh −0.0058). Conclusion: F-ratio eigenvector scaling does not improve the method; it is slightly worse. Most likely reason (guess, not tested): k-means overfits noise, so even noise-dominated eigenvector columns get spuriously large between/within ratios, and the scaling amplifies those noisy directions while the eigenvalue ordering from top_vectors already ranks signal strength — the local rqa gains did not generalize to the full scorer.
