# Mahalanobis assignment to spectral clusters

Inside vote_links, after obtaining training embedding U, labels lab, centres, and test embedding V, replace Euclidean centroid assignment. For each cluster, compute its covariance of U rows, regularise it by adding 0.1*(trace/dimension)*I, and assign each test row to the cluster minimising (V-centre) transpose times inverse covariance times (V-centre).

Why: Clusters in the spectral embedding are anisotropic, so isotropic centroid distance confuses elongated, overlapping groups such as shuttle run and bench jumping. Precision-weighted distance accounts for each cluster's spread and orientation instead of treating all directions equally.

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

... [10432 characters cut] ...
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

## run_python Test Mahalanobis variant on rqa seed 1

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, score

def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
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
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    dim = Uu.shape[1]
    dists = np.empty((len(V), GROUPS))
    for j in range(GROUPS):
        rows = Uu[lab == j]
        if len(rows) < 2:
            dists[:, j] = ((V - centres[j])**2).sum(1)
            continue
        cov = np.cov(rows, rowvar=False)
        cov = cov + 0.1 * (np.trace(cov) / dim) * np.eye(dim)
        inv = np.linalg.inv(cov)
        diff = V - centres[j]
        dists[:, j] = np.einsum('ij,jk,ik->i', diff, inv, diff)
    return lab, dists.argmin(1)

t=time.time()
print(score(cluster, sets=("rqa",), seeds=(1,)), "time", round(time.time()-t,1))

```

```
script: scripts/step01.py
exit code: 0   time: 1.4 s
--- stdout ---
{'rqa': 0.8009259259259259, 'mean': 0.8009259259259259} time 1.3

```

## run_python Baseline best on rqa seed 1 for comparison

```python
import time
from movement_lab import score
from best import cluster
t=time.time()
print(score(cluster, sets=("rqa",), seeds=(1,)), "time", round(time.time()-t,1))

```

```
script: scripts/step02.py
exit code: 0   time: 1.38 s
--- stdout ---
{'rqa': 0.8055555555555556, 'mean': 0.8055555555555556} time 1.3

```

## score Mahalanobis assignment to spectral clusters in vote_links

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(b, a)] / 20
    w, U, d = top_vectors(S, GROUPS)
    Uu = unit_rows(U)
    lab, centres = kmeans(Uu, GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    dim = Uu.shape[1]
    dists = np.empty((len(V), GROUPS))
    for j in range(GROUPS):
        rows = Uu[lab == j]
        if len(rows) < 2:
            dists[:, j] = ((V - centres[j]) ** 2).sum(1)
            continue
        cov = np.cov(rows, rowvar=False)
        cov = cov + 0.1 * (np.trace(cov) / dim) * np.eye(dim)
        inv = np.linalg.inv(cov)
        diff = V - centres[j]
        dists[:, j] = np.einsum('ij,jk,ik->i', diff, inv, diff)
    return lab, dists.argmin(1)

```

```
mean 0.8837, best so far 0.8872 on the same seeds: -0.0035 (standard error 0.0019; children better / worse: 3 / 7)
  rqa       0.8050  (-0.0058)
  autocorr  0.9624  (-0.0012)
time 2.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the Mahalanobis variant of best vote_links (maps=20, size=7, passes=200): covariances of unit-row spectral embedding per k-means cluster, regularised by 0.1*(trace/dim)*I, test rows assigned by inverse-covariance distance instead of Euclidean centroid distance. Full scorer: mean 0.8837 vs best 0.8872 (-0.0035), rqa 0.8050 (-0.0058), autocorr 0.9624 (-0.0012). Not a win; single rqa seed 1 was 0.8009 vs 0.8056 baseline. Most likely reason (guess, untested): in the 7-D unit-normalised spectral embedding the clusters are not sufficiently anisotropic / the per-cluster covariances are noisy, so precision weighting distorts boundaries rather than helping elongated overlapping groups.
