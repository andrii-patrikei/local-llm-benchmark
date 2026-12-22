# Laplacian eigenmap with adaptive k for reading

After building the averaged co-association matrix C (432×432), instead of using top_vectors and k-means on eigenvectors, use sklearn-free spectral reading with an adaptive neighborhood: for each row, set k_i = max(5, int(0.02 * 432)) = 8 nearest neighbors by C value. Build a sparse affinity matrix W where W[i,j] = C[i,j] if j is in i's top-k or i is in j's top-k (symmetric mutual union), else 0. Compute the normalized Laplacian L = I - D^(-1/2) W D^(-1/2). Extract eigenvectors 2..8 (skip the trivial first eigenvector) and run k-means(k=7) on the rows of this eigenvector matrix (row-normalized). For test placement, project test rows onto the eigenvector space using Nyström extension via C[t,j] for all training j.

Why: The current top_vectors uses row-sum normalization on the dense C matrix, which lets hub rows dominate. An adaptive-k mutual-union sparsification keeps only the strongest local connections, making the Laplacian eigenvectors capture local cluster structure rather than global connectivity. Skipping eigenvector 1 removes the trivially positive component that can distort k-means in high dimensions.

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

## run_python Functional + timing check of the Laplacian eigenmap reading on autocorr

```python
import numpy as np, time
from movement_lab import load, standardize, folds, train_map, dist, links, kmeans, unit_rows, GROUPS

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # adaptive-k mutual-union sparsification
    k = max(5, int(0.02 * n))
    top = np.argsort(-S, axis=1)[:, :k]
    A = np.zeros((n, n))
    rows = np.repeat(np.arange(n), k); cols = top.ravel()
    A[rows, cols] = S[rows, cols]
    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0.0)
    dA = np.maximum(A.sum(1), 1e-9)
    An = A / np.sqrt(dA)[:, None] / np.sqrt(dA)[None, :]
    w, v = np.linalg.eigh(An)
    nu = w[-8:-1]; U = v[:, -8:-1]
    nu = np.where(np.abs(nu) < 1e-8, 1e-8, nu)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    dt = np.maximum(T.sum(1), 1e-12)
    V = (T / np.sqrt(dt)[:, None]) @ (U / np.sqrt(dA)[None, :]) / nu[None, :]
    gte = ((unit_rows(V)[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte

X, y, child = load("autocorr")
for seed in (1, 2):
    te = folds(child, seed, 9)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    t0 = time.time()
    gtr, gte = cluster(Ztr, Zte, seed)
    print(seed, "train rows", len(gtr), "groups", sorted(set(gtr)), "test groups", sorted(set(gte)),
          "time %.1fs" % (time.time()-t0))
```

```
script: scripts/step01.py
exit code: 1   time: 1.97 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_505/scripts/step01.py", line 42, in <module>
    gtr, gte = cluster(Ztr, Zte, seed)
               ~~~~~~~^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_505/scripts/step01.py", line 32, in cluster
    V = (T / np.sqrt(dt)[:, None]) @ (U / np.sqrt(dA)[None, :]) / nu[None, :]
                                      ~~^~~~~~~~~~~~~~~~~~~~~~
ValueError: operands could not be broadcast together with shapes (384,7) (1,384) 

```

## run_python Re-test fixed Laplacian eigenmap reading on autocorr

```python
import numpy as np, time
from movement_lab import load, standardize, folds, train_map, dist, links, kmeans, unit_rows, GROUPS

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    k = max(5, int(0.02 * n))
    top = np.argsort(-S, axis=1)[:, :k]
    A = np.zeros((n, n))
    rows = np.repeat(np.arange(n), k); cols = top.ravel()
    A[rows, cols] = S[rows, cols]
    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0.0)
    dA = np.maximum(A.sum(1), 1e-9)
    An = A / np.sqrt(dA)[:, None] / np.sqrt(dA)[None, :]
    w, v = np.linalg.eigh(An)
    nu = w[-8:-1]; U = v[:, -8:-1]
    nu = np.where(np.abs(nu) < 1e-8, 1e-8, nu)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    dt = np.maximum(T.sum(1), 1e-12)
    V = (T / np.sqrt(dt)[:, None]) @ (U / np.sqrt(dA)[:, None]) / nu[None, :]
    gte = ((unit_rows(V)[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte

X, y, child = load("autocorr")
for seed in (1, 2):
    te = folds(child, seed, 9)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    t0 = time.time()
    gtr, gte = cluster(Ztr, Zte, seed)
    print(seed, "groups", sorted(set(gtr)), "test groups", sorted(set(gte)),
          "time %.1fs" % (time.time()-t0))
```

```
script: scripts/step02.py
exit code: 0   time: 3.82 s
--- stdout ---
1 groups [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)] test groups [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)] time 1.9s
2 groups [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)] test groups [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)] time 1.8s

```

## score First scoring of the adaptive-k mutual-union Laplacian eigenmap reading

```python
import numpy as np
from movement_lab import train_map, dist, links, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)

    # co-association matrix from short robust maps (as in vote_links)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps

    # adaptive-k mutual-union sparsification of C
    k = max(5, int(0.02 * n))
    top = np.argsort(-S, axis=1)[:, :k]
    A = np.zeros((n, n))
    rows = np.repeat(np.arange(n), k)
    cols = top.ravel()
    A[rows, cols] = S[rows, cols]
    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0.0)

    # normalized Laplacian eigenmap, skipping the trivial eigenvector
    dA = np.maximum(A.sum(1), 1e-9)
    An = A / np.sqrt(dA)[:, None] / np.sqrt(dA)[None, :]
    w, v = np.linalg.eigh(An)
    nu = w[-8:-1]
    U = v[:, -8:-1]
    nu = np.where(np.abs(nu) < 1e-8, 1e-8, nu)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)

    # Nyström extension of the test rows onto the eigenvector space
    dt = np.maximum(T.sum(1), 1e-12)
    V = (T / np.sqrt(dt)[:, None]) @ (U / np.sqrt(dA)[:, None]) / nu[None, :]
    gte = ((unit_rows(V)[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte
```

```
mean 0.7750, best so far 0.8944 on the same seeds: -0.1194 (standard error 0.0057; children better / worse: 0 / 54)
  rqa       0.6435  (+0.0058)
  autocorr  0.7338  (-0.1725)
  spectr    0.8958  (-0.0856)
  mix       0.7581  (-0.2199)
  tsfresh   0.8438  (-0.1250)
time 22.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the adaptive-k Laplacian eigenmap reading on top of the vote_links co-association machinery. I replicated the 30 short robust maps (size 8, 100 passes) to get the averaged co-association matrix S (training) and T (test→train), then replaced vote_links' dense top_vectors+k-means reading with: k = max(5, 0.02·n) nearest neighbors per row, a symmetric mutual-union sparse affinity A (A[i,j]=S[i,j] if j in i's top-k or i in j's top-k, zero diagonal), the normalized Laplacian I−D^(−1/2)AD^(−1/2) eigenvectors 2..8 (top-8 by eigenvalue, trivial one dropped), row-normalized k-means (k=7, seed) on those eigenvectors, and a Nyström extension of test rows via T[t,j] divided by eigenvalues, then nearest-centre assignment. It runs in ~2 s per fold and always yields 7 groups.

Score: mean 0.7750 vs current best 0.8944 on the same seeds (−0.1194, SE 0.0057). Worse on autocorr (−0.17), mix (−0.22), tsfresh (−0.13), spectr (−0.09); only rqa +0.006 (noise). The idea fails clearly.

Most likely reason (guess): the mutual-union sparsification with k≈8 destroys the global co-association structure that vote_links' dense row-normalized reading relies on. On a sparse graph the largest eigenvectors are not one trivial component but several near-1 component indicators, so dropping only "eigenvector 1" leaves component-membership directions dominating the embedding; k-means then splits by graph components rather than tasks. Additionally, dividing the Nyström extension by small retained eigenvalues amplifies noise in the test projection. The dense top_vectors reading of the same S matrix is what actually carries the task structure, and the sparsified eigenmap reading loses it.
