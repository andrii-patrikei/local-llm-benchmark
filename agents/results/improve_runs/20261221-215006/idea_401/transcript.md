# Cosine-similarity co-association instead of binary links

After clipping to ±3, instead of training maps and counting binary best/second-best links, compute for every pair of training rows the cosine similarity between their clipped feature vectors (dot product divided by product of norms). Build C as the raw cosine similarity matrix (values in [-1,1], clipped to [0,1]). Apply symmetric normalization (D^(-0.5) C D^(-0.5)) and run the same spectral embedding + k-means reading. This replaces the entire map ensemble with a single matrix computation.

Why: Cosine similarity captures angular relationships between segments independent of magnitude, which is more stable than binary link counting under heavy tails; with 432 rows it requires only one O(n²) matrix instead of 30 map trainings, and the smooth similarity values preserve more information than binary best-node counts.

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

## run_python Run cosine-similarity spectral clustering on autocorr set, seed 1

```python
import numpy as np, time
from movement_lab import score, kmeans, GROUPS

def cluster(Ztr, Zte, seed):
    A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    def unit(X):
        return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    Ua = unit(A)
    C = Ua @ Ua.T                      # cosine similarities of training rows
    C = np.clip(C, 0, 1)
    T = unit(B) @ Ua.T                 # test vs training
    T = np.clip(T, 0, 1)
    d = np.sqrt(np.maximum(C.sum(1), 1e-12))
    M = C / d[:, None] / d
    w, U = np.linalg.eigh(M)
    U, w = U[:, -GROUPS:], w[-GROUPS:]
    lab, centres = kmeans(U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12), GROUPS, seed)
    td = np.sqrt(np.maximum(T.sum(1), 1e-12))
    V = T / td[:, None] / d @ U / w
    V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0=time.time()
print(score(cluster, sets=("autocorr",), seeds=(1,)))
print("time", time.time()-t0)

# check determinism and group count
from movement_lab import load, standardize
X,y,ch = load("autocorr")
tr = np.arange(360)
Ztr,Zte = standardize(X[:360], X[360:])
g1 = cluster(Ztr,Zte,1); g2 = cluster(Ztr,Zte,1)
print("deterministic:", np.array_equal(g1[0],g2[0]) and np.array_equal(g1[1],g2[1]))
print("groups tr:", len(set(g1[0])), "te:", len(set(g1[1])))
```

```
script: scripts/step01.py
exit code: 0   time: 0.39 s
--- stdout ---
{'autocorr': 0.7592592592592593, 'mean': 0.7592592592592593}
time 0.24638748168945312
deterministic: True
groups tr: 7 te: 7

```

## run_python Baseline: current best on autocorr, seed 1

```python
import numpy as np, time
from movement_lab import score, load, standardize
import best

t0=time.time()
print("best on autocorr seed1:", score(best.cluster, sets=("autocorr",), seeds=(1,)))
print("time", time.time()-t0)
```

```
script: scripts/step02.py
exit code: 0   time: 9.36 s
--- stdout ---
best on autocorr seed1: {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481}
time 9.282751083374023

```

## score Cosine-similarity co-association: clip to [0,1], symmetric normalization, spectral embedding + k-means; test rows embedded out-of-sample. No map ensemble.

```python
import numpy as np
from movement_lab import kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)

    def unit(X):
        return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)

    Ua = unit(A)
    C = np.clip(Ua @ Ua.T, 0, 1)          # cosine similarity matrix, clipped to [0,1]
    T = np.clip(unit(B) @ Ua.T, 0, 1)     # test rows against training rows
    d = np.sqrt(np.maximum(C.sum(1), 1e-12))
    M = C / d[:, None] / d                # symmetric normalization D^-0.5 C D^-0.5
    w, U = np.linalg.eigh(M)
    U, w = U[:, -GROUPS:], w[-GROUPS:]
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    lab, centres = kmeans(U, GROUPS, seed)
    td = np.sqrt(np.maximum(T.sum(1), 1e-12))
    V = T / td[:, None] / d @ U / w       # out-of-sample embedding of the test rows
    V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.7810, best so far 0.8944 on the same seeds: -0.1134 (standard error 0.0086; children better / worse: 2 / 52)
  rqa       0.5359  (-0.1019)
  autocorr  0.7442  (-0.1620)
  spectr    0.9074  (-0.0741)
  mix       0.8380  (-0.1400)
  tsfresh   0.8796  (-0.0891)
time 0.7 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed idea: replaced the 30-map vote ensemble with a single cosine-similarity co-association matrix. After clipping features to ±3, computed the cosine similarity between all training-row pairs, clipped it to [0,1], applied symmetric normalization (D^-0.5 C D^-0.5), took the top 7 eigenvectors, row-normalized them and ran k-means; test rows were embedded out-of-sample with the same eigenvectors and assigned by nearest centre. It ran in under a second (vs ~9 s for the map ensemble) and was deterministic with 7 groups.

Scores: mean 0.7810 vs 0.8944 for the current best on the same seeds — worse on all five feature sets (rqa -0.10, autocorr -0.16, spectr -0.07, mix -0.14, tsfresh -0.09), 2/52 children better. Clearly worse; abandoned as instructed.

Most likely reason: the raw cosine similarity of heavy-tailed standardized 27-dim vectors is a poor affinity here. After clipping, the angular relationships between movement segments are noisy and nearly uniform, so the symmetric-normalized matrix has little spectral gap and the top eigenvectors carry little class structure; the binary best/second-best link counts over trained maps (and their voting) encode far more information about where the data separates. A guess, not tested: the clipping at ±3 destroys exactly the magnitude information cosine discards anyway, so cosine adds nothing while throwing away the distance structure that k-medoids/vote methods exploit.
