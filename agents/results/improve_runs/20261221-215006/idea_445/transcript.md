# Read consensus with medoid clusters

Build the averaged training co-association matrix C exactly as in vote_links, convert it to D=1-C, and obtain the seven training groups with pam(D,k=7). Place test rows by the same spectral procedure used for reading, but initialize its seven group representatives from the PAM groups rather than from an independent k-means run.

Why: PAM reading directly optimizes within-group co-association and avoids forcing spherical clusters in the spectral embedding. Using those groups to guide test assignment keeps this a change of group reading rather than a new feature or map architecture.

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

## run_python time one 8x8 robust map and check compiled core

```python
import time
import numpy as np
import movement_lab
from movement_lab import load, standardize, folds, train_map
import som_core
print("som_core lib:", som_core.lib() is not None)

X, y, ch = load("autocorr")
te = folds(ch, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
A = np.clip(Ztr, -3, 3)

t = time.time()
W = train_map(A, 1001, 8, passes=100)
print("one map (size 8, 100 passes): %.2f s" % (time.time() - t))
print("rows train/test:", len(A), len(Zte))
```

```
script: scripts/step01.py
exit code: 0   time: 0.14 s
--- stdout ---
som_core lib: True
one map (size 8, 100 passes): 0.06 s
rows train/test: 384 48

```

## run_python compare PAM-reading variants with the baseline on autocorr, seeds 1-2

```python
import os
os.environ["SOM_THREADS"] = "6"
import time
import numpy as np
from movement_lab import (load, standardize, folds, train_map, links, dist, top_vectors,
                          unit_rows, pam, score, hits, GROUPS)

MAPS, SIZE, PASSES = 30, 8, 100


def build(Ztr, Zte, seed):
    """S, T exactly as in vote_links."""
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(MAPS):
        W = train_map(Ztr, 1000 * seed + i, SIZE, passes=PASSES)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / MAPS
        T += Q[np.ix_(b, a)] / MAPS
    return S, T


def best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    from movement_lab import vote_links
    return vote_links(Ztr, Zte, seed, maps=MAPS, size=SIZE, passes=PASSES)


def variant_A(Ztr, Zte, seed):
    """PAM reading for training; test rows to nearest group centroid of unit_rows(U)."""
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = build(Ztr, Zte, seed)
    lab = pam(1 - S, GROUPS)
    w, U, d = top_vectors(S, GROUPS)
    V_ = unit_rows(U)
    centres = np.stack([V_[lab == j].mean(0) if (lab == j).any() else V_[j % len(V_)]
                        for j in range(GROUPS)])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def variant_C(Ztr, Zte, seed):
    """k-means on unit_rows(U) initialized from PAM group centroids (reading b)."""
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = build(Ztr, Zte, seed)
    pamlab = pam(1 - S, GROUPS)
    w, U, d = top_vectors(S, GROUPS)
    V_ = unit_rows(U)
    C0 = np.stack([V_[pamlab == j].mean(0) if (pamlab == j).any() else V_[j % len(V_)]
                   for j in range(GROUPS)])
    lab, centres = None, C0
    for _ in range(50):
        new = ((V_[:, None] - centres[None]) ** 2).sum(2).argmin(1)
        if lab is not None and np.array_equal(new, lab):
            break
        lab = new
        centres = np.stack([V_[lab == j].mean(0) if (lab == j).any() else centres[j]
                            for j in range(GROUPS)])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


t = time.time()
print("best   ", score(best, sets=("autocorr",), seeds=(1, 2)))
print("A(PAM) ", score(variant_A, sets=("autocorr",), seeds=(1, 2)))
print("C(km0) ", score(variant_C, sets=("autocorr",), seeds=(1, 2)))
print("total %.1f s" % (time.time() - t))
```

```
script: scripts/step02.py
exit code: 0   time: 24.73 s
--- stdout ---
best    {'autocorr': 0.9016203703703703, 'mean': 0.9016203703703703}
A(PAM)  {'autocorr': 0.8634259259259259, 'mean': 0.8634259259259259}
C(km0)  {'autocorr': 0.8819444444444444, 'mean': 0.8819444444444444}
total 24.6 s

```

## score PAM(1-S) reading of the consensus matrix; test rows assigned to the spectral centroids of the PAM groups instead of an independent k-means run.

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, pam, GROUPS

MAPS, SIZE, PASSES = 30, 8, 100


def cluster(Ztr, Zte, seed):
    """Consensus co-association read with PAM; test rows to the group centroids
    of the spectral embedding defined by those PAM groups."""
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(MAPS):
        W = train_map(Ztr, 1000 * seed + i, SIZE, passes=PASSES)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        ds = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / ds[:, None] / ds
        S += Q[np.ix_(a, a)] / MAPS
        T += Q[np.ix_(b, a)] / MAPS
    lab = pam(1 - S, GROUPS)                      # seven training groups, medoid reading
    w, U, dv = top_vectors(S, GROUPS)
    V_ = unit_rows(U)
    centres = np.stack([V_[lab == j].mean(0) if (lab == j).any() else V_[j % len(V_)]
                        for j in range(GROUPS)])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dv @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8069, best so far 0.8944 on the same seeds: -0.0875 (standard error 0.0053; children better / worse: 0 / 53)
  rqa       0.5903  (-0.0475)
  autocorr  0.8634  (-0.0428)
  spectr    0.8935  (-0.0880)
  mix       0.8264  (-0.1516)
  tsfresh   0.8611  (-0.1076)
time 25.6 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the vote_links consensus pipeline (30 short robust 8x8 maps, passes=100, clipped features at ±3 sd) was kept exactly; only the reading changed. The averaged training co-association matrix S was converted to D=1-S and the seven training groups were obtained with pam(D, k=7). Test rows were placed with the same spectral embedding as vote_links (top_vectors(S,7), unit rows), but the seven representatives were the centroids of unit_rows(U) within the PAM groups instead of an independent k-means run.

Scores: fixed scorer gave mean 0.8069 vs 0.8944 for the current best (-0.0875, SE 0.0053), worse on every one of the five feature sets (rqa -0.048, autocorr -0.043, spectr -0.088, mix -0.152, tsfresh -0.108), with 0 of 53 children better. A preliminary local run on autocorr (seeds 1-2) also showed the alternative reading (k-means initialized from the PAM centroids) below baseline (0.882 vs 0.902), so the change was not rescued.

Most likely reason (guess, not directly tested): PAM on the raw co-association matrix 1-S is driven by the magnitude of the similarities, i.e. by row sums — segments that link to many map nodes look "dissimilar to everything" — so the medoid reading splits the rows by how strongly they connect rather than by the spectral structure. The baseline's k-means on unit-normalized eigenvectors removes exactly this scale effect, and its centroids match the geometry of the test embedding; the PAM-derived centroids do not, so test rows are placed systematically worse.
