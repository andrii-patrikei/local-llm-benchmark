# Drop diagonal from co-association

After averaging the 30 maps' co-association matrices into C (432×432), zero out the diagonal (C[i,i] = 0 for all i). Feed the zeroed matrix into the existing top_vectors and spectral reading pipeline unchanged. This removes the self-similarity bias that may cause spectral clustering to favour keeping rows in their own cluster rather than merging across tasks.

Why: The diagonal contributes a constant offset to each row's total similarity, which can distort row-normalization and top-eigenvector selection; removing it lets the spectral embedding focus purely on inter-row affinities.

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

## run_python check diagonal-zeroed vote_links runs on autocorr seed 1

```python
import time, numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS

def vote_links_diag(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    np.fill_diagonal(S, 0.0)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links_diag(Ztr, Zte, seed)

import movement_lab as ml
t = time.time()
X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1, 9)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time()-t,1), "groups", len(set(gtr)|set(gte)), "acc", ml.hits(gtr,gte,y[tr],y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 1.95 s
--- stdout ---
time 1.9 groups 7 acc 0.9375

```

## score vote_links (30 maps, 8x8, 100 passes) with the co-association diagonal zeroed before top_vectors

```python
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS


def vote_links_diag(Ztr, Zte, seed, maps=30, size=8, passes=100):
    """vote_links with the self-similarity diagonal of the co-association matrix zeroed."""
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    np.fill_diagonal(S, 0.0)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links_diag(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8912, best so far 0.8944 on the same seeds: -0.0032 (standard error 0.0016; children better / worse: 8 / 18)
  rqa       0.6215  (-0.0162)
  autocorr  0.9062  (+0.0000)
  spectr    0.9815  (+0.0000)
  mix       0.9780  (+0.0000)
  tsfresh   0.9688  (+0.0000)
time 26.7 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: a copy of vote_links (30 robust 8x8 maps, 100 passes, features clipped to ±3) in which the accumulated row-level co-association matrix S has its diagonal zeroed (np.fill_diagonal(S, 0.0)) before top_vectors and the spectral reading, exactly as the idea specified; everything else unchanged.

Scores (all five sets, same seeds as the best): mean 0.8912 vs best 0.8944 (-0.0032, SE 0.0016; 8 children better / 18 worse). Per set: rqa -0.0162, autocorr 0.0000, spectr 0.0000, mix 0.0000, tsfresh 0.0000. The diagonal zeroing changes nothing on the four strong feature sets and clearly hurts the weak rqa set.

Likely reason: in vote_links the diagonal of S is not a nuisance offset — it is the dominant entry of each row (a row's self-affinity across 30 maps), and top_vectors' row-sum normalisation and the k-means embedding rely on it. Removing it shrinks row sums and lets noise-dominated off-diagonal entries weigh more, which destabilises the embedding, most visibly on the weak rqa features. The self-similarity bias the idea worried about is in fact what keeps a row anchored to its own neighbourhood during spectral clustering.

Conclusion: the idea does not improve the method; the current best (vote_links with intact diagonal, 0.8944) stands.
