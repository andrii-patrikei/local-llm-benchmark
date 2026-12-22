# Rank-weighted nearest-neighbour test placement

After the ensemble returns gtr, compute Manhattan distances from each test row to all 432 clipped training rows. For each test row, take its 10 nearest training rows. Instead of using raw distance as weight, convert to within-neighbourhood rank (1=closest) and weight by 1/rank^2. Assign to the group with highest weighted vote.

Why: The rank transform equalizes influence across neighbours regardless of the absolute distance scale, which varies widely across feature sets. The current best uses inverse-square on raw distances, but on weak sets (rqa) distances to the 10th neighbour can be 3-5x those to the 1st, so the 1st dominates too much. Rank-based weights give a smoother, more robust consensus on ambiguous boundary rows.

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

## run_python test rank-weighted kNN placement vs current best on autocorr, seed 1

```python
import time
import numpy as np
from movement_lab import vote_links, dist, score

def cluster_rank(Ztr, Zte, seed, k=10):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr)
    idx = np.argsort(D, axis=1)[:, :k]
    w = 1.0 / np.arange(1, k + 1) ** 2
    votes = np.zeros((len(Zte), gtr.max() + 1))
    np.add.at(votes, (np.repeat(np.arange(len(Zte)), k), gtr[idx].ravel()), np.tile(w, len(Zte)))
    return gtr, votes.argmax(1)

def cluster_best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

for name, fn in (("rank_knn", cluster_rank), ("best", cluster_best)):
    t = time.time()
    out = score(fn, sets=("autocorr",), seeds=(1,), jobs=1)
    print(name, out, "%.1fs" % (time.time() - t))
```

```
script: scripts/step01.py
exit code: 0   time: 33.22 s
--- stdout ---
rank_knn {'autocorr': 0.8865740740740741, 'mean': 0.8865740740740741} 16.7s
best {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481} 16.4s

```

## run_python confirm rank-kNN vs best on two sets, two seeds

```python
import time
import numpy as np
from movement_lab import vote_links, dist, score

def cluster_rank(Ztr, Zte, seed, k=10):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr)
    idx = np.argsort(D, axis=1)[:, :k]
    w = 1.0 / np.arange(1, k + 1) ** 2
    votes = np.zeros((len(Zte), gtr.max() + 1))
    np.add.at(votes, (np.repeat(np.arange(len(Zte)), k), gtr[idx].ravel()), np.tile(w, len(Zte)))
    return gtr, votes.argmax(1)

def cluster_best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

t = time.time()
a = score(cluster_rank, sets=("autocorr", "rqa"), seeds=(1, 2), jobs=4)
b = score(cluster_best, sets=("autocorr", "rqa"), seeds=(1, 2), jobs=4)
print("rank_knn", a)
print("best", b)
print("total %.0fs" % (time.time() - t))
```

```
script: scripts/step02.py
exit code: 0   time: 33.44 s
--- stdout ---
rank_knn {'autocorr': 0.8935185185185185, 'rqa': 0.6412037037037037, 'mean': 0.7673611111111112}
best {'autocorr': 0.9016203703703703, 'rqa': 0.6400462962962963, 'mean': 0.7708333333333333}
total 33s

```

## score ensemble gtr kept; test rows placed by rank-weighted 10-NN (1/rank^2) instead of vote_links spectral placement

```python
import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    k = 10
    idx = np.argsort(dist(Zte, Ztr), axis=1)[:, :k]
    w = 1.0 / np.arange(1, k + 1) ** 2
    votes = np.zeros((len(Zte), gtr.max() + 1))
    np.add.at(votes, (np.repeat(np.arange(len(Zte)), k), gtr[idx].ravel()), np.tile(w, len(Zte)))
    return gtr, votes.argmax(1)
```

```
mean 0.8914, best so far 0.8944 on the same seeds: -0.0030 (standard error 0.0034; children better / worse: 12 / 20)
  rqa       0.6412  (+0.0035)
  autocorr  0.8958  (-0.0104)
  spectr    0.9780  (-0.0035)
  mix       0.9769  (-0.0012)
  tsfresh   0.9653  (-0.0035)
time 26.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: kept the ensemble's gtr from vote_links (30 maps, size 8) but replaced its spectral test placement with rank-weighted 10-nearest-neighbour voting on raw clipped features (Manhattan distance, weights 1/rank^2, group with highest weighted vote). Scores: mean 0.8914 vs. current best 0.8944 on the same seeds — difference -0.0030 (SE 0.0034; 12 children better, 20 worse). Only rqa improved slightly (+0.0035); autocorr dropped most (-0.0104). Conclusion: no improvement, within noise but leaning negative, so I did not rescue it with other settings. Most likely reason: the ensemble's placement already denoises by pooling 30 maps into a 7-dimensional similarity space, while rank-weighted kNN votes directly on 27 heavy-tailed raw features, where 10 local neighbours are noisy; the rank transform equalises neighbour influence but cannot recover that denoising, and on strong sets (autocorr) raw-distance neighbourhoods misplace boundary rows more often. The rank/weight equalisation helped only the weakest set (rqa), where absolute distance scale is most distorted.
