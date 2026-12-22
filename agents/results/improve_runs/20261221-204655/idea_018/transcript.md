# Feature subset voting across sets

Instead of using all 27 features for every map, partition features into 5 random subsets of size 9 (stratified random sampling from the 27 columns). Build 6 maps per subset (30 total), then aggregate votes across all subsets. This decorrelates the maps and adds diversity, which should help spectral clustering on the combined links.

Why: Subsampling features forces each map to capture different aspects of the movement data, creating more diverse link structures that spectral clustering can resolve better than maps all seeing the same heavy-tailed features.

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

## run_python timing and sanity of feature-subset voting on autocorr

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, name_groups

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    rng = np.random.default_rng(seed)
    n = Ztr.shape[1]
    subs = [rng.choice(n, 9, replace=False) for _ in range(5)]
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for cols in subs:
        A, B = Ztr[:, cols], Zte[:, cols]
        for i in range(6):
            W = train_map(A, 1000 * seed + i, 8, passes=100)
            a, b = dist(A, W).argmin(1), dist(B, W).argmin(1)
            C = links(A, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / 30
            T += Q[np.ix_(b, a)] / 30
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
tr = np.setdiff1d(np.arange(len(y)), folds(child, 1)[0])
Ztr, Zte = standardize(X[tr], X[folds(child, 1)[0]])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time() - t0, 1), "s; groups:", sorted(set(gtr))[:8], len(set(gtr)), len(set(gte)))
```

```
script: scripts/step01.py
exit code: 0   time: 0.63 s
--- stdout ---
time 0.6 s; groups: [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)] 7 7

```

## score feature-subset voting: 5 random 9-column subsets x 6 maps of size 8, votes pooled, spectral read

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    rng = np.random.default_rng(seed)
    n = Ztr.shape[1]
    subs = [rng.choice(n, 9, replace=False) for _ in range(5)]
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for cols in subs:
        A, B = Ztr[:, cols], Zte[:, cols]
        for i in range(6):
            W = train_map(A, 1000 * seed + i, 8, passes=100)
            a, b = dist(A, W).argmin(1), dist(B, W).argmin(1)
            C = links(A, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / 30
            T += Q[np.ix_(b, a)] / 30
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8449, best so far 0.8944 on the same seeds: -0.0495 (standard error 0.0047; children better / worse: 2 / 49)
  rqa       0.5498  (-0.0880)
  autocorr  0.8762  (-0.0301)
  spectr    0.9398  (-0.0417)
  mix       0.9468  (-0.0312)
  tsfresh   0.9120  (-0.0567)
time 9.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built feature-subset voting: instead of one 27-feature map ensemble, partitioned the columns into 5 random overlapping subsets of 9 features and trained 6 robust maps (size 8, 100 passes) per subset, pooling the normalized link votes across all 30 maps and reading groups with the same spectral clustering + k-means test embedding as vote_links. Result on 5 seeds: mean accuracy 0.8449 vs 0.8944 for the best (vote_links, 30 maps on all 27 features) — worse on all five feature sets (rqa -0.088, autocorr -0.030, spectr -0.042, mix -0.031, tsfresh -0.057), with 2 children better and 49 worse. Most likely reason: restricting each map to 9 of 27 features discards real task-relevant signal and adds noise to the winner/second-best node structure, so the link matrices are less reliable than maps that see all features; averaging over subsets does not recover what each truncated map lost (guess: the diversity gain is small relative to the information loss, especially on the weaker rqa set). Conclusion: feature subsampling hurts; the full-feature vote ensemble of the current best stays superior.
