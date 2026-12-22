# Alpha=0.03 fixed for all maps

Keep clipping at ±3, 30 maps, size=8, passes=100. But change the learning rate from alpha=(0.05, 0.01) to alpha=(0.03, 0.03) — a constant, lower learning rate. This reduces the initial aggressive prototype movement that can overshoot on heavy-tailed features, while the constant rate avoids the late-stage jitter that the decay-to-0.01 schedule may not fully suppress in 100 passes.

Why: A gentler, constant learning rate may produce more stable prototypes on heavy-tailed data where large early steps cause prototype oscillation; the current schedule's high initial alpha can distort the link structure on outlier-rich features like tsfresh.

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

## run_python Test alpha=(0.03,0.03) variant on one set/seed

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100, alpha=(0.03, 0.03))
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

import time, movement_lab
t = time.time()
print(score := movement_lab.score(cluster, sets=("autocorr",), seeds=(1,)))
print("time", time.time() - t)
```

```
script: scripts/step01.py
exit code: 0   time: 9.91 s
--- stdout ---
{'autocorr': 0.9050925925925926, 'mean': 0.9050925925925926}
time 9.820002794265747

```

## score vote_links 30 maps size=8 passes=100 with constant alpha=(0.03,0.03) instead of (0.05,0.01)

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps = 30
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100, alpha=(0.03, 0.03))
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8956, best so far 0.8944 on the same seeds: +0.0012 (standard error 0.0024; children better / worse: 16 / 17)
  rqa       0.6389  (+0.0012)
  autocorr  0.9086  (+0.0023)
  spectr    0.9815  (+0.0000)
  mix       0.9792  (+0.0012)
  tsfresh   0.9699  (+0.0012)
time 25.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the vote_links method (clip ±3, 30 maps, size=8, passes=100) with a constant learning rate alpha=(0.03, 0.03) instead of the decaying (0.05, 0.01), implemented by copying vote_links' body and passing alpha to train_map. Result: mean accuracy 0.8956 vs. current best 0.8944 (+0.0012, standard error 0.0024; 16 children better, 17 worse). Per-set gains were tiny and uniform (+0.0000 to +0.0023), all within seed-to-seed noise. Verdict: the constant lower learning rate is, at most, a negligible change; the heavy-tailed clipping at ±3 apparently already neutralizes the overshoot the idea aimed to fix (guess: the clip handles the outliers, so the early aggressive alpha rarely matters, and the link-based voting washes out small prototype differences). I did not rescue it with further tuning.
