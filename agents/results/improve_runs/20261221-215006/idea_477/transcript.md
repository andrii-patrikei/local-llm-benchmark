# Ensemble of two clip levels: ±2 and ±5

Build two co-association matrices from two clip settings. First, clip Ztr and Zte at ±2, train 15 maps (size=8, passes=100), and get co-association C_lo (432×432). Second, clip Ztr and Zte at ±5, train 15 maps (same settings), and get co-association C_hi. Average them: C_avg = 0.5 * C_lo + 0.5 * C_hi. Feed C_avg into the existing spectral reading and test placement. Total maps and passes match the current method (30 maps, 100 passes each).

Why: The ±2 clip suppresses heavy-tail noise and sharpens local structure, while ±5 preserves the extreme values that carry task signal. Averaging two co-association matrices at different clip levels lets the spectral reading pick up both the fine-grained and the tail-informed structure, potentially beating either clip alone.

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

## run_python does the two-clip ensemble run, timing, on one set/seed

```python
import time
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, score, GROUPS


def _vote(Ztr, Zte, seed, maps, size, passes):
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
    return S, T


def cluster(Ztr, Zte, seed):
    S1, T1 = _vote(np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2), seed, 15, 8, 100)
    S2, T2 = _vote(np.clip(Ztr, -5, 5), np.clip(Zte, -5, 5), seed, 15, 8, 100)
    S, T = 0.5 * (S1 + S2), 0.5 * (T1 + T2)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


t0 = time.time()
out = score(cluster, sets=("autocorr",), seeds=(1,))
print(out, "time %.1f s" % (time.time() - t0))
```

```
script: scripts/step01.py
exit code: 0   time: 9.39 s
--- stdout ---
{'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629} time 9.3 s

```

## score Two-clip ensemble: average co-association from ±2 (15 maps) and ±5 (15 maps), size=8, passes=100, same spectral reading as best.py

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def _vote(Ztr, Zte, seed, maps, size, passes):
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
    return S, T


def cluster(Ztr, Zte, seed):
    S1, T1 = _vote(np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2), seed, 15, 8, 100)
    S2, T2 = _vote(np.clip(Ztr, -5, 5), np.clip(Zte, -5, 5), seed, 15, 8, 100)
    S, T = 0.5 * (S1 + S2), 0.5 * (T1 + T2)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8970, best so far 0.8944 on the same seeds: +0.0025 (standard error 0.0019; children better / worse: 20 / 16)
  rqa       0.6412  (+0.0035)
  autocorr  0.9074  (+0.0012)
  spectr    0.9850  (+0.0035)
  mix       0.9803  (+0.0023)
  tsfresh   0.9711  (+0.0023)
time 26.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the two-clip co-association ensemble: 15 robust maps (size=8, passes=100) on data clipped at ±2 and 15 more at ±5, averaged their normalized co-association matrices (S and T) 50/50, then applied the same spectral reading and per-row test placement as best.py (total 30 maps, 100 passes — same budget as the current method).

Score on all five sets, 5 seeds: mean 0.8970 vs current best 0.8944, i.e. +0.0025 with standard error 0.0019 — below the ~0.005 seed-noise threshold, so this is not evidence the ensemble beats the current method. Every set moved the same small positive direction (+0.0012 to +0.0035), which hints at a real but tiny effect rather than luck, but it is not significant.

Most likely reason for the small gain: averaging the ±2 (tail-suppressed, locally sharper) and ±5 (tail-preserving) co-association matrices does blend both structures, but the existing ±3 clip already captures most of the usable signal, and splitting the 30-map budget into two halves increases the estimation noise of each co-association matrix. The effect is real in direction but too small to justify replacing the current method.
