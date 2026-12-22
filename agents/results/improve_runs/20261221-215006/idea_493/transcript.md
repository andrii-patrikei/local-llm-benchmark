# Consensus co-association from multiple clip levels

Build the ensemble at three clip levels instead of one. Clip Ztr and Zte at ±2, ±3, and ±4 (using the standard mean/sd bounds). Train 10 maps (size=8, passes=100) at each clip level, producing co-association matrices C_lo, C_mid, C_hi. Normalize each level's matrices symmetrically (as vote_links does internally), then average across all 30 matrices into a single C. Feed C into the existing spectral reading and test placement.

Why: Different clip levels expose different feature structures: tight clipping (±2) emphasizes local density near the center, loose clipping (±4) preserves tail information. Averaging across three levels gives a more robust co-association that doesn't depend on a single outlier-handling choice, and 10 maps per level still provides enough averaging per level.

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

## run_python time one fold of the multi-clip consensus vs baseline on autocorr

```python
import time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS, load, standardize, folds, hits

def cluster(Ztr, Zte, seed):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for c in (2.0, 3.0, 4.0):
        Zc, Zt = np.clip(Ztr, -c, c), np.clip(Zte, -c, c)
        for i in range(10):
            W = train_map(Zc, 1000 * seed + i, 8, passes=100)
            a, b = dist(Zc, W).argmin(1), dist(Zt, W).argmin(1)
            C = links(Zc, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / 30
            T += Q[np.ix_(b, a)] / 30
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
f = folds(child, 1, k=9)[0]
tr = np.setdiff1d(np.arange(len(y)), f)
Ztr, Zte = standardize(X[tr], X[f])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time %.1fs" % (time.time() - t0), "groups:", len(set(gtr.tolist()) | set(gte.tolist())))
print("acc one fold:", hits(gtr, gte, y[tr], y[f]).mean())

# baseline on the same fold
from best import cluster as base
t0 = time.time()
gtr2, gte2 = base(Ztr, Zte, 1)
print("baseline time %.1fs" % (time.time() - t0), "acc:", hits(gtr2, gte2, y[tr], y[f]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 3.96 s
--- stdout ---
time 1.9s groups: 7
acc one fold: 0.9375
baseline time 1.9s acc: 0.9375

```

## run_python local comparison of multi-clip consensus vs baseline on 2 sets, 3 seeds

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS, score
from best import cluster as base

def cluster(Ztr, Zte, seed):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for c in (2.0, 3.0, 4.0):
        Zc, Zt = np.clip(Ztr, -c, c), np.clip(Zte, -c, c)
        for i in range(10):
            W = train_map(Zc, 1000 * seed + i, 8, passes=100)
            a, b = dist(Zc, W).argmin(1), dist(Zt, W).argmin(1)
            C = links(Zc, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / 30
            T += Q[np.ix_(b, a)] / 30
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

print("multi-clip:", score(cluster, sets=("autocorr", "spectr"), seeds=range(3), jobs=8))
print("baseline  :", score(base, sets=("autocorr", "spectr"), seeds=range(3), jobs=8))
```

```
script: scripts/step02.py
exit code: 0   time: 26.03 s
--- stdout ---
multi-clip: {'autocorr': 0.9035493827160493, 'spectr': 0.9830246913580247, 'mean': 0.943287037037037}
baseline  : {'autocorr': 0.9012345679012346, 'spectr': 0.9807098765432098, 'mean': 0.9409722222222222}

```

## score consensus co-association: 30 maps across clip levels ±2, ±3, ±4 (10 each), single averaged S/T, spectral reading

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for c in (2.0, 3.0, 4.0):
        Zc, Zt = np.clip(Ztr, -c, c), np.clip(Zte, -c, c)
        for i in range(10):
            W = train_map(Zc, 1000 * seed + i, 8, passes=100)
            a, b = dist(Zc, W).argmin(1), dist(Zt, W).argmin(1)
            C = links(Zc, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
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
mean 0.8940, best so far 0.8944 on the same seeds: -0.0005 (standard error 0.0020; children better / worse: 16 / 16)
  rqa       0.6400  (+0.0023)
  autocorr  0.9005  (-0.0058)
  spectr    0.9826  (+0.0012)
  mix       0.9792  (+0.0012)
  tsfresh   0.9676  (-0.0012)
time 23.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the consensus co-association ensemble: 30 maps (size=8, passes=100) split across three clip levels (±2, ±3, ±4, 10 maps each), with each map's symmetrically normalized co-association matrices averaged into one S (training) and T (test-to-training), then the existing spectral reading (top 7 eigenvectors, k-means) and nearest-centre test placement. It runs in the same time as the baseline (≈1.9 s per fold), gives 7 groups, and is deterministic and row-order independent.

Scores (5 sets, 5 seeds): mean 0.8940 vs best 0.8944, i.e. −0.0005 with SE 0.0020, children 16/16 better/worse. A local 2-set, 3-seed comparison also showed +0.002 (noise). So the multi-clip consensus is a null result — no improvement, no clear harm.

Most likely reason: the ±3 clip already suppresses the heavy tails enough, so ±2 and ±4 maps mostly add variance rather than complementary structure; averaging link matrices across clip levels blurs the co-association (different levels' connectivity patterns cancel instead of reinforcing), while the total map count (30) stays the same as the baseline, so no extra averaging benefit is gained. Guess: the level-dependent normalization (row-sum scaling per map) makes the ±4 level's matrices dominate slightly differently in scale, further diluting the signal — not tested.
