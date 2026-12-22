# Tighten co-association before spectral reading

After the 30-map ensemble produces the averaged co-association matrix C, raise each entry to a power that sharpens the block structure: set C_sharp = C ** 3 (element-wise cube). Then symmetrically normalize C_sharp (D = diag(row_sums(C_sharp)), S = D^(-0.5) @ C_sharp @ D^(-0.5)) before running the spectral embedding and k-means reading. Everything else (clipping, 30 maps, 8×8 grids, 100 passes) stays identical.

Why: C raising cubically suppresses weak inter-group similarities (which are typically 0.1–0.4) while preserving strong intra-group ones (0.6–1.0), making the block-diagonal structure cleaner and the spectral eigenvectors more informative for the final k-means reading.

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

## run_python run sharpened vote_links on one set, one seed

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, score

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # sharp: cube, then sym-normalize
    Sh = S ** 3
    Dh = np.sqrt(np.maximum(Sh.sum(1), 1e-12))
    Sh = Sh / Dh[:, None] / Dh
    w, U, d = top_vectors(Sh, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
res = score(cluster, sets=("autocorr",), seeds=(1,))
print("sharp:", res, "time %.1fs" % (time.time() - t0))
```

```
script: scripts/step01.py
exit code: 0   time: 9.41 s
--- stdout ---
sharp: {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481} time 9.3s

```

## run_python compare base vs sharp on autocorr, seeds 1-2; check group counts

```python
import numpy as np
from movement_lab import score, load, standardize, folds
from best import cluster as base

def cluster(Ztr, Zte, seed):
    from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    Sh = S ** 3
    Dh = np.sqrt(np.maximum(Sh.sum(1), 1e-12))
    Sh = Sh / Dh[:, None] / Dh
    w, U, d = top_vectors(Sh, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

print("base :", score(base, sets=("autocorr",), seeds=(1,2)))
print("sharp:", score(cluster, sets=("autocorr",), seeds=(1,2)))

# check group counts on one fold
X, y, ch = load("autocorr")
te = folds(ch, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
print("groups tr:", np.bincount(gtr), "test groups:", len(set(gte)))
```

```
script: scripts/step02.py
exit code: 0   time: 36.68 s
--- stdout ---
base : {'autocorr': 0.9016203703703703, 'mean': 0.9016203703703703}
sharp: {'autocorr': 0.9016203703703703, 'mean': 0.9016203703703703}
groups tr: [49 45 37 55 55 81 62] test groups: 7

```

## run_python compare base vs sharp on rqa and tsfresh, seeds 1-2

```python
import numpy as np
from movement_lab import score
from best import cluster as base

def cluster(Ztr, Zte, seed):
    from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    Sh = S ** 3
    Dh = np.sqrt(np.maximum(Sh.sum(1), 1e-12))
    Sh = Sh / Dh[:, None] / Dh
    w, U, d = top_vectors(Sh, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

print("base :", score(base, sets=("rqa","tsfresh"), seeds=(1,2)))
print("sharp:", score(cluster, sets=("rqa","tsfresh"), seeds=(1,2)))
```

```
script: scripts/step03.py
exit code: 0   time: 61.9 s
--- stdout ---
base : {'rqa': 0.6400462962962963, 'tsfresh': 0.9699074074074074, 'mean': 0.8049768518518519}
sharp: {'rqa': 0.6412037037037037, 'tsfresh': 0.9652777777777778, 'mean': 0.8032407407407407}

```

## score cube the co-association S and sym-normalize before spectral reading; everything else identical to vote_links(30 maps, 8x8, 100 passes)

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # sharpen: cube the co-association, then symmetrically normalize
    Sh = S ** 3
    Dh = np.sqrt(np.maximum(Sh.sum(1), 1e-12))
    Sh = Sh / Dh[:, None] / Dh
    w, U, d = top_vectors(Sh, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8905, best so far 0.8944 on the same seeds: -0.0039 (standard error 0.0025; children better / worse: 16 / 25)
  rqa       0.6273  (-0.0104)
  autocorr  0.9097  (+0.0035)
  spectr    0.9815  (+0.0000)
  mix       0.9653  (-0.0127)
  tsfresh   0.9688  (+0.0000)
time 34.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the 30-map vote_links ensemble (8x8 grids, 100 passes, ±3 clipping) with the averaged co-association matrix sharpened element-wise (S**3) and symmetrically normalized (D^-0.5 S D^-0.5) before the spectral embedding and k-means reading; everything else identical to the current best. Result: mean 0.8905 vs best 0.8944 on the same seeds (-0.0039, SE 0.0025); per set: rqa -0.0104, mix -0.0127, autocorr +0.0035, spectr and tsfresh unchanged. Local checks (autocorr, rqa, tsfresh on seeds 1-2) showed the same pattern: no gain, small losses. The idea is clearly not an improvement, so I did not rescue it. Most likely reason: cubing does not cleanly separate intra- from inter-group similarity here — the co-association entries are already small and noisy (the diagonal node-count boost and link counts give many mid-range values), so the cube amplifies noise in weakly informative feature sets (rqa, mix) and blurs the spectral eigenvectors rather than sharpening the block structure; on the strong sets (spectr, tsfresh) the block structure was already clean, so nothing to gain. (Reason for the per-set asymmetry: guess, not tested.)
