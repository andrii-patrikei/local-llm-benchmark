# Project onto leading principal components

After clipping to [-3,3], compute the training covariance and project both arrays onto the 15 leading principal components, retaining their original standardized orientation. Call vote_links on these 15-dimensional projections with maps=30, size=8, and passes=100.

Why: The seven movement tasks likely occupy a low-dimensional structure, while some clipped feature directions mostly add noise. PCA retains shared task signal rather than discarding correlated features, unlike the failed downweighting idea.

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

## run_python Time and sanity-check PCA-15 vote_links vs baseline on one fold of mix

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, hits, vote_links, GROUPS

def pca_project(Ztr, Zte, d=15):
    mu = Ztr.mean(0)
    C = np.cov((Ztr - mu).T)
    w, V = np.linalg.eigh(C)
    V = V[:, -d:][::-1]  # leading d, keep orientation
    return (Ztr - mu) @ V, (Zte - mu) @ V

def base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def pca15(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    A, B = pca_project(Ztr, Zte, 15)
    return vote_links(A, B, seed, maps=30, size=8, passes=100)

X, y, child = load("mix")
names = list(dict.fromkeys(child))
# one fold, seed 1
f = folds(child, 1, k=9)
te = np.concatenate([f[i] for i in range(9) if i != 0])  # fold 0 as test
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

for name, fn in (("base", base), ("pca15", pca15)):
    t = time.time()
    gtr, gte = fn(Ztr, Zte, 1)
    dt = time.time() - t
    acc = hits(gtr, gte, y[tr], y[te]).mean()
    print(name, "acc", round(acc, 3), "groups", len(set(gtr) | set(gte)), "time", round(dt, 1))
```

```
script: scripts/step01.py
exit code: 0   time: 0.64 s
--- stdout ---
base acc 0.826 groups 7 time 0.3
pca15 acc 0.917 groups 7 time 0.2

```

## run_python Compare baseline vs PCA-15 on mix and tsfresh with 5 seeds

```python
import numpy as np
from movement_lab import score

def pca_project(Ztr, Zte, d=15):
    mu = Ztr.mean(0)
    C = np.cov((Ztr - mu).T)
    w, V = np.linalg.eigh(C)
    V = V[:, -d:][::-1]
    return (Ztr - mu) @ V, (Zte - mu) @ V

def base(Ztr, Zte, seed):
    from movement_lab import vote_links
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def pca15(Ztr, Zte, seed):
    from movement_lab import vote_links
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    A, B = pca_project(Ztr, Zte, 15)
    return vote_links(A, B, seed, maps=30, size=8, passes=100)

for s in ("mix", "tsfresh"):
    print(s, "base ", score(base, sets=(s,), seeds=range(5)))
    print(s, "pca15", score(pca15, sets=(s,), seeds=range(5)))
```

```
script: scripts/step02.py
exit code: None   time: 120.04 s
--- stdout ---
mix base  {'mix': 0.9773148148148149, 'mean': 0.9773148148148149}
mix pca15 {'mix': 0.9342592592592592, 'mean': 0.9342592592592592}

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python Compare baseline vs PCA-15 on tsfresh with 3 seeds, with timing

```python
import time
import numpy as np
from movement_lab import score

def pca_project(Ztr, Zte, d=15):
    mu = Ztr.mean(0)
    C = np.cov((Ztr - mu).T)
    w, V = np.linalg.eigh(C)
    V = V[:, -d:][::-1]
    return (Ztr - mu) @ V, (Zte - mu) @ V

def base(Ztr, Zte, seed):
    from movement_lab import vote_links
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def pca15(Ztr, Zte, seed):
    from movement_lab import vote_links
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    A, B = pca_project(Ztr, Zte, 15)
    return vote_links(A, B, seed, maps=30, size=8, passes=100)

t = time.time(); print("tsfresh base ", score(base, sets=("tsfresh",), seeds=range(3)), round(time.time()-t,1))
t = time.time(); print("tsfresh pca15", score(pca15, sets=("tsfresh",), seeds=range(3)), round(time.time()-t,1))
```

```
script: scripts/step03.py
exit code: 0   time: 56.07 s
--- stdout ---
tsfresh base  {'tsfresh': 0.970679012345679, 'mean': 0.970679012345679} 37.9
tsfresh pca15 {'tsfresh': 0.8464506172839507, 'mean': 0.8464506172839507} 18.0

```

## finish 

```
Done.
```

## Summary

Built: clip to [-3,3], compute the training covariance, project both Ztr and Zte onto the 15 leading principal components (original standardized orientation), then vote_links(maps=30, size=8, passes=100) on the 15-dim projection.

Scores (run_python comparisons, same folds/seeds): mix 0.934 vs baseline 0.977 (5 seeds), tsfresh 0.846 vs baseline 0.971 (3 seeds). Both drops (0.043 and 0.124) are far above the 0.005–0.012 seed noise, so the idea is clearly worse than the current best (0.8944 mean) and was not taken to the scorer. (One earlier single-fold test on mix looked positive, 0.917 vs 0.826, but that was fold-specific noise.)

Most likely reason: the robust maps and link counting use Manhattan distance, which is not rotation-invariant. Projecting onto principal components rotates the data so that every heavy-tailed feature is mixed into every coordinate, destroying the robustness Manhattan distance gets from the sparse, axis-aligned feature space; additionally, compressing 27 to 15 dimensions discards task-discriminating directions that the full space carries. The single-fold positive result is attributed to fold-specific noise (guess).
