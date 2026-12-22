# Rank-weighted test placement via group medoids

After vote_links produces gtr and gte, for each test row j compute Manhattan distance to every training row on qnorm features. For each group g, take the median feature vector of training rows in that group (27-dim, component-wise median). Assign test row j to the group whose medoid is closest in Manhattan distance. This replaces spectral centroid projection with a robust medoid in the original feature space.

Why: The current spectral embedding may distort group boundaries for test rows near borders; median-based medoids in the original qnorm feature space are robust to outliers and directly reflect the group's central tendency in feature space, which is what the map's Manhattan winner already uses.

## read_file best.py

```
import math
import numpy as np
from movement_lab import vote_links


def _quantile_table(N):
    tab = np.empty(N)
    s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p:
                lo = mid
            else:
                hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab


def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float)
    Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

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

## run_python test medoid test placement on autocorr, seed 1 fold 0

```python
import time, math, numpy as np
from movement_lab import load, standardize, folds, score, dist
from movement_lab import vote_links

# import helpers from best
import best

def cluster_med(Ztr, Zte, seed):
    Qtr, Qte = best._qnorm(Ztr, Zte, 2.5)
    gtr, _ = vote_links(Qtr, Qte, seed, maps=30, size=8, passes=100)
    groups = np.unique(gtr)
    meds = np.stack([np.median(Qtr[gtr == g], axis=0) for g in groups])
    D = dist(Qte, meds)
    remap = {g: i for i, g in enumerate(groups)}
    gtr2 = np.array([remap[g] for g in gtr])
    gte2 = D.argmin(1)
    return gtr2, gte2

X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
t0 = time.time()
gtr, gte = cluster_med(*standardize(X[tr], X[te]), 1)
print("time", round(time.time()-t0, 1), "groups", len(set(gtr)), len(set(gte)))
from movement_lab import hits
print("acc", hits(gtr, gte, y[tr], y[te]).mean())

# also compare with plain vote_links on same fold
t0 = time.time()
gtr0, gte0 = best.cluster(*standardize(X[tr], X[te]), 1)
print("time best", round(time.time()-t0,1), "acc", hits(gtr0, gte0, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 4.14 s
--- stdout ---
time 2.0 groups 7 7
acc 0.875
time best 2.1 acc 0.9375

```

## run_python compare medoid placement vs vote_links on 6 autocorr folds

```python
import numpy as np
from movement_lab import load, standardize, folds, hits
import best

def cluster_med(Ztr, Zte, seed):
    Qtr, Qte = best._qnorm(Ztr, Zte, 2.5)
    gtr, _ = vote_links_run(Qtr, Qte, seed)
    groups = np.unique(gtr)
    meds = np.stack([np.median(Qtr[gtr == g], axis=0) for g in groups])
    D = np.abs(Qte[:, None] - meds[None]).sum(2)
    remap = {g: i for i, g in enumerate(groups)}
    return np.array([remap[g] for g in gtr]), D.argmin(1)

from movement_lab import vote_links
def vote_links_run(Qtr, Qte, seed):
    return vote_links(Qtr, Qte, seed, maps=30, size=8, passes=100)

X, y, child = load("autocorr")
for seed in (1, 2):
    for f in range(3):
        te = folds(child, seed, 9)[f]
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        a1 = hits(*cluster_med(Ztr, Zte, seed), y[tr], y[te]).mean()
        a0 = hits(*best.cluster(Ztr, Zte, seed), y[tr], y[te]).mean()
        print(seed, f, "medoid", round(a1,3), "vote_links", round(a0,3))
```

```
script: scripts/step02.py
exit code: 0   time: 24.14 s
--- stdout ---
1 0 medoid 0.875 vote_links 0.938
1 1 medoid 0.938 vote_links 0.938
1 2 medoid 0.917 vote_links 0.979
2 0 medoid 0.958 vote_links 0.979
2 1 medoid 0.75 vote_links 0.771
2 2 medoid 0.833 vote_links 0.896

```

## score test placement replaced by nearest group median (Manhattan) on qnorm features

```python
import math
import numpy as np
from movement_lab import vote_links, dist


def _quantile_table(N):
    tab = np.empty(N)
    s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p:
                lo = mid
            else:
                hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab


def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float)
    Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    groups = np.unique(gtr)
    meds = np.stack([np.median(Ztr[gtr == g], axis=0) for g in groups])
    D = dist(Zte, meds)
    remap = {g: i for i, g in enumerate(groups)}
    return np.array([remap[g] for g in gtr]), D.argmin(1)
```

```
mean 0.8725, best so far 0.9009 on the same seeds: -0.0285 (standard error 0.0042; children better / worse: 2 / 35)
  rqa       0.5949  (-0.0590)
  autocorr  0.8808  (-0.0185)
  spectr    0.9688  (-0.0208)
  mix       0.9641  (-0.0243)
  tsfresh   0.9537  (-0.0197)
time 40.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed change on top of best.py (qnorm + vote_links): after vote_links produces the training groups, each test row is assigned to the group whose component-wise median feature vector (27-dim, on qnorm features) is closest in Manhattan distance, replacing vote_links' spectral centroid projection.

Result: mean accuracy 0.8725 vs 0.9009 for the current best on the same seeds (-0.0285, SE 0.0042), worse on 35 of 37 children and worse on every one of the five feature sets (worst on rqa, -0.059). A 6-fold single-set pilot showed the same pattern (0.879 vs 0.917), so the drop is consistent, not noise.

Most likely reason (guess, not directly tested): the spectral embedding of vote_links encodes the similarity structure that actually defines the groups, so its centroid projection knows where the group boundaries lie; raw 27-dim medians throw that structure away. With heavy-tailed features clipped only at 2.5 sd, the per-dimension medians of a group are pulled toward whichever feature dimensions have broad distributions, and two groups whose medians are close in feature space can still be far apart in similarity space. Nearest-median placement therefore misassigns border test rows that the spectral projection placed correctly. The idea does not work as specified; the original vote_links placement should be kept.
