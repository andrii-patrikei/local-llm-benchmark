# Per-map robust distance normalisation

For each individual map, compute Manhattan distances from training rows to its prototypes and normalize every feature column's contribution by the median nonzero training-to-prototype distance for that column, with a floor of 0.05. Use these normalized distances only for winner selection and link construction, leaving prototype updates, clipping, grid size, voting, and test placement unchanged.

Why: A single Manhattan scale lets a few large coordinates dominate winners even after clipping. Per-map median normalization makes winner and link evidence comparable across maps while preserving each map's own prototype geometry.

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

## run_python run per-map normalized vote_links on autocorr seed 1

```python
import time
import numpy as np
from movement_lab import train_map, top_vectors, kmeans, unit_rows, GROUPS, standardize, load, hits
from movement_lab import folds

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    n = Ztr.shape[1]
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        dtr = np.abs(Ztr[:, None, :] - W[None])
        scale = np.array([max(np.median(dtr[:, :, c][dtr[:, :, c] > 0]), 0.05) for c in range(n)])
        ntr = (dtr / scale).sum(2)
        nte = (np.abs(Zte[:, None, :] - W[None]) / scale).sum(2)
        two = np.argsort(ntr, axis=1)[:, :2]
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (two[:, 0], two[:, 1]), 1)
        C += C.T
        a, b = ntr.argmin(1), nte.argmin(1)
        C = C + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
for s in ("autocorr",):
    X, y, child = load(s)
    te = folds(child, 1)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    gtr, gte = cluster(Ztr, Zte, 1)
    acc = hits(gtr, gte, y[tr], y[te]).mean()
    print(s, "groups:", len(set(gtr) | set(gte)), "acc:", round(float(acc), 3), "time:", round(time.time()-t0, 1))
```

```
script: scripts/step01.py
exit code: 0   time: 2.06 s
--- stdout ---
autocorr groups: 7 acc: 0.917 time: 2.0

```

## score vote_links with per-map median-normalized Manhattan distances for winners and links

```python
import numpy as np
from movement_lab import train_map, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    n = Ztr.shape[1]
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        dtr = np.abs(Ztr[:, None, :] - W[None])
        scale = np.array([max(np.median(dtr[:, :, c][dtr[:, :, c] > 0]), 0.05) for c in range(n)])
        ntr = (dtr / scale).sum(2)
        nte = (np.abs(Zte[:, None, :] - W[None]) / scale).sum(2)
        two = np.argsort(ntr, axis=1)[:, :2]
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (two[:, 0], two[:, 1]), 1)
        C += C.T
        a, b = ntr.argmin(1), nte.argmin(1)
        C = C + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8905, best so far 0.8944 on the same seeds: -0.0039 (standard error 0.0031; children better / worse: 17 / 25)
  rqa       0.6134  (-0.0243)
  autocorr  0.9039  (-0.0023)
  spectr    0.9861  (+0.0046)
  mix       0.9745  (-0.0035)
  tsfresh   0.9745  (+0.0058)
time 26.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built a vote_links variant where, for each of the 30 maps, winner selection and link construction use Manhattan distances with every feature column divided by its median nonzero row-to-prototype distance (floor 0.05), instead of the plain Manhattan scale; prototype updates, clipping, grid size (8), passes (100), voting and test placement are unchanged from the best method. Scored 0.8905 mean over the five sets vs. 0.8944 for the best — a −0.0039 difference, within seed-to-seed noise, i.e. no improvement (rqa clearly worse at −0.024, spectr/tsfresh slightly better). Most likely reason: the features are already standardized per column, so dividing again by a per-map median mostly rescales each map's geometry without adding information, and on the weak rqa set it distorts winner assignment by amplifying columns with small typical distances.
