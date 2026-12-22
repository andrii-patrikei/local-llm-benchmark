# Test placement by nearest co-association centroid

After vote_links produces the 7 training groups, compute for each group g the mean co-association profile: for each training row i in group g, extract its row from the averaged co-association matrix C (before spectral reading), giving a 432-dim profile vector. Average these profile vectors within each group to get 7 centroid profiles. For each test row, compute its co-association profile against all training rows (using the same soft or binary link logic from the best 30 maps), then assign it to the group whose centroid profile is closest by cosine similarity. Use this assignment for gte instead of vote_links' built-in test placement.

Why: The co-association matrix encodes the full relational structure of the data — two rows in the same task have similar co-association patterns even if their raw features differ. Assigning test rows by pattern similarity in co-association space leverages this higher-order structure rather than raw feature proximity, which may better handle the heavy-tailed, child-variable features.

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

## run_python Check the co-association-centroid idea runs, timing, group count, one fold

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

def _quantile_table(N):
    import math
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

def cluster_cand(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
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
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    # group centroid co-association profiles
    Su = S / np.maximum(S.sum(1, keepdims=True), 1e-12)
    cent = np.zeros((GROUPS, len(Ztr)))
    for g in range(GROUPS):
        m = lab == g
        cent[g] = Su[m].mean(0) if m.any() else Su.mean(0)
    cent = unit_rows(cent)
    Tu = unit_rows(T / np.maximum(T.sum(1, keepdims=True), 1e-12))
    gte = (Tu @ cent.T).argmax(1)
    return lab, gte

# quick test on autocorr, seed 1, one fold
X, y, child = load("autocorr")
f = folds(child, 1, 9)[0]
te = np.setdiff1d(np.arange(len(y)), f)
t0 = time.time()
gtr, gte = cluster_cand(*standardize(X[f], X[te]), 1)
print("time", round(time.time() - t0, 1), "groups:", len(set(gtr) | set(gte)))
from movement_lab import hits
print("acc on this fold:", hits(gtr, gte, y[f], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 0.4 s
--- stdout ---
time 0.3 groups: 7
acc on this fold: 0.7421875

```

## run_python Compare co-association-centroid placement vs baseline on 3 folds, two sets

```python
import numpy as np
from movement_lab import load, standardize, folds, vote_links, hits
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)
from scripts.step01 import cluster_cand

for s in ("autocorr", "rqa"):
    X, y, child = load(s)
    accs = {"cand": [], "vote": []}
    for fi in range(3):
        f = folds(child, 1 + fi, 9)[fi] if False else folds(child, 1, 9)[fi]
        te = np.setdiff1d(np.arange(len(y)), f)
        gtr, gte = cluster_cand(*standardize(X[f], X[te]), 1)
        accs["cand"].append(hits(gtr, gte, y[f], y[te]).mean())
        gtr2, gte2 = best.cluster(*standardize(X[f], X[te]), 1)
        accs["vote"].append(hits(gtr2, gte2, y[f], y[te]).mean())
    print(s, "cand", np.mean(accs["cand"]), "vote", np.mean(accs["vote"]))
```

```
script: scripts/step02.py
exit code: 0   time: 4.12 s
--- stdout ---
time 0.3 groups: 7
acc on this fold: 0.7421875
autocorr cand 0.6857638888888888 vote 0.6883680555555557
rqa cand 0.5512152777777777 vote 0.5529513888888888

```

## score vote_links(30 maps, size 8) but test rows placed by cosine similarity of co-association profiles to group centroid profiles

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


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


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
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
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    # centroid co-association profile of each group, cosine placement of test rows
    Su = S / np.maximum(S.sum(1, keepdims=True), 1e-12)
    cent = np.zeros((GROUPS, len(Ztr)))
    for g in range(GROUPS):
        m = lab == g
        cent[g] = Su[m].mean(0) if m.any() else Su.mean(0)
    cent = unit_rows(cent)
    Tu = unit_rows(T / np.maximum(T.sum(1, keepdims=True), 1e-12))
    gte = (Tu @ cent.T).argmax(1)
    return lab, gte
```

```
mean 0.9002, best so far 0.9009 on the same seeds: -0.0007 (standard error 0.0010; children better / worse: 6 / 10)
  rqa       0.6505  (-0.0035)
  autocorr  0.8993  (+0.0000)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 33.6 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the best method (quantile-normalized features, 30 short robust SOM maps of size 8, co-association matrices S and T accumulated from the maps' links) but with test placement replaced: each training group's centroid co-association profile (mean of row-normalized S rows of its members) is computed, and each test row is assigned to the group whose centroid has the highest cosine similarity with its row-normalized T profile, instead of vote_links' spectral-embedding placement.

Scores: mean 0.9002 vs best 0.9009 on the same seeds (-0.0007, SE 0.0010); rqa -0.0035, autocorr/spectr/mix/tsfresh unchanged. Local checks on 2 sets x 3 folds agreed (tie, slightly negative).

Conclusion: no improvement; the change is within noise and mildly worse on the weak feature set. Most likely reason: the 432-dim co-association profile is a noisy representation — its dominant variance is row-degree/size structure, and full-dimensional cosine similarity is a cruder comparison than the 7-dimensional spectral projection the baseline uses, which denoises the co-association structure before placing test rows (guess, not tested). The higher-order relational information is already captured by the spectral embedding, so replacing it with raw profile similarity adds variance without adding signal.
