# Sqrt reweighting of co-association

After averaging the 30 co-association matrices into C (432×432), compute S = C^0.5 element-wise (element-wise square root of each entry). Then pass S (not C) to the standard spectral reading: top_vectors, unit_rows, kmeans. All other steps stay identical.

Why: The square root is a concave transform that compresses large co-association values more than small ones, reducing the dominance of a few strongly linked pairs and letting weaker but genuine task-structure links contribute more evenly to the eigenvector extraction. This is the opposite direction from the failed C^0.7 idea and should sharpen rather than flatten the cluster boundaries.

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

## run_python check sqrt co-association variant runs, speed, group count, accuracy on one set/seed

```python
import time, math
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS, load, standardize, folds

# reuse qnorm from best
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec)
spec.loader.exec_module(best)


def vote_sqrt(Ztr, Zte, seed, maps=30, size=8, passes=100):
    C = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        L = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(L.sum(1), 1))
        Q = L / d[:, None] / d
        C += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S = np.sqrt(C)                      # the one change: sqrt of co-association
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = best._qnorm(Ztr, Zte, 2.5)
    return vote_sqrt(Ztr, Zte, seed)


X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time() - t0, "groups", len(set(gtr) | set(gte)))
from movement_lab import hits
print("acc", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 2.1 s
--- stdout ---
time 2.0046236515045166 groups 7
acc 0.9375

```

## run_python baseline accuracy of current best on same autocorr folds for comparison

```python
import time, numpy as np
from movement_lab import load, standardize, folds, hits
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

X, y, child = load("autocorr")
for seed in (1, 2):
    for fi in (0, 1):
        te = folds(child, seed, 9)[fi]
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = best._qnorm(*standardize(X[tr], X[te]), 2.5)
        gtr, gte = best.cluster(Ztr, Zte, seed)
        print("best  seed", seed, "fold", fi, "acc", round(float(hits(gtr, gte, y[tr], y[te]).mean()), 4))
```

```
script: scripts/step02.py
exit code: 0   time: 8.25 s
--- stdout ---
best  seed 1 fold 0 acc 0.9375
best  seed 1 fold 1 acc 0.9375
best  seed 2 fold 0 acc 0.9792
best  seed 2 fold 1 acc 0.7708

```

## run_python sqrt variant accuracy on 4 autocorr folds vs baseline 0.9062

```python
import time, numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS, load, standardize, folds, hits
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

def vote_sqrt(Ztr, Zte, seed, maps=30, size=8, passes=100):
    C = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        L = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(L.sum(1), 1)); Q = L/d[:,None]/d
        C += Q[np.ix_(a,a)]/maps; T += Q[np.ix_(b,a)]/maps
    S = np.sqrt(C)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

X, y, child = load("autocorr")
accs = []
for seed in (1, 2):
    for fi in (0, 1):
        te = folds(child, seed, 9)[fi]
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        gtr, gte = best._qnorm(Ztr, Zte, 2.5)
        gtr, gte = vote_sqrt(gtr, gte, seed)
        accs.append(hits(gtr, gte, y[tr], y[te]).mean())
print("sqrt autocorr mean over 4 folds:", round(float(np.mean(accs)), 4))
```

```
script: scripts/step03.py
exit code: 0   time: 8.49 s
--- stdout ---
sqrt autocorr mean over 4 folds: 0.8854

```

## score sqrt reweighting of co-association before spectral reading

```python
import math
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS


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


def _vote_sqrt(Ztr, Zte, seed, maps=30, size=8, passes=100):
    C = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        L = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(L.sum(1), 1))
        Q = L / d[:, None] / d
        C += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S = np.sqrt(C)                      # the one change: sqrt of co-association
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return _vote_sqrt(Ztr, Zte, seed)
```

```
mean 0.8933, best so far 0.9009 on the same seeds: -0.0076 (standard error 0.0020; children better / worse: 7 / 24)
  rqa       0.6296  (-0.0243)
  autocorr  0.8854  (-0.0139)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9745  (+0.0012)
time 25.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: replicated vote_links (30 robust 8x8 maps, 100 passes) but, as the single change, replaced the averaged co-association C by its element-wise square root S = C^0.5 before the standard spectral reading (top_vectors, unit_rows, kmeans), keeping the qnorm(2.5) preprocessing and the test projection identical.

Scores (same seeds as the current best 0.9009): mean 0.8933, i.e. -0.0076 with standard error 0.0020 (~3.8 SE), worse on 24 of 31 children. Per set: rqa -0.024, autocorr -0.014, spectr -0.001, mix +0.000, tsfresh +0.001. Clearly worse, so not rescued.

Most likely reason: the concave square root compresses the strong co-association values that mark genuine task structure and relatively boosts weak/noisy links, so the eigenvector extraction is driven more by spurious weak links than by the dominant ones. This hurt most on the weak feature set (rqa), where the true structure is already faint. (guess: the effect is the same "flattening" problem as the earlier C^0.7 idea rather than the sharpening it was meant to achieve — the co-association is already too weak/ noisy for a concave transform to help.)
