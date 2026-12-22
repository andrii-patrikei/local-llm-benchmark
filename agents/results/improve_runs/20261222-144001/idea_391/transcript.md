# Local scaling of distances in map training

Before each map iteration, compute a local density estimate for each training row: for row i, let rho_i = mean distance from row i to its 5 nearest neighbors (using Euclidean distance on whitened features, computed once for all rows). Then scale the feature matrix: Ztr_scaled = Ztr / rho[:, None]. Train the map on Ztr_scaled. For test rows, scale by the same formula using their distances to the 5 nearest training rows. Pass Ztr_scaled and Zte_scaled to train_map and dist as before. The rho computation is O(n^2 * 27) which is fine for n=384.

Why: In 27 dimensions, a point in a dense region needs a smaller distance to find neighbors than a point in a sparse region. Dividing by local density makes the effective distance metric adaptive: segments from crawling (densely packed due to double recording) get stretched apart in sparse regions, preventing them from being absorbed into a larger cluster. This addresses the crawling-splitting problem by making the map geometry locally uniform.

## read_file best.py

```
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def whiten(A, B, eps_frac=0.01):
    C = np.cov(A.T)
    w, V = np.linalg.eigh(C)
    eps = eps_frac * w.max()
    M = V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T
    return A @ M, B @ M


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = whiten(Ztr, Zte)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        L = links(Ztr, W)
        selfc = np.bincount(a, minlength=len(W))
        L = L / np.sqrt(selfc[:, None] + 1) / np.sqrt(selfc[None, :] + 1)
        C = L + 0.5 * np.eye(len(W))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(b, a)] / 20
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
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

... [10432 characters cut] ...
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

## run_python Run local-scaling candidate on rqa seed 1 fold 0, check timing and groups

```python
import numpy as np, time
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, hits

def whiten(A, B, eps_frac=0.01):
    C = np.cov(A.T)
    w, V = np.linalg.eigh(C)
    eps = eps_frac * w.max()
    M = V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T
    return A @ M, B @ M

def local_scale(A, B, k=5):
    D = np.sqrt(((A[:, None] - A[None]) ** 2).sum(2))
    np.fill_diagonal(D, np.inf)
    rho = np.partition(D, k - 1, axis=1)[:, :k].mean(1)
    DT = np.sqrt(((B[:, None] - A[None]) ** 2).sum(2))
    rhoT = np.partition(DT, k - 1, axis=1)[:, :k].mean(1)
    return A / rho[:, None], B / rhoT[:, None], rho, rhoT

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = whiten(Ztr, Zte)
    Ztr, Zte, rho, rhoT = local_scale(Ztr, Zte)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        L = links(Ztr, W)
        selfc = np.bincount(a, minlength=len(W))
        L = L / np.sqrt(selfc[:, None] + 1) / np.sqrt(selfc[None, :] + 1)
        C = L + 0.5 * np.eye(len(W))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(b, a)] / 20
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("rqa")
fl = folds(child, 1, k=9)
te = fl[0]
tr = np.setdiff1d(np.arange(len(y)), te)
t0 = time.time()
gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
print("time", time.time() - t0, "groups", len(set(gtr.tolist()) | set(gte.tolist())))
print("acc", hits(gtr, gte, y[tr], y[te]).mean())
# rho stats
Ztr = np.clip(standardize(X[tr], X[te])[0], -2, 2)
Ztr, _ = whiten(Ztr, np.clip(standardize(X[tr], X[te])[1], -2, 2))
_, _, rho, _ = local_scale(Ztr, Ztr)
print("rho range", rho.min(), rho.max())
```

```
script: scripts/step01.py
exit code: 0   time: 1.86 s
--- stdout ---
time 1.7703392505645752 groups 7
acc 0.9583333333333334
rho range 1.4779872949615651 4.592590437396469

```

## run_python Compare best vs local-scaling on rqa seeds 1-3, all 9 folds

```python
import numpy as np, time
from movement_lab import load, standardize, folds, hits
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

exec(open("scripts/step01.py").read().split("X, y, child = load")[0])

X, y, child = load("rqa")
accs_b, accs_l = [], []
for seed in (1, 2, 3):
    for te in folds(child, seed, k=9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        A, B = standardize(X[tr], X[te])
        accs_b.append(hits(*best.cluster(A, B, seed), y[tr], y[te]).mean())
        accs_l.append(hits(*cluster(A, B, seed), y[tr], y[te]).mean())
print("best  mean over 27 folds:", np.mean(accs_b))
print("local mean over 27 folds:", np.mean(accs_l))
```

```
script: scripts/step02.py
exit code: 0   time: 94.35 s
--- stdout ---
best  mean over 27 folds: 0.9035493827160493
local mean over 27 folds: 0.9089506172839507

```

## score Local density scaling: divide whitened features by mean distance to 5 nearest training rows before map training

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def whiten(A, B, eps_frac=0.01):
    C = np.cov(A.T)
    w, V = np.linalg.eigh(C)
    eps = eps_frac * w.max()
    M = V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T
    return A @ M, B @ M


def local_scale(A, B, k=5):
    """rho_i = mean Euclidean distance of row i to its k nearest training rows.
    Training rows scaled by their own rho, test rows by the mean distance to their
    k nearest training rows."""
    D = np.sqrt(((A[:, None] - A[None]) ** 2).sum(2))
    np.fill_diagonal(D, np.inf)
    rho = np.partition(D, k - 1, axis=1)[:, :k].mean(1)
    DT = np.sqrt(((B[:, None] - A[None]) ** 2).sum(2))
    rhoT = np.partition(DT, k - 1, axis=1)[:, :k].mean(1)
    return A / rho[:, None], B / rhoT[:, None]


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = whiten(Ztr, Zte)
    Ztr, Zte = local_scale(Ztr, Zte)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        L = links(Ztr, W)
        selfc = np.bincount(a, minlength=len(W))
        L = L / np.sqrt(selfc[:, None] + 1) / np.sqrt(selfc[None, :] + 1)
        C = L + 0.5 * np.eye(len(W))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(b, a)] / 20
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9450, best so far 0.9392 on the same seeds: +0.0058 (standard error 0.0027; children better / worse: 18 / 9)
  rqa       0.9097  (+0.0017)
  autocorr  0.9803  (+0.0098)
time 18.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built local density scaling on top of the best method: after clipping and whitening, each training row is divided by rho_i = mean Euclidean distance to its 5 nearest training rows (computed once, O(n^2)), and each test row by the mean distance to its 5 nearest training rows; the scaled matrices then feed the 20-map voting pipeline exactly as before. The scorer says it wins: mean 0.9450 vs 0.9392 (+0.0058, SE 0.0027; 18 children better, 9 worse), with gains on rqa (+0.0017) and autocorr (+0.0098). Likely reason: dividing by local density makes the effective distance metric locally uniform, so densely packed regions (e.g. the twice-recorded crawling) no longer dominate the map geometry and get split off as spurious groups; the bigger effect on autocorr (guess) suggests that feature set suffered most from density-driven map distortion. My own 27-fold rqa check (+0.005 vs best) agreed with the scorer.
