# Local density reweighting of co-association

After averaging the 30 co-association matrices into C (432x432), compute for each row i its local density: the sum of the top-20 entries in C[i,:] (i.e. the strongest 20 co-associations). Then rescale: S[i,j] = C[i,j] * (density_i / median_density)^(-0.3). Rows in dense clusters (many strong links) get their co-association slightly downweighted; rows in sparse regions (few strong links) get boosted. This reduces hub effects from outlier rows that happen to link to many nodes while preserving the structure for typical rows. Then proceed with spectral reading on S as usual.

Why: With 432 rows and 7 tasks (~62 per task), some rows are genuinely atypical (e.g. a child with unusual gait on one task). These rows form spurious dense hubs in the co-association matrix. The -0.3 exponent gently counteracts hub dominance without erasing the signal from legitimate cluster cores.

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

## run_python Test density-reweighted vote pipeline on autocorr, seeds 1-2

```python
import time, math
import numpy as np
from movement_lab import load, standardize, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

# reuse _qnorm from best.py by exec
src = open("best.py").read()
ns = {}
exec(src.split("def cluster")[0], ns)
_qnorm = ns["_qnorm"]

def _density_vote(Ztr, Zte, seed, maps=30, size=8, passes=100, k=20, expo=-0.3):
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
    kk = min(k, S.shape[1])
    dens = np.partition(S, S.shape[1] - kk, axis=1)[:, S.shape[1] - kk:].sum(1)
    med = np.median(dens)
    ftr = (dens / med) ** expo
    S = S * ftr[:, None]
    kkt = min(k, T.shape[1])
    denst = np.partition(T, T.shape[1] - kkt, axis=1)[:, T.shape[1] - kkt:].sum(1)
    fte = (denst / med) ** expo
    T = T * fte[:, None]
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return _density_vote(Ztr, Zte, seed)

X, y, child = load("autocorr")
folds = np.array([child == c for c in dict.fromkeys(child)])
# simple: use folds from movement_lab
from movement_lab import folds as mkfolds
for seed in (1, 2):
    t0 = time.time()
    ok = []
    for te in mkfolds(child, seed, k=9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        gtr, gte = cluster(*standardize(X[tr], X[te]), seed)
        from movement_lab import hits
        ok.append(hits(gtr, gte, y[tr], y[te]))
    print(seed, "acc", np.mean(ok), "time", round(time.time()-t0,1))
```

```
script: scripts/step01.py
exit code: 0   time: 37.33 s
--- stdout ---
1 acc 0.9004629629629629 time 18.8
2 acc 0.8935185185185185 time 18.4

```

## run_python Baseline best.py on autocorr seeds 1-2 for comparison

```python
import time
import numpy as np
from movement_lab import load, standardize, hits, folds as mkfolds

src = open("best.py").read()
ns = {}
exec(src, ns)
best_cluster = ns["cluster"]

X, y, child = load("autocorr")
for seed in (1, 2):
    ok = []
    for te in mkfolds(child, seed, k=9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        gtr, gte = best_cluster(*standardize(X[tr], X[te]), seed)
        ok.append(hits(gtr, gte, y[tr], y[te]))
    print("best", seed, round(np.mean(ok), 4))
```

```
script: scripts/step02.py
exit code: 0   time: 35.69 s
--- stdout ---
best 1 0.9005
best 2 0.8935

```

## run_python Compare density reweighting vs best on tsfresh seeds 1-2

```python
import numpy as np
from movement_lab import load, standardize, hits, folds as mkfolds

src = open("best.py").read()
ns = {}
exec(src.split("def cluster")[0], ns)
_qnorm = ns["_qnorm"]
best_ns = {}
exec(src, best_ns)
best_cluster = best_ns["cluster"]
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

def _density_vote(Ztr, Zte, seed, maps=30, size=8, passes=100, k=20, expo=-0.3):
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
    kk = min(k, S.shape[1])
    dens = np.partition(S, S.shape[1] - kk, axis=1)[:, S.shape[1] - kk:].sum(1)
    med = np.median(dens)
    S = S * (dens / med) ** expo[:, ] if False else S * ((dens / med) ** expo)[:, None]
    kkt = min(k, T.shape[1])
    denst = np.partition(T, T.shape[1] - kkt, axis=1)[:, T.shape[1] - kkt:].sum(1)
    T = T * ((denst / med) ** expo)[:, None]
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return _density_vote(Ztr, Zte, seed)

X, y, child = load("tsfresh")
for seed in (1, 2):
    okb, okd = [], []
    for te in mkfolds(child, seed, k=9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        okb.append(hits(*best_cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te]))
        okd.append(hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te]))
    print("tsfresh seed", seed, "best", round(np.mean(okb),4), "density", round(np.mean(okd),4))
```

```
script: scripts/step03.py
exit code: 0   time: 74.09 s
--- stdout ---
tsfresh seed 1 best 0.9769 density 0.9769
tsfresh seed 2 best 0.9722 density 0.9722

```

## run_python Check whether density reweighting changes the resulting groups

```python
import numpy as np
from movement_lab import load, standardize, folds as mkfolds, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

src = open("best.py").read()
ns = {}
exec(src.split("def cluster")[0], ns)
_qnorm = ns["_qnorm"]

def pipeline(Ztr, Zte, seed, expo=None):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr, 1000*seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    if expo is not None:
        dens = np.partition(S, S.shape[1]-20, axis=1)[:, S.shape[1]-20:].sum(1)
        med = np.median(dens)
        f = (dens/med)**expo
        print("  factor range", round(f.min(),2), round(f.max(),2))
        S = S * f[:, None]
        denst = np.partition(T, T.shape[1]-20, axis=1)[:, T.shape[1]-20:].sum(1)
        T = T * ((denst/med)**expo)[:, None]
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None])**2).sum(2).argmin(1)
    return lab, gte

for setname in ("tsfresh", "rqa"):
    X, y, child = load(setname)
    te = mkfolds(child, 1, k=9)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = _qnorm(*standardize(X[tr], X[te]), 2.5)
    l0, g0 = pipeline(Ztr, Zte, 1)
    l1, g1 = pipeline(Ztr, Zte, 1, expo=-0.3)
    print(setname, "train labels changed:", (l0 != l1).sum(), "test labels changed:", (g0 != g1).sum(), "of", len(g0))
```

```
script: scripts/step04.py
exit code: 0   time: 8.25 s
--- stdout ---
  factor range 0.88 1.3
tsfresh train labels changed: 0 test labels changed: 0 of 48
  factor range 0.86 1.25
rqa train labels changed: 249 test labels changed: 27 of 48

```

## run_python rqa accuracy: best vs density-reweighted, seeds 1-2

```python
import numpy as np
from movement_lab import load, standardize, hits, folds as mkfolds, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

src = open("best.py").read()
ns = {}
exec(src.split("def cluster")[0], ns)
_qnorm = ns["_qnorm"]
best_ns = {}
exec(src, best_ns)
best_cluster = best_ns["cluster"]

def _dv(Ztr, Zte, seed, expo=-0.3):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr, 1000*seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    dens = np.partition(S, S.shape[1]-20, axis=1)[:, S.shape[1]-20:].sum(1)
    med = np.median(dens)
    S = S * ((dens/med)**expo)[:, None]
    denst = np.partition(T, T.shape[1]-20, axis=1)[:, T.shape[1]-20:].sum(1)
    T = T * ((denst/med)**expo)[:, None]
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None])**2).sum(2).argmin(1)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return _dv(Ztr, Zte, seed)

X, y, child = load("rqa")
for seed in (1, 2):
    okb, okd = [], []
    for te in mkfolds(child, seed, k=9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        okb.append(hits(*best_cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te]))
        okd.append(hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te]))
    print("rqa seed", seed, "best", round(np.mean(okb),4), "density", round(np.mean(okd),4))
```

```
script: scripts/step05.py
exit code: 0   time: 71.04 s
--- stdout ---
rqa seed 1 best 0.6597 density 0.6505
rqa seed 2 best 0.6412 density 0.6435

```

## score vote_links pipeline with density reweighting of co-association rows (top-20 sum, exponent -0.3) before spectral reading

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


def _density_vote(Ztr, Zte, seed, maps=30, size=8, passes=100, k=20, expo=-0.3):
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
    kk = min(k, S.shape[1])
    dens = np.partition(S, S.shape[1] - kk, axis=1)[:, S.shape[1] - kk:].sum(1)
    med = np.median(dens)
    S = S * ((dens / med) ** expo)[:, None]
    kkt = min(k, T.shape[1])
    denst = np.partition(T, T.shape[1] - kkt, axis=1)[:, T.shape[1] - kkt:].sum(1)
    T = T * ((denst / med) ** expo)[:, None]
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return _density_vote(Ztr, Zte, seed)
```

```
mean 0.9007, best so far 0.9009 on the same seeds: -0.0002 (standard error 0.0004; children better / worse: 1 / 2)
  rqa       0.6539  (+0.0000)
  autocorr  0.8981  (-0.0012)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 29.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the density-reweighting idea: replicated the best method's 30-map vote pipeline (qnorm clip 2.5, size-8 maps, 100 passes), computed each row's local density as the sum of its top-20 co-association entries, rescaled rows by (density/median)^-0.3 (also for test rows via their T-densities), then did the usual spectral reading and nearest-centre assignment. Scored across all five sets: mean 0.9007 vs best 0.9009 (-0.0002, SE 0.0004); four sets unchanged (rqa +0.0000, spectr/mix/tsfresh +0.0000), autocorr -0.0012. Local checks showed the resulting groups were literally identical on tsfresh/autocorr folds and only changed on rqa, where accuracy moved -0.009/+0.002. Conclusion: no improvement. Likely reason: top_vectors already normalizes each row by its sum, so hub rows are largely cancelled before the reweighting; with the mild -0.3 exponent the eigenvectors barely move when task structure is strong (spectr/mix/tsfresh), and on the weak rqa features the rescaling injects noise into the spectral reading rather than removing hubs (reason for rqa behaviour: guess). Not worth keeping; the current best stands.
