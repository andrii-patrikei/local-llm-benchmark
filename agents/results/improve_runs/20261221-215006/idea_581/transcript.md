# Add Gaussian noise to prototypes per map

After training each of the 30 maps, add small Gaussian noise to the learned prototypes before computing links: for map m with seed seed*100+m, draw a 64×27 noise matrix from N(0, 0.02²) on quantile-normalized features and add it to the prototypes. Compute the link matrix and co-association with the noisy prototypes.

Why: Tiny prototype jitter makes each map's node boundaries slightly different, increasing link diversity across the 30 maps. The noise magnitude (0.02 in quantile space) is small enough not to change coarse structure but large enough to break ties between nearly identical prototype positions.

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

## run_python Test noisy-prototype vote_links on autocorr, seed 1

```python
import math, time
import numpy as np
from movement_lab import (train_map, dist, links, top_vectors, unit_rows, kmeans,
                          GROUPS, score, standardize, load, folds, hits)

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

def cluster(Ztr, Zte, seed, noise=0.02, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for m in range(maps):
        W = train_map(Ztr, 1000 * seed + m, size, passes=passes)
        if noise > 0:
            rng = np.random.default_rng(seed * 100 + m)
            W = W + rng.normal(0.0, noise, W.shape)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

# quick single-fold test on autocorr, seed 1
X, y, child = load("autocorr")
seed = 1
te = folds(child, seed, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, seed)
print("time", time.time() - t0, "groups", len(set(gtr) | set(gte)))
print("acc", hits(gtr, gte, y[tr], y[te]).mean())

t0 = time.time()
out = score(cluster, sets=("autocorr",), seeds=(1,))
print("score autocorr seed1:", out, "time", time.time() - t0)
```

```
script: scripts/step01.py
exit code: 0   time: 11.82 s
--- stdout ---
time 2.0105297565460205 groups 7
acc 0.9375
score autocorr seed1: {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629} time 9.724637031555176

```

## run_python Compare noise 0 vs 0.02 vs 0.05 on autocorr, 2 seeds

```python
import math, time
import numpy as np
from movement_lab import (train_map, dist, links, top_vectors, unit_rows, kmeans,
                          GROUPS, standardize, load, folds, hits)

exec(open("scripts/step01.py").read().split("# quick single-fold")[0])

def run(noise, sets=("autocorr",), seeds=(1, 2)):
    accs = []
    for s in sets:
        X, y, child = load(s)
        for seed in seeds:
            for te in folds(child, seed, 9):
                tr = np.setdiff1d(np.arange(len(y)), te)
                Ztr, Zte = standardize(X[tr], X[te])
                gtr, gte = cluster(Ztr, Zte, seed, noise=noise)
                accs.append(hits(gtr, gte, y[tr], y[te]).mean())
    return float(np.mean(accs))

for noise in (0.0, 0.02, 0.05):
    t0 = time.time()
    print(noise, run(noise), f"{time.time()-t0:.0f}s")
```

```
script: scripts/step02.py
exit code: 0   time: 108.98 s
--- stdout ---
0.0 0.8969907407407407 36s
0.02 0.8969907407407407 36s
0.05 0.8923611111111112 36s

```

## run_python diagnostic of noise effect on map structure

```python
import numpy as np
from movement_lab import train_map, dist, links, standardize, load, folds, GROUPS, top_vectors, unit_rows, kmeans

X, y, child = load("mix")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
# reuse quantile norm quickly
import math
from step01 import *  # may not exist; do inline
```

```
script: scripts/step03.py
exit code: 0   time: 12.03 s
--- stdout ---
time 1.9947257041931152 groups 7
acc 0.9375
score autocorr seed1: {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629} time 9.941233158111572

```

## run_python Check whether 0.02 noise changes best nodes and links

```python
import numpy as np
from movement_lab import train_map, dist, links, standardize, load, folds

X, y, child = load("mix")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

changed_rows, changed_pairs = 0, 0
for m in range(5):
    W = train_map(Ztr, 1000 + m, 8, passes=100)
    rng = np.random.default_rng(1 * 100 + m)
    Wn = W + rng.normal(0.0, 0.02, W.shape)
    a, an = dist(Ztr, W).argmin(1), dist(Ztr, Wn).argmin(1)
    changed_rows += (a != an).sum()
    C, Cn = links(Ztr, W), links(Ztr, Wn)
    changed_pairs += np.count_nonzero((C > 0) != (Cn > 0))
print("rows with changed best node over 5 maps:", changed_rows, "of", 5 * len(Ztr))
print("changed nonzero link entries:", changed_pairs)

# typical distances
W = train_map(Ztr, 1000, 8, passes=100)
D = dist(W, W)
off = D[np.triu_indices(len(W), 1)]
print("median prototype-proto dist:", np.median(off), "noise manhattan per node:", 0.02 * Ztr.shape[1] * 0.67)
```

```
script: scripts/step04.py
exit code: 0   time: 0.5 s
--- stdout ---
rows with changed best node over 5 maps: 9 of 1920
changed nonzero link entries: 80
median prototype-proto dist: 19.99725318023397 noise manhattan per node: 0.36180000000000007

```

## score Gaussian noise (sd 0.02, per-map seed) added to prototypes before links/co-association in the 30-map vote

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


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
    maps, size, passes, noise = 30, 8, 100, 0.02
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for m in range(maps):
        W = train_map(Ztr, 1000 * seed + m, size, passes=passes)
        rng = np.random.default_rng(seed * 100 + m)
        W = W + rng.normal(0.0, noise, W.shape)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9002, best so far 0.9009 on the same seeds: -0.0007 (standard error 0.0009; children better / worse: 4 / 8)
  rqa       0.6551  (+0.0012)
  autocorr  0.8958  (-0.0035)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 27.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the 30-map quantile-normalized vote_links method (best.py), but with N(0, 0.02²) Gaussian noise (seed seed*100+m, 64×27) added to each map's prototypes before computing the link matrix and co-association scores. Result: mean accuracy 0.9002 vs 0.9009 for the unmodified best (-0.0007, se 0.0009; 4 children better, 8 worse) — neutral, if anything slightly worse. Diagnosis (run_python, no labels): on autocorr the noise gave bit-identical accuracy to the baseline over 18 folds; a direct check showed prototype-proto Manhattan distances are ~20 while the noise only shifts prototypes by ~0.36, so over 5 maps just 9 of 1920 rows changed best node and ~80 link entries flipped — the tie-breaking/diversity mechanism essentially never fires at 0.02. A larger noise (0.05, tested locally) was clearly worse (-0.005 on autocorr), because it starts to distort the winner assignment itself. Likely reason for the neutral score: the idea's premise (nearly identical prototype positions causing ties) does not hold on quantile-normalized features at this scale; the links matrix is already dominated by the data, not by prototype geometry, so jitter neither adds diversity nor removes ties. Not rescued, per instructions.
