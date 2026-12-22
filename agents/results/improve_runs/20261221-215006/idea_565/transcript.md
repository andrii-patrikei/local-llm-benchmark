# Add random rotation before map training

Before training each of the 30 maps, apply a random orthogonal rotation to the quantile-normalized features. For map m with seed offset seed*100+m, draw a random rotation matrix using QR decomposition of a random Gaussian matrix, multiply Ztr and Zte by it, then train the 8×8 map and compute links. Average the co-association matrices across all 30 rotated maps as usual.

Why: SOM training on 27-d features is sensitive to axis-aligned initialization; random rotations decorrelate the feature axes across maps, increasing the diversity of the ensemble and producing richer, less redundant co-association structure.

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

## run_python test rotated-ensemble on one set/seed

```python
import time, math
import numpy as np
import movement_lab as ml

exec(open('best.py').read().replace('from movement_lab import vote_links',''))

def _rotation(dim, rng):
    A = rng.standard_normal((dim, dim))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    return Q

def cluster_rot(Ztr, Zte, seed, maps=30, size=8, passes=100, clip=2.5):
    Ztr, Zte = _qnorm(Ztr, Zte, clip)
    d = Ztr.shape[1]
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        rng = np.random.default_rng(seed * 100 + i)
        Q = _rotation(d, rng)
        A, B = Ztr @ Q, Zte @ Q
        W = ml.train_map(A, seed * 100 + i, size, passes=passes)
        a, b = ml.dist(A, W).argmin(1), ml.dist(B, W).argmin(1)
        C = ml.links(A, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1), 1))
        Qm = C / dd[:, None] / dd
        S += Qm[np.ix_(a, a)] / maps
        T += Qm[np.ix_(b, a)] / maps
    w, U, dd = ml.top_vectors(S, 7)
    lab, centres = ml.kmeans(ml.unit_rows(U), 7, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

for s in ("autocorr",):
    t0 = time.time()
    out = ml.score(cluster_rot, sets=(s,), seeds=(1,))
    print(s, out, "%.1fs" % (time.time() - t0))
```

```
script: scripts/step01.py
exit code: 0   time: 9.75 s
--- stdout ---
autocorr {'autocorr': 0.8888888888888888, 'mean': 0.8888888888888888} 9.7s

```

## score 30-map vote ensemble with a random orthogonal rotation per map before training

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows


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


def _rotation(dim, rng):
    A = rng.standard_normal((dim, dim))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    return Q


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    d = Ztr.shape[1]
    maps, size, passes = 30, 8, 100
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        rng = np.random.default_rng(seed * 100 + i)
        Q = _rotation(d, rng)
        A, B = Ztr @ Q, Zte @ Q
        W = train_map(A, seed * 100 + i, size, passes=passes)
        a, b = dist(A, W).argmin(1), dist(B, W).argmin(1)
        C = links(A, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1), 1))
        Qm = C / dd[:, None] / dd
        S += Qm[np.ix_(a, a)] / maps
        T += Qm[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8951, best so far 0.9009 on the same seeds: -0.0058 (standard error 0.0036; children better / worse: 14 / 24)
  rqa       0.6597  (+0.0058)
  autocorr  0.8889  (-0.0104)
  spectr    0.9734  (-0.0162)
  mix       0.9780  (-0.0104)
  tsfresh   0.9757  (+0.0023)
time 26.4 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the idea: the 30-map vote_links ensemble (8x8 robust maps, quantile-normalized features clipped at 2.5 sd) where each map is trained on a different random orthogonal rotation of the 27-d features (rotation via QR of a Gaussian matrix, seeded seed*100+i), with links/co-association and spectral voting unchanged. Ran one quick check (runs in ~10 s per set/seed, 7 groups), then the fixed scorer on all five sets: mean 0.8951 vs best 0.9009 (-0.0058, standard error 0.0036, 14 children better / 24 worse). Gains only on rqa (+0.006) and tsfresh (+0.002); clear losses on autocorr, spectr and mix (-0.01 to -0.016). The idea does not help. Most likely reason (guess, not tested): the Manhattan distance used by the robust map is not rotation-invariant, so a rotation changes the geometry the map sees rather than merely "decorrelating axes", and since the features are already quantile-normalized and heavy-tailed, the rotated data have less axis-aligned structure, making the 8x8 maps less informative and adding variance to the ensemble rather than diversity that pays off.
