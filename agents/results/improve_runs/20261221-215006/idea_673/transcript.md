# Map grid rotation for diversity

Instead of using the standard hexagonal lattice from lattice(8) for all 30 maps, apply a random rotation to the node positions before computing the links matrix. For each map m (0-indexed), generate a random rotation angle theta = 2*pi*m/30. Rotate the 8×8 grid node coordinates by theta, then use the rotated coordinates to compute the Euclidean (not hex) distances between nodes for the links matrix. Everything else stays the same: qnorm clip=2.5, 30 maps, 100 passes, size=8, Manhattan for winner selection.

Why: All 30 maps currently use the same lattice orientation, so they share the same directional biases in prototype placement. Rotating the lattice gives each map a different view of the data geometry, decorrelating the co-association matrices more effectively than random subsampling did.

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

## run_python Check whether rotating lattice coordinates changes node distances / neighborhoods, and time one map

```python
import math, time
import numpy as np
from movement_lab import lattice, train_map, load, standardize

def rotated_lattice(size, theta):
    x = np.tile(np.arange(1, size + 1.0), size)
    y = np.repeat(np.arange(1, size + 1.0), size)
    x, y = x + 0.5 * (y % 2), y * np.sqrt(3) / 2
    pts = np.column_stack([x, y])
    c, s = math.cos(theta), math.sin(theta)
    R = np.array([[c, -s], [s, c]])
    pts = pts @ R.T
    return np.sqrt(((pts[:, None] - pts) ** 2).sum(2))

G = lattice(8)
maxdiff = 0.0
nbflips = 0
r0 = float(np.quantile(G, 2/3))
for m in range(30):
    Gr = rotated_lattice(8, 2 * math.pi * m / 30)
    maxdiff = max(maxdiff, float(np.abs(G - Gr).max()))
    for f in (0.0, 0.25, 0.5, 0.75, 0.99):
        rad = r0 * (1 - f)
        if rad >= 1:
            nbflips += int(((G <= rad) != (Gr <= rad)).sum())
print("max |G - rotated G| over 30 angles:", maxdiff)
print("neighborhood-cell flips over schedules:", nbflips)
print("quantile(G,2/3):", r0, np.quantile(rotated_lattice(8, math.pi/30), 2/3))

X, y, _ = load("autocorr")
Z, _ = standardize(X[:400], X[:400])
t0 = time.time()
W = train_map(Z, 1000, 8, passes=100)
print("one train_map(size=8, passes=100):", round(time.time() - t0, 1), "s")
```

```
script: scripts/step01.py
exit code: 0   time: 0.15 s
--- stdout ---
max |G - rotated G| over 30 angles: 2.6645352591003757e-15
neighborhood-cell flips over schedules: 1958
quantile(G,2/3): 4.58257569495584 4.58257569495584
one train_map(size=8, passes=100): 0.1 s

```

## run_python Compare best.py with the literal rotated-lattice version on 3 folds of two sets

```python
import math
import numpy as np
from movement_lab import (RRandom, dist, links, top_vectors, kmeans, unit_rows,
                          GROUPS, load, standardize, folds, hits)

def _rotated_lattice(size, theta):
    x = np.tile(np.arange(1, size + 1.0), size)
    y = np.repeat(np.arange(1, size + 1.0), size)
    x, y = x + 0.5 * (y % 2), y * np.sqrt(3) / 2
    pts = np.column_stack([x, y])
    c, s = math.cos(theta), math.sin(theta)
    pts = np.column_stack([c * pts[:, 0] - s * pts[:, 1],
                           s * pts[:, 0] + c * pts[:, 1]])
    return np.sqrt(((pts[:, None] - pts) ** 2).sum(2))

def _train_map(Z, seed, G, size=8, robust=True, passes=100, alpha=(0.05, 0.01)):
    r = RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean())) if robust else 0.0
    import som_core
    if som_core.lib() is not None:
        return som_core.robust(W, np.ascontiguousarray(Z), G, pick, alpha,
                               float(np.quantile(G, 2 / 3)), robust, clip)
    r0, S = float(np.quantile(G, 2 / 3)), len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad, a, e = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f, Z[i] - W
        b = np.abs(e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(e[near], -clip, clip)
    return W

def _vote_rotated(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        G = _rotated_lattice(size, 2 * math.pi * i / maps)
        W = _train_map(Ztr, 1000 * seed + i, G, size, passes=passes)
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

import best
for s in ("autocorr", "spectr"):
    X, y, child = load(s)
    accs_b, accs_r, same = [], [], 0
    for f in folds(child, 1)[:3]:
        te = f
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        gb1, ge1 = best.cluster(Ztr, Zte, 1)
        gb2, ge2 = _vote_rotated(Ztr, Zte, 1)
        accs_b.append(hits(gb1, ge1, y[tr], y[te]).mean())
        accs_r.append(hits(gb2, ge2, y[tr], y[te]).mean())
        same += int(np.array_equal(gb1, gb2) and np.array_equal(ge1, ge2))
    print(s, "best:", [round(a, 3) for a in accs_b], "rot:", [round(a, 3) for a in accs_r],
          "identical folds:", same, "groups rot:", len(set(np.concatenate([gb1, gb2]))))
```

```
script: scripts/step02.py
exit code: 0   time: 22.53 s
--- stdout ---
autocorr best: [np.float64(0.938), np.float64(0.938), np.float64(0.979)] rot: [np.float64(0.938), np.float64(0.938), np.float64(0.958)] identical folds: 0 groups rot: 7
spectr best: [np.float64(1.0), np.float64(0.979), np.float64(1.0)] rot: [np.float64(1.0), np.float64(0.979), np.float64(1.0)] identical folds: 0 groups rot: 7

```

## score Literal idea: 30 maps each trained on a lattice rotated by 2*pi*m/30 (Euclidean node distances), everything else as in best.py

```python
import math
import numpy as np
from movement_lab import RRandom, dist, links, top_vectors, kmeans, unit_rows, GROUPS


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


def _rotated_lattice(size, theta):
    """size x size hex grid coordinates, rotated by theta; Euclidean node distances."""
    x = np.tile(np.arange(1, size + 1.0), size)
    y = np.repeat(np.arange(1, size + 1.0), size)
    x, y = x + 0.5 * (y % 2), y * np.sqrt(3) / 2
    pts = np.column_stack([x, y])
    c, s = math.cos(theta), math.sin(theta)
    pts = np.column_stack([c * pts[:, 0] - s * pts[:, 1],
                           s * pts[:, 0] + c * pts[:, 1]])
    return np.sqrt(((pts[:, None] - pts) ** 2).sum(2))


def _train_map(Z, seed, G, size=8, robust=True, passes=100, alpha=(0.05, 0.01)):
    """Same as movement_lab.train_map but with a given node-distance matrix G."""
    r = RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean())) if robust else 0.0
    import som_core
    if som_core.lib() is not None:
        return som_core.robust(W, np.ascontiguousarray(Z), G, pick, alpha,
                               float(np.quantile(G, 2 / 3)), robust, clip)
    r0, S = float(np.quantile(G, 2 / 3)), len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad, a, e = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f, Z[i] - W
        b = np.abs(e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(e[near], -clip, clip)
    return W


def _vote_links_rotated(Ztr, Zte, seed, maps=30, size=8, passes=100):
    """vote_links with each map trained on a lattice rotated by 2*pi*i/maps."""
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        G = _rotated_lattice(size, 2 * math.pi * i / maps)
        W = _train_map(Ztr, 1000 * seed + i, G, size, passes=passes)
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


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return _vote_links_rotated(Ztr, Zte, seed)
```

```
mean 0.8986, best so far 0.9009 on the same seeds: -0.0023 (standard error 0.0008; children better / worse: 1 / 10)
  rqa       0.6470  (-0.0069)
  autocorr  0.8970  (-0.0023)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9722  (-0.0012)
time 27.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the literal idea: each of the 30 voting maps is trained on an 8x8 hex lattice whose node coordinates are rotated by theta = 2*pi*m/30, with Euclidean node distances (custom train_map copy + vote_links copy, qnorm clip 2.5 kept). Score: mean 0.8986 vs best 0.9009 on the same seeds (-0.0023, SE 0.0008, 1/10 children better-worse) — within seed noise and slightly negative, i.e. no improvement. Reason it cannot work: (1) rotation is a distance-preserving map — I verified numerically that rotated node-to-node distances equal the original lattice distances to ~3e-15 for all 30 angles, so the SOM neighborhood (G[b] <= rad) and the initial radius quantile are unchanged except for floating-point tie flips (~13 boundary cells per schedule, pure noise); (2) the links/co-association matrix in vote_links is built from data-row-to-prototype distances (links(Ztr, W)), never from node-to-node distances, so rotating node positions cannot reach it at all. The observed fold-label differences between best.py and the rotated version are chaotic tie-break noise, not the intended "decorrelated views". The idea is geometrically vacuous; I did not test any further variants or spend more score calls.
