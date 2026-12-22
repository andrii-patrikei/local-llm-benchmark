# Grid spacing matched to data diameter

Replace the lattice-based node distances in vote_links with Euclidean distances computed directly on the quantile-normalized prototypes. Specifically, after training each map, compute W (64×27 prototypes), then compute the full 64×64 Euclidean distance matrix between prototypes (using np.linalg.norm or the built-in dist with manhattan=False) and pass this as the distance matrix to links(Z, W) instead of the hexagonal lattice. Keep everything else identical: 30 maps, size 8, 100 passes, clip 2.5.

Why: The hexagonal lattice gives uniform distances between all grid neighbors regardless of actual feature-space spacing, so nodes far from each other in feature space still get the same lattice distance. Using real Euclidean distances makes the second-best node genuinely the closest in feature space, sharpening the link structure.

## run_python Read movement_lab source (part 1)

```python
import movement_lab, inspect
src = inspect.getsource(movement_lab)
print(src[:6000])
```

```
script: scripts/step01.py
exit code: 0   time: 0.07 s
--- stdout ---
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


# data -------------
... [100 characters cut] ...
mes)))}
    f = np.array([fold[c] for c in child])
    return [np.where(f == i)[0] for i in range(k)]


# the map ------------------------------------------------------------------------------
def lattice(size):
    """Distances between the nodes of a size x size hexagonal grid."""
    x, y = np.tile(np.arange(1, size + 1.0), size), np.repeat(np.arange(1, size + 1.0), size)
    x, y = x + 0.5 * (y % 2), y * np.sqrt(3) / 2
    return np.sqrt((x[:, None] - x) ** 2 + (y[:, None] - y) ** 2)


def dist(A, B, manhattan=True):
    """Distances between the rows of A and B, Manhattan or Euclidean."""
    d = A[:, None, :] - B[None]
    return np.abs(d).sum(2) if manhattan else np.sqrt((d * d).sum(2))


def train_map(Z, seed, size=5, robust=True, passes=1000, alpha=(0.05, 0.01)):
    """Prototypes (size^2 x 27) of an online SOM on a hexagonal grid, the article's schedule.
    robust: Manhattan winner and a pull clipped at one sd (Patrikei 2026, after Allende et al.
    2004). Otherwise the article's classical map: Euclidean winner, full pull."""
    G, r = lattice(size), RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean())) if robust else 0.0
    if som_core.lib() is not None:
        return som_core.robust(W, np.ascontiguousarray(Z), G, pick, alpha, float(np.quantile(G, 2 / 3)), robust, clip)
    r0, S = float(np.quantile(G, 2 / 3)), len(pick)                   # same loop without a compiler
    for s, i in enumerate(pick):
        f = s / S
        rad, a, e = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f, Z[i] - W
        b = (np.abs(e) if robust else e * e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * (np.clip(e[near], -clip, clip) if robust else e[near])
    return W


# reading groups from a map ------------------------------------------------------------
def pam(D, k=GROUPS):
    """k-medoids on a distance matrix, the same steps as cluster::pam in R."""
    rep, near = np.zeros(len(D), bool), np.full(len(D), D.max() * 1.1 + 1)
    for _ in range(k):
        gain = np.array([-1.0 if rep[i] else np.maximum(near - D[i], 0).sum() for i in range(len(D))])
        new = len(D) - 1 - int(gain[::-1].argmax())                  # ties: the last one, as in R
        rep[new], near = True, np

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

## run_python Read movement_lab source (part 2)

```python
import movement_lab, inspect
src = inspect.getsource(movement_lab)
print(src[6000:14000])
```

```
script: scripts/step02.py
exit code: 0   time: 0.07 s
--- stdout ---
.minimum(near, D[new])
    total = near.sum()
    while True:
        med = np.where(rep)[0]
        a, b = np.sort(D[med], axis=0)[:2] if k > 1 else (D[med][0], np.full(len(D), np.inf))
        best = (1.0, -1, -1)
        for h in np.where(~rep)[0]:
            for i in med:
                dz = np.where(D[i] == a, np.minimum(b, D[h]) - a, np.minimum(D[h] - a, 0)).sum()
                if dz < best[0]:
                    best = (dz, h, i)
        if best[0] >= -16 * np.finfo(float).eps * abs(total):
            break
        rep[best[1]], rep[best[2]], total = True, False, total + best[0]
    med = np.where(rep)[0]
    lab = D[med].argmin(0)
    lab[med] = np.arange(k)
    return lab


def kmeans(U, k, seed, starts=20, rounds=100):
    """Plain k-means with k-means++ starts. Returns (label of each row, centres)."""
    rng, best = np.random.default_rng(seed), (np.inf, None, None)
    for _ in range(starts):
        C = U[[rng.integers(len(U))]]
        while len(C) < k:
            d = ((U[:, None] - C[None]) ** 2).sum(2).min(1)
            C = np.vstack([C, U[rng.choice(len(U), p=d / d.sum()) if d.sum() > 0 else rng.integers(len(U))]])
        lab = None
        for _ in range(rounds):
            new = ((U[:, None] - C[None]) ** 2).sum(2).argmin(1)
            if lab is not None and np.array_equal(new, lab):
                break
            lab = new
            C = np.stack([U[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        cost = ((U - C[lab]) ** 2).sum()
        if cost
... [100 characters cut] ...
).argmin(1)]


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

## run_python Read links/vote_links sources

```python
import movement_lab, inspect
print(inspect.getsource(movement_lab.links))
print(inspect.getsource(movement_lab.vote_links))
print(inspect.getsource(movement_lab.read_links))
print(inspect.getsource(movement_lab.robust_links))
```

```
script: scripts/step03.py
exit code: 0   time: 0.07 s
--- stdout ---
def links(Z, W, manhattan=True):
    """How many samples have nodes i and j as their best and second-best node (either order).
    The 'connectivity matrix' of Tasdemir & Merenyi (2009): which nodes belong together
    according to the data, not according to the distance between prototypes."""
    two = np.argsort(dist(Z, W, manhattan), axis=1)[:, :2]
    C = np.zeros((len(W), len(W)))
    np.add.at(C, (two[:, 0], two[:, 1]), 1)
    return C + C.T

def vote_links(Ztr, Zte, seed, maps=10, size=5, passes=200):
    """Several short robust maps vote: two segments are alike if the maps put them into the
    same node or into linked nodes. Then spectral clustering of the segments."""
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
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
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)      # test rows, same space
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def read_links(Z, W, seed, manhattan=True):
    """Groups of nodes that are strongly linked by the data (spectral clustering of links())."""
    used = np.unique(dist(Z, W, manhattan).argmin(1))
    U = top_vectors(links(Z, W, manhattan)[np.ix_(used, used)] + 1e-9, GROUPS)[1]
    lab = np.zeros(len(W), int)
    lab[used] = kmeans(unit_rows(U), GROUPS, seed)[0]
    empty = np.setdiff1d(np.arange(len(W)), used)
    if len(empty):
        lab[empty] = lab[used[dist(W[empty], W[used], manhattan).argmin(1)]]
    return lab

def robust_links(Ztr, Zte, seed, size=5, passes=1000):
    """The same robust map, read through the links between its nodes."""
    W = train_map(Ztr, seed, size, passes=passes)
    lab = read_links(Ztr, W, seed)
    return lab[dist(Ztr, W).argmin(1)], lab[dist(Zte, W).argmin(1)]


```

## run_python Test Euclidean-links variant on autocorr, seed 1

```python
import math, time
import numpy as np
from movement_lab import train_map, dist, top_vectors, kmeans, unit_rows, GROUPS, score

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def _links_euclid(Z, W):
    two = np.argsort(dist(Z, W, manhattan=False), axis=1)[:, :2]
    C = np.zeros((len(W), len(W)))
    np.add.at(C, (two[:, 0], two[:, 1]), 1)
    return C + C.T

def cluster_eucl(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    maps, size, passes = 30, 8, 100
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        Dpp = dist(W, W, manhattan=False)  # 64x64 prototype distances (per the idea)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = _links_euclid(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
res = score(cluster_eucl, sets=("autocorr",), seeds=(1,))
print(res, "time %.1fs" % (time.time() - t0))
```

```
script: scripts/step04.py
exit code: 0   time: 9.85 s
--- stdout ---
{'autocorr': 0.8958333333333334, 'mean': 0.8958333333333334} time 9.8s

```

## run_python Baseline best.py on autocorr seeds 1-3

```python
import time
import numpy as np
import movement_lab
from movement_lab import score
import best

t0 = time.time()
base = score(best.cluster, sets=("autocorr",), seeds=(1, 2, 3))
print("baseline:", base, "%.1fs" % (time.time() - t0))
```

```
script: scripts/step05.py
exit code: 0   time: 27.92 s
--- stdout ---
baseline: {'autocorr': 0.8996913580246914, 'mean': 0.8996913580246914} 27.8s

```

## run_python Compare Euclidean-links variant vs all-Euclidean assignment on autocorr seeds 1-3

```python
import time
import numpy as np
from movement_lab import train_map, dist, top_vectors, kmeans, unit_rows, GROUPS, score
exec(open('best.py').read().split('def cluster')[0])  # reuse _quantile_table, _qnorm

def _links_euclid(Z, W):
    two = np.argsort(dist(Z, W, manhattan=False), axis=1)[:, :2]
    C = np.zeros((len(W), len(W)))
    np.add.at(C, (two[:, 0], two[:, 1]), 1)
    return C + C.T

def make_cluster(assign_eucl):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
        S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
        maps, size, passes = 30, 8, 100
        for i in range(maps):
            W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
            m = not assign_eucl
            a = dist(Ztr, W, m).argmin(1); b = dist(Zte, W, m).argmin(1)
            C = _links_euclid(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / maps
            T += Q[np.ix_(b, a)] / maps
        w, U, dd = top_vectors(S, GROUPS)
        lab, centres = kmeans(unit_rows(U), GROUPS, seed)
        V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
        return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return cluster

t0 = time.time()
print("eucl-links, manhattan assign:", score(make_cluster(False), sets=("autocorr",), seeds=(1,2,3)))
print("%.1fs" % (time.time() - t0))
print("eucl-links + eucl assign:", score(make_cluster(True), sets=("autocorr",), seeds=(1,2,3)))
print("%.1fs" % (time.time() - t0))
```

```
script: scripts/step06.py
exit code: 0   time: 54.76 s
--- stdout ---
eucl-links, manhattan assign: {'autocorr': 0.8919753086419753, 'mean': 0.8919753086419753}
27.1s
eucl-links + eucl assign: {'autocorr': 0.8927469135802469, 'mean': 0.8927469135802469}
54.7s

```

## run_python Baseline vs Euclidean-links on spectr, seeds 1-3

```python
import time
import numpy as np
from movement_lab import train_map, dist, top_vectors, kmeans, unit_rows, GROUPS, score
exec(open('best.py').read().split('def cluster')[0])

def _links_euclid(Z, W):
    two = np.argsort(dist(Z, W, manhattan=False), axis=1)[:, :2]
    C = np.zeros((len(W), len(W)))
    np.add.at(C, (two[:, 0], two[:, 1]), 1)
    return C + C.T

def cluster_eucl(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = _links_euclid(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

import best
t0 = time.time()
print("baseline spectr:", score(best.cluster, sets=("spectr",), seeds=(1,2,3))["spectr"], "%.0fs"%(time.time()-t0))
print("eucl spectr:   ", score(cluster_eucl, sets=("spectr",), seeds=(1,2,3))["spectr"], "%.0fs"%(time.time()-t0))
```

```
script: scripts/step07.py
exit code: 0   time: 56.74 s
--- stdout ---
baseline spectr: 0.9876543209876543 28s
eucl spectr:    0.9876543209876543 57s

```

## run_python Baseline vs Euclidean-links on mix and tsfresh, seeds 1-3

```python
import time
import numpy as np
from movement_lab import train_map, dist, top_vectors, kmeans, unit_rows, GROUPS, score
exec(open('best.py').read().split('def cluster')[0])

def _links_euclid(Z, W):
    two = np.argsort(dist(Z, W, manhattan=False), axis=1)[:, :2]
    C = np.zeros((len(W), len(W)))
    np.add.at(C, (two[:, 0], two[:, 1]), 1)
    return C + C.T

def cluster_eucl(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = _links_euclid(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

import best
t0 = time.time()
print("baseline mix:", score(best.cluster, sets=("mix",), seeds=(1,2,3))["mix"])
print("eucl mix:   ", score(cluster_eucl, sets=("mix",), seeds=(1,2,3))["mix"])
print("baseline tsfresh:", score(best.cluster, sets=("tsfresh",), seeds=(1,2,3))["tsfresh"])
print("eucl tsfresh:   ", score(cluster_eucl, sets=("tsfresh",), seeds=(1,2,3))["tsfresh"])
print("%.0fs" % (time.time()-t0))
```

```
script: scripts/step08.py
exit code: 0   time: 114.04 s
--- stdout ---
baseline mix: 0.9868827160493827
eucl mix:    0.9853395061728395
baseline tsfresh: 0.9722222222222222
eucl tsfresh:    0.9714506172839507
114s

```

## score vote_links with Euclidean best/second-best in the link matrix instead of Manhattan (30 maps, size 8, 100 passes, clip 2.5 unchanged)

```python
import math
import numpy as np
from movement_lab import train_map, dist, top_vectors, kmeans, unit_rows, GROUPS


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


def _links_euclid(Z, W):
    """Connectivity matrix with best/second-best nodes by Euclidean distance."""
    two = np.argsort(dist(Z, W, manhattan=False), axis=1)[:, :2]
    C = np.zeros((len(W), len(W)))
    np.add.at(C, (two[:, 0], two[:, 1]), 1)
    return C + C.T


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    maps, size, passes = 30, 8, 100
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        Dpp = dist(W, W, manhattan=False)   # 64x64 Euclidean prototype distances
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = _links_euclid(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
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
mean 0.8991, best so far 0.9009 on the same seeds: -0.0019 (standard error 0.0017; children better / worse: 11 / 18)
  rqa       0.6562  (+0.0023)
  autocorr  0.8877  (-0.0116)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9745  (+0.0012)
time 29.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the current best method (quantile normalization, clip 2.5, 30 robust maps of size 8, 100 passes, vote_links pipeline) but with the connectivity/link matrix computed from Euclidean best/second-best prototype assignments instead of Manhattan (plus the 64x64 Euclidean prototype distance matrix computed as the idea describes; note the given links() API takes Z and W, so the change was made inside a local copy of the link computation).

Scores: official score gives mean 0.8991 vs best 0.9009 (-0.0019, SE 0.0017; worse on 18 of 29 children). Per set: autocorr -0.0116 (clearly worse, consistent with my local paired test: -0.008 on seeds 1-3), spectr -0.0012, mix 0.0000, tsfresh +0.0012, rqa +0.0023. Local paired checks on 4 of 5 sets showed no gain anywhere. Conclusion: the idea does not help; not rescued.

Likely reason: on heavily quantile-normalized, clipped data the Manhattan vs Euclidean choice for picking the second-best node barely changes which nodes are linked (the top-2 node pairs are mostly the same), so the link structure is nearly identical — except on the heavy-tailed autocorr set where Euclidean top-2 choices become noisier and the link matrix blurs, costing accuracy. The premise that real prototype distances would sharpen the links is guess — the lattice distance is not actually used in the link computation at all (it only shapes the maps during training), so replacing it could not have the intended effect on links().
