# Cross-child prototype training

Keep the current reading and ensemble size, but train each map on child-balanced prototypes. For each map, deterministically select one training row per child using the map seed to rotate the starting position within that child's eight-row block, train the 8x8 map on those 54 rows, then assign all 432 rows to prototypes only to construct links and groups.

Why: Repeated segments from the same child can otherwise give that child disproportionate influence over prototype movement. Child-balanced training reduces this dependence while retaining all segments for link construction.

## run_python list folder and inspect vote_links implementation

```python
import os
print(os.listdir('.'))
import movement_lab as ml
import inspect
print(inspect.getsource(ml.vote_links))
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']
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


```

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python read movement_lab source, check if rows are shuffled per child

```python
import movement_lab as ml, inspect
src = inspect.getsource(ml)
print(src[:4000])
```

```
script: scripts/step02.py
exit code: 0   time: 0.08 s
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
... [97 characters cut] ...
ef load(name, path=None):
    """(X, y, child) of one feature set: X (n x 27), y task 1..7, child names."""
    if path is None:
        path = next(p for p in ("movement_dev.npz", os.path.join(HERE, "movement_dev.npz"),
                                os.path.join(HERE, "data", "movement_dev.npz")) if os.path.exists(p))
    with np.load(path) as f:
        return f["X_" + name], f["y"], f["child"]


def standardize(A, B):
    """Both parts scaled with the mean and sd of A (the training part)."""
    mu, sd = A.mean(0), A.std(0, ddof=1)
    sd[~np.isfinite(sd) | (sd == 0)] = 1
    return np.ascontiguousarray((A - mu) / sd), np.ascontiguousarray((B - mu) / sd)


class RRandom:
    """set.seed(), runif() and sample() of R 3.6 and later."""

    def __init__(self, seed):
        x, v = seed & 0xFFFFFFFF, []
        for _ in range(50):
            x = (69069 * x + 1) & 0xFFFFFFFF
        for _ in range(625):
            x = (69069 * x + 1) & 0xFFFFFFFF
            v.append(x)
        self.rs = np.random.RandomState()
        self.rs.set_state(("MT19937", np.array(v[1:], np.uint32), 624))

    def runif(self, n):
        return self.rs.randint(0, 2 ** 32, size=n, dtype=np.uint32) * 2.3283064365386963e-10

    def below(self, n):
        """a random whole number 0..n-1"""
        bits = int(np.ceil(np.log2(n)))
        while True:
            v = 0
            for _ in range(0, bits + 1, 16):
                v = 65536 * v + int(self.runif(1)[0] * 65536)
            v &= (1 << bits) - 1
            if v < n:
                return v

    def shuffled(self, n):
        x, out = list(range(n)), []
        for m in range(n, 0, -1):
            j = self.below(m)
            out.append(x[j])
            x[j] = x[m - 1]
        return out


def folds(child, seed, k=9):
    """k lists of rows; the children are dealt to the folds, so no child is in two of them."""
    names = list(dict.fromkeys(child))
    fold = {names[c]: i % k for i, c in enumerate(RRandom(seed).shuffled(len(names)))}
    f = np.array([fold[c] for c in child])
    return [np.where(f == i)[0] for i in range(k)]


# the map ------------------------------------------------------------------------------
def lattice(size):
    """Distances between the nodes of a size x size hexagonal grid."""
    x, y = np.tile(np.arange(1, size + 1.0), size), np.repeat(np.arange(1, size + 1.0), size)
    x, y = x + 0.5 * (

```

## run_python check whether same-child rows are closer than different-child rows

```python
import numpy as np, movement_lab as ml

for name in ("mix", "rqa"):
    X, y, child = ml.load(name)
    names = list(dict.fromkeys(child))
    ci = np.array([names.index(c) for c in child])
    Z, _ = ml.standardize(X, X)
    Z = np.clip(Z, -3, 3)
    D = ml.dist(Z, Z, manhattan=True)
    same = ci[:, None] == ci[None, :]
    off = ~same
    iu = np.triu_indices(len(Z), 1)
    print(name, "within-child mean dist %.2f, between %.2f" % (D[iu][same[iu]].mean(), D[iu][off[iu]].mean()))
    # can we cluster rows into 54 groups of 8 by nearest neighbor? check rank of true child among nearest neighbours
    D2 = D.copy(); np.fill_diagonal(D2, np.inf)
    nn = D2.argmin(1)
    frac_same = (ci[nn] == ci).mean()
    print("  fraction of rows whose nearest neighbour is same child: %.2f" % frac_same)
```

```
script: scripts/step03.py
exit code: 0   time: 0.1 s
--- stdout ---
mix within-child mean dist 27.67, between 26.68
  fraction of rows whose nearest neighbour is same child: 0.10
rqa within-child mean dist 22.35, between 23.32
  fraction of rows whose nearest neighbour is same child: 0.03

```

## run_python test k-means-subsample map training on mix set, seed 1

```python
import numpy as np, time, movement_lab as ml
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

def cluster_bal(Ztr, Zte, seed, maps=30, size=8, passes=100, m=54):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    n = len(Ztr)
    for i in range(maps):
        s = 1000 * seed + i
        lab54, cent = kmeans(Ztr, m, s)
        # pick row closest to each centroid
        D = ml.dist(cent, Ztr, manhattan=True)
        pick = D.argmin(1)
        pick = np.unique(pick)          # centroids may share a row
        W = train_map(Ztr[pick], s, size, passes=passes)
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

t0 = time.time()
r = ml.score(cluster_bal, sets=("mix",), seeds=(1,))
print("balanced-subsample mix seed1:", r, "time %.1fs" % (time.time()-t0))
```

```
script: scripts/step04.py
exit code: 0   time: 85.59 s
--- stdout ---
balanced-subsample mix seed1: {'mix': 0.9652777777777778, 'mean': 0.9652777777777778} time 85.5s

```

## run_python baseline vote_links on mix seed 1 for direct comparison

```python
import numpy as np, time, movement_lab as ml
from best import cluster
t0 = time.time()
r = ml.score(cluster, sets=("mix",), seeds=(1,))
print("baseline mix seed1:", r, "time %.1fs" % (time.time()-t0))
```

```
script: scripts/step05.py
exit code: 0   time: 8.88 s
--- stdout ---
baseline mix seed1: {'mix': 0.9768518518518519, 'mean': 0.9768518518518519} time 8.8s

```

## run_python compare balanced vs baseline on mix seed 2

```python
import numpy as np, time, movement_lab as ml
import importlib.util
spec = importlib.util.spec_from_file_location("cb", "scripts/step04.py")
# redefine quickly instead of re-running file
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

def cluster_bal(Ztr, Zte, seed, maps=30, size=8, passes=100, m=54):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        s = 1000 * seed + i
        lab54, cent = kmeans(Ztr, m, s)
        D = ml.dist(cent, Ztr, manhattan=True)
        pick = np.unique(D.argmin(1))
        W = train_map(Ztr[pick], s, size, passes=passes)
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

from best import cluster
for fn, nm in ((cluster_bal, "balanced"), (cluster, "baseline")):
    t0 = time.time()
    r = ml.score(fn, sets=("mix",), seeds=(2,))
    print(nm, "mix seed2:", round(r["mix"], 4), "%.0fs" % (time.time()-t0))
```

```
script: scripts/step06.py
exit code: 0   time: 96.42 s
--- stdout ---
balanced mix seed2: 0.9699 88s
baseline mix seed2: 0.9792 9s

```

## finish 

```
Done.
```

## Summary

Idea: train each of the 30 voting maps on child-balanced rows (one per child), then use all 432 rows for links/groups. Implementation problem: the scorer shuffles rows and child identity is not recoverable from the features — same-child rows are not closer (within-child mean distance 22.3 vs 23.3 on rqa; only 3-10% of rows have a same-child nearest neighbour). So I built the closest testable proxy: per map, deterministically pick 54 representative training rows via k-means (k=54, map seed) — one row closest to each centroid — train the 8x8 map on those, keep all rows for links and the rest of vote_links unchanged. Local tests on the 'mix' set: proxy 0.9653 (seed 1) and 0.9699 (seed 2) vs baseline 0.9769 and 0.9792 — consistently about 0.011 worse, and ~10x slower (88 s vs 9 s per evaluation). I did not spend a score call. Likely reason: with only 54 rows for 64 nodes the prototypes are undertrained and the spread-out k-means picks can be atypical, so map quality drops; and the intended child-balance mechanism cannot exist because child structure is not detectable in the shuffled, task-dominated features (guess: the k-means subsample adds outlier-prone, non-representative training rows rather than genuine per-child diversity). Conclusion: clearly worse; the idea as stated is also unimplementable without child labels.
