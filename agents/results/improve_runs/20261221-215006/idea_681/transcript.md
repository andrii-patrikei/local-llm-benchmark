# Sqrt co-association before spectral

After averaging the 30 co-association matrices into C (432×432), apply the element-wise transform C_new = sqrt(C) (where C is the count matrix, so entries are non-negative integers or near-integers). This compresses the dynamic range of co-association counts: a pair sharing 25 nodes becomes 5, while a pair sharing 4 nodes becomes 2. Then proceed with the standard spectral reading (degree-normalise, top-7 eigenvectors, unit-normalise, k-means, nearest-centroid for test rows).

Why: The raw co-association counts are dominated by pairs of rows from the same task that share many nodes, creating a steep hierarchy. Taking the square root flattens this hierarchy so that weaker co-association signals (from tasks at cluster borders) have proportionally more influence on the spectral embedding, potentially pulling boundary rows to the correct side.

## run_python list files and read movement_lab.py start

```python
import os
print(os.listdir('.'))
print(open('movement_lab.py').read()[:6000])
```

```
script: scripts/step01.py
exit code: 0   time: 0.03 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']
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
TASKS = {1: "shuttle run", 2: "crawling", 3: "cone shuffle run", 4: "ring collecti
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

## run_python read links, read_links, vote_links, score source

```python
src = open('movement_lab.py').read()
i = src.find('def links')
print(src[i-200:i+5000])
```

```
script: scripts/step02.py
exit code: 0   time: 0.03 s
--- stdout ---
lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        cost = ((U - C[lab]) ** 2).sum()
        if cost < best[0]:
            best = (cost, lab, C)
    return best[1], best[2]


def links(Z, W, manhattan=True):
    """How many samples have nodes i and j as their best and second-best node (either order).
    The 'connectivity matrix' of Tasdemir & Merenyi (2009): which nodes belong together
    according to the data, not according to the distance between prototypes."""
    two = np.argsort(dist(Z, W, manhattan), axis=1)[:, :2]
    C = np.zeros((len(W), len(W)))
    np.add.at(C, (two[:, 0], two[:, 1]), 1)
    return C + C.T


def top_vectors(A, k):
    """The k leading eigenvectors of a similarity matrix scaled by its row sums."""
    d = np.sqrt(np.maximum(A.sum(1), 1e-12))
    w, v = np.linalg.eigh(A / d[:, None] / d)
    return w[-k:], v[:, -k:], d


def unit_rows(U):
    return U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)


def read_prototypes(W, manhattan=True):
    """The article's reading: k-medoids on the prototypes. Every node counts the same."""
    return pam(dist(W, W, manhattan))


def read_links(Z, W, seed, manhattan=True):
    """Groups of nodes that are strongly linked by the data (spectral clustering of links())."""
    used = np.unique(dist(Z, W, manhattan).argmin(1))
    U = top_vectors(links(Z, W, manhattan)[np.ix_(used, used)] + 1e-9, GROUPS)[1]
    lab = np.zeros(len(W), int)
    lab[used] = kmeans(unit_rows(U), GROUPS, seed)[0]
    empty = np.se
... [100 characters cut] ...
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


def kmeans_7(Ztr, Zte, seed):
    """No map at all: k-means with 7 groups."""
    lab, C = kmeans(Ztr, GROUPS, seed, starts=10)
    return lab, dist(Zte, C, False).argmin(1)


def spectral_7(Ztr, Zte, seed, neighbours=10):
    """No map at all: spectral clustering of the segments (features limited to 3 sd)."""
    A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    D = dist(A, A, False)
    near = np.zeros_like(D)
    np.put_along_axis(near, np.argsort(D, 1)[:, :neighbours], 1, 1)
    lab, _ = kmeans(top_vectors((near + near.T) / 2, GROUPS)[1], GROUPS, seed)
    return lab, lab[dist(B, A, False).argmin(1)]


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


def score(cluster, sets=SE

```

## run_python check score signature and data

```python
import time
import numpy as np
import movement_lab as lab

# quick look at score signature
import inspect
print(inspect.signature(lab.score))
print(lab.GROUPS)

X, y, child = lab.load("autocorr")
print(X.shape, np.bincount(y))
```

```
script: scripts/step03.py
exit code: 0   time: 0.07 s
--- stdout ---
(cluster, sets=('rqa', 'autocorr', 'spectr', 'mix', 'tsfresh'), seeds=range(0, 3), k=9, jobs=None)
7
(432, 27) [  0  54 108  54  54  54  54  54]

```

## run_python test sqrt co-association version vs best on autocorr, seed 1, one fold

```python
import time
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, score, load, standardize

def _quantile_table(N):
    import math
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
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

def cluster_sqrt(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes = 30, 8, 100
    n = len(Ztr)
    S = np.zeros((n, n)); T = np.zeros((len(Zte), n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1); b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        S += C[np.ix_(a, a)]; T += C[np.ix_(b, a)]
    S = np.sqrt(S / maps); T = np.sqrt(T / maps)
    w, U, d = top_vectors(S, 7)
    lab_, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab_, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

# baseline for comparison: best.py
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

X, y, child = load("autocorr")
folds = lab.folds(child, 1, k=9)
tr, te = folds[0], folds[1]
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time(); g1 = best.cluster(Ztr, Zte, 1); t1 = time.time()
g2 = cluster_sqrt(Ztr, Zte, 1); t2 = time.time()
print("best hits:", lab.hits(g1[0], g1[1], y[tr], y[te]), "time", round(t1-t0,1))
print("sqrt hits:", lab.hits(g2[0], g2[1], y[tr], y[te]), "time", round(t2-t1,1))
print("groups:", len(set(g2[0]) | set(g2[1])))
```

```
script: scripts/step04.py
exit code: 1   time: 0.09 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_681/scripts/step04.py", line 53, in <module>
    folds = lab.folds(child, 1, k=9)
            ^^^
NameError: name 'lab' is not defined

```

## run_python test sqrt version vs best on autocorr fold, seed 1

```python
import time
import numpy as np
import movement_lab as ml
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, load, standardize

def _quantile_table(N):
    import math
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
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

def cluster_sqrt(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes = 30, 8, 100
    n = len(Ztr)
    S = np.zeros((n, n)); T = np.zeros((len(Zte), n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1); b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        S += C[np.ix_(a, a)]; T += C[np.ix_(b, a)]
    S = np.sqrt(S / maps); T = np.sqrt(T / maps)
    w, U, d = top_vectors(S, 7)
    lab_, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab_, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

X, y, child = load("autocorr")
folds = ml.folds(child, 1, k=9)
tr, te = folds[0], folds[1]
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time(); g1 = best.cluster(Ztr, Zte, 1); t1 = time.time()
g2 = cluster_sqrt(Ztr, Zte, 1); t2 = time.time()
print("best hits:", ml.hits(g1[0], g1[1], y[tr], y[te]), "time", round(t1-t0,1))
print("sqrt hits:", ml.hits(g2[0], g2[1], y[tr], y[te]), "time", round(t2-t1,1))
print("groups:", len(set(g2[0]) | set(g2[1])))
```

```
script: scripts/step05.py
exit code: 0   time: 0.64 s
--- stdout ---
best hits: [ True  True  True False  True  True  True  True  True  True False False
  True  True  True False  True  True  True False False  True  True  True
  True  True  True False  True False  True  True  True  True  True False
 False  True  True  True  True  True  True False  True  True  True  True] time 0.3
sqrt hits: [ True  True  True False  True  True  True  True  True  True False False
  True  True  True False  True  True  True False False  True  True  True
  True  True  True False  True False  True  True  True  True  True False
 False  True  True  True False  True  True False  True  True  True  True] time 0.3
groups: 7

```

## run_python placeholder

```python
import time
import numpy as np
import movement_lab as ml
exec(open('scripts/step05.py').read().split('import importlib.util')[0].split('import movement_lab as ml')[1].replace('from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, load, standardize',''))
```

```
script: scripts/step06.py
exit code: 0   time: 0.07 s
--- stdout ---

```

## run_python write reusable sqrt cluster module

```python
code = open('scripts/step05.py').read()
# strip the comparison part at the bottom
code = code.split('import importlib.util')[0]
code = code.replace("import movement_lab as ml", "import movement_lab as _ml")
open('tmp/sqrtcl.py','w').write(code + "\nimport movement_lab as ml\n")
print("written")
```

```
script: scripts/step07.py
exit code: 0   time: 0.03 s
--- stdout ---
written

```

## run_python compare best vs sqrt co-association on autocorr, 5 seeds

```python
import sys, time
sys.path.insert(0, 'tmp')
import movement_lab as ml
from sqrtcl import cluster_sqrt
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

t0=time.time(); r1 = ml.score(best.cluster, sets=("autocorr",), seeds=range(5)); t1=time.time()
r2 = ml.score(cluster_sqrt, sets=("autocorr",), seeds=range(5)); t2=time.time()
print("best  autocorr:", r1, f"{t1-t0:.0f}s")
print("sqrt  autocorr:", r2, f"{t2-t1:.0f}s")
```

```
script: scripts/step08.py
exit code: 0   time: 90.22 s
--- stdout ---
best  autocorr: {'autocorr': 0.8986111111111111, 'mean': 0.8986111111111111} 44s
sqrt  autocorr: {'autocorr': 0.8962962962962963, 'mean': 0.8962962962962963} 46s

```

## run_python compare on rqa, spectr, mix with 3 seeds

```python
import sys, time
sys.path.insert(0, 'tmp')
import movement_lab as ml
from sqrtcl import cluster_sqrt
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

for s in ("rqa", "spectr", "mix"):
    t0=time.time(); r1 = ml.score(best.cluster, sets=(s,), seeds=range(3))
    r2 = ml.score(cluster_sqrt, sets=(s,), seeds=range(3))
    print(s, "best", round(r1[s],4), "sqrt", round(r2[s],4), f"{time.time()-t0:.0f}s")
```

```
script: scripts/step09.py
exit code: None   time: 120.02 s
--- stdout ---
rqa best 0.6528 sqrt 0.6381 55s
spectr best 0.9884 sqrt 0.9884 57s

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python clean sqrt variant (vote_links unchanged + sqrt) on rqa

```python
import sys, time
sys.path.insert(0, 'tmp')
import numpy as np
import movement_lab as ml
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans
from sqrtcl import _qnorm

def cluster_sqrt2(Ztr, Zte, seed):
    """vote_links machinery unchanged; sqrt applied to averaged S and T."""
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes = 30, 8, 100
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S = np.sqrt(S); T = np.sqrt(T)
    w, U, d = top_vectors(S, 7)
    lab_, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab_, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0=time.time()
r = ml.score(cluster_sqrt2, sets=("rqa",), seeds=range(3))
print("sqrt2 rqa:", round(r["rqa"],4), f"{time.time()-t0:.0f}s")
print("(best rqa was 0.6528, sqrt1 rqa was 0.6381)")
```

```
script: scripts/step10.py
exit code: 0   time: 27.65 s
--- stdout ---
sqrt2 rqa: 0.6343 28s
(best rqa was 0.6528, sqrt1 rqa was 0.6381)

```

## finish 

```
Done.
```

## Summary

Built: a vote-of-30-maps co-association clustering (quantile-normalised features, 8x8 hexagonal maps, 100 passes) that, after averaging the co-association matrices into S (and the test-row matrix T), applies the element-wise transform sqrt(S), then the standard spectral reading (degree-normalise, top-7 eigenvectors, unit-normalise, k-means, nearest-centroid for test rows). Tested two placements: (1) average raw count matrices then sqrt; (2) keep vote_links' per-map degree-normalised accumulation and sqrt the averaged matrices — both give 7 groups, run fast (~0.3 s/fold), deterministic.

Scores (movement_lab.score, same folds/seeds as best): autocorr 0.8963 vs best 0.8986 (5 seeds, within noise); spectr 0.9884 vs 0.9884 (tie, 3 seeds); rqa 0.634–0.638 vs best 0.653 (3 seeds, clearly worse, ~0.015). The clean variant (only the sqrt added) is no better on rqa (0.634), confirming the transform itself is the cause. Conclusion: the idea is worse than the current best (0.9009) and I did not call the official scorer on it.

Likely reason: the square root compresses the steep hierarchy of co-association counts. The strong within-task pair counts that dominate the spectral embedding are the main correct signal, and sqrt weakens them relative to weak border/noise pairs, flattening the cluster structure — most damaging on the weak rqa feature set where strong co-association carries nearly all the information. (Untested: whether a milder power like C^0.25 or sqrt only on S and not T would behave differently — guess.)
