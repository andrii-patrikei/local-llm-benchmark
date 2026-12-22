# Group-balanced spectral k-means init

After the averaged co-association matrix C is built from the 30-map ensemble, run spectral embedding to get 7 eigenvectors. Before k-means on the embedding rows, apply a deterministic balanced initialization: sort rows by their first eigenvector coordinate, then assign the first 432//7 ≈ 61 rows to group 0, next 61 to group 1, etc., ensuring each group has roughly equal initial size. Then run 20 iterations of k-means from this initialization.

Why: Random k-means init sometimes produces degenerate groups (one group gets most rows). A spread-based initialization guarantees balanced starting clusters along the dominant eigenvector, which tends to separate the largest axis of variation, giving k-means a better starting point.

## run_python inspect movement_lab API and vote_links source

```python
import movement_lab
import inspect
print([n for n in dir(movement_lab) if not n.startswith('_')])
src = inspect.getsource(movement_lab.vote_links)
print(src[:3000])
```

```
script: scripts/step01.py
exit code: 0   time: 0.07 s
--- stdout ---
['GROUPS', 'HERE', 'METHODS', 'RRandom', 'SETS', 'TASKS', 'classical_map', 'dist', 'folds', 'hits', 'kmeans', 'kmeans_7', 'lattice', 'links', 'load', 'multiprocessing', 'name_groups', 'np', 'os', 'pam', 'read_links', 'read_prototypes', 'robust_links', 'robust_map', 'score', 'som_core', 'spectral_7', 'standardize', 'top_vectors', 'train_map', 'unit_rows', 'vote_links']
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

## run_python test balanced-init spectral k-means runs and timing on one set

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, unit_rows, GROUPS, load, standardize

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, _ = top_vectors(S, GROUPS)
    X = unit_rows(U)
    k = GROUPS
    order = np.argsort(X[:, 0], kind='stable')
    base = n // k
    lab = np.empty(n, dtype=int)
    lab[order[:base * k]] = np.repeat(np.arange(k), base)
    lab[order[base * k:]] = k - 1
    # 20 Lloyd iterations from this balanced init
    for it in range(20):
        cent = np.stack([X[lab == g].mean(0) if np.any(lab == g) else X[order[g * base]] for g in range(k)])
        new = ((X[:, None] - cent[None]) ** 2).sum(2).argmin(1)
        if np.array_equal(new, lab):
            break
        lab = new
    # test rows: same projection as vote_links, nearest centroid
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - cent[None]) ** 2).sum(2).argmin(1)
    return lab, gte

X, y, child = load("autocorr")
Ztr, Zte = standardize(X, X[:100])  # dummy for timing test; real split below
# quick run with real fold structure
folds = __import__('movement_lab').folds(child, 1)
tr = np.concatenate([folds[j] for j in range(1,9)])
te = folds[0]
Zall = standardize(X, X)
t0 = time.time()
gtr, gte = cluster(Zall[tr], Zall[te], 1)
print("time", time.time()-t0, "groups tr", len(set(gtr.tolist())), "groups te", len(set(gte.tolist())))
```

```
script: scripts/step02.py
exit code: 1   time: 0.08 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_410/scripts/step02.py", line 45, in <module>
    gtr, gte = cluster(Zall[tr], Zall[te], 1)
                       ~~~~^^^^
TypeError: only integer scalar arrays can be converted to a scalar index

```

## run_python placeholder

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, unit_rows, GROUPS, load, standardize, folds
exec(open('/dev/stdin').read()) if False else None
```

```
script: scripts/step03.py
exit code: 0   time: 0.07 s
--- stdout ---

```

## run_python test balanced-init cluster on autocorr, one seed

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, unit_rows, GROUPS, load, standardize, folds

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, _ = top_vectors(S, GROUPS)
    X = unit_rows(U)
    k = GROUPS
    order = np.argsort(X[:, 0], kind='stable')
    base = n // k
    lab = np.empty(n, dtype=int)
    lab[order[:base * k]] = np.repeat(np.arange(k), base)
    lab[order[base * k:]] = k - 1
    cent = None
    for it in range(20):
        cent = np.stack([X[lab == g].mean(0) if np.any(lab == g) else X[order[g * base]] for g in range(k)])
        new = ((X[:, None] - cent[None]) ** 2).sum(2).argmin(1)
        if np.array_equal(new, lab):
            break
        lab = new
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - cent[None]) ** 2).sum(2).argmin(1)
    return lab, gte

X, y, child = load("autocorr")
fr = folds(child, 1)
tr = np.array(sum(fr[1:], [])); te = np.array(fr[0])
Zall = standardize(X, X)
t0 = time.time()
gtr, gte = cluster(Zall[tr], Zall[te], 1)
print("time %.1f" % (time.time()-t0), "groups tr", len(set(gtr.tolist())), "sizes", np.bincount(gtr).tolist())
```

```
script: scripts/step04.py
exit code: 1   time: 0.08 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_410/scripts/step04.py", line 38, in <module>
    tr = np.array(sum(fr[1:], [])); te = np.array(fr[0])
                  ~~~^^^^^^^^^^^^
ValueError: operands could not be broadcast together with shapes (0,) (48,) 

```

## run_python run balanced-init cluster vs best on one fold of autocorr

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, unit_rows, GROUPS, load, standardize, folds

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, _ = top_vectors(S, GROUPS)
    X = unit_rows(U)
    k = GROUPS
    order = np.argsort(X[:, 0], kind='stable')
    base = n // k
    lab = np.empty(n, dtype=int)
    lab[order[:base * k]] = np.repeat(np.arange(k), base)
    lab[order[base * k:]] = k - 1
    cent = None
    for it in range(20):
        cent = np.stack([X[lab == g].mean(0) if np.any(lab == g) else X[order[g * base]] for g in range(k)])
        new = ((X[:, None] - cent[None]) ** 2).sum(2).argmin(1)
        if np.array_equal(new, lab):
            break
        lab = new
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - cent[None]) ** 2).sum(2).argmin(1)
    return lab, gte

X, y, child = load("autocorr")
fr = folds(child, 1)
tr = np.concatenate([np.asarray(fr[j]) for j in range(1, 9)])
te = np.asarray(fr[0])
Zall = standardize(X, X)
t0 = time.time()
gtr, gte = cluster(Zall[tr], Zall[te], 1)
print("time %.1f" % (time.time()-t0), "groups tr", len(set(gtr.tolist())), "sizes", np.bincount(gtr).tolist())
# also compare to current best on same fold
from movement_lab import hits
from best import cluster as bestc
gb, gt = bestc(Zall[tr], Zall[te], 1)
print("best hits", hits(gb, gt, y[tr], y[te]), "new hits", hits(gtr, gte, y[tr], y[te]))
```

```
script: scripts/step05.py
exit code: 1   time: 0.08 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_410/scripts/step05.py", line 42, in <module>
    gtr, gte = cluster(Zall[tr], Zall[te], 1)
                       ~~~~^^^^
TypeError: only integer scalar arrays can be converted to a scalar index

```

## run_python check standardize return value

```python
import numpy as np, time, inspect
from movement_lab import standardize, folds, load, hits
print(inspect.getsource(standardize))
```

```
script: scripts/step06.py
exit code: 0   time: 0.07 s
--- stdout ---
def standardize(A, B):
    """Both parts scaled with the mean and sd of A (the training part)."""
    mu, sd = A.mean(0), A.std(0, ddof=1)
    sd[~np.isfinite(sd) | (sd == 0)] = 1
    return np.ascontiguousarray((A - mu) / sd), np.ascontiguousarray((B - mu) / sd)


```

## run_python run balanced-init cluster vs best on autocorr fold 1

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, unit_rows, GROUPS, load, standardize, folds, hits

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, _ = top_vectors(S, GROUPS)
    X = unit_rows(U)
    k = GROUPS
    order = np.argsort(X[:, 0], kind='stable')
    base = n // k
    lab = np.empty(n, dtype=int)
    lab[order[:base * k]] = np.repeat(np.arange(k), base)
    lab[order[base * k:]] = k - 1
    cent = None
    for it in range(20):
        cent = np.stack([X[lab == g].mean(0) if np.any(lab == g) else X[order[g * base]] for g in range(k)])
        new = ((X[:, None] - cent[None]) ** 2).sum(2).argmin(1)
        if np.array_equal(new, lab):
            break
        lab = new
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - cent[None]) ** 2).sum(2).argmin(1)
    return lab, gte

X, y, child = load("autocorr")
fr = folds(child, 1)
tr = np.concatenate([np.asarray(fr[j]) for j in range(1, 9)])
te = np.asarray(fr[0])
Za, Zb = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Za, Zb, 1)
print("time %.1f" % (time.time()-t0), "groups", len(set(gtr.tolist())), "sizes", np.bincount(gtr).tolist())
import best
gb, gt = best.cluster(Za, Zb, 1)
print("best hits", hits(gb, gt, y[tr], y[te]), "new hits", hits(gtr, gte, y[tr], y[te]))
```

```
script: scripts/step07.py
exit code: 1   time: 1.94 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_410/scripts/step07.py", line 42, in <module>
    gtr, gte = cluster(Za, Zb, 1)
               ~~~~~~~^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_410/scripts/step07.py", line 32, in cluster
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
                  ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^~~
ValueError: operands could not be broadcast together with shapes (48,384) (64,) 

```

## run_python read links/top_vectors/unit_rows source to fix shapes

```python
import inspect, movement_lab
print(inspect.getsource(movement_lab.links))
print(inspect.getsource(movement_lab.top_vectors))
print(inspect.getsource(movement_lab.unit_rows))
```

```
script: scripts/step08.py
exit code: 0   time: 0.08 s
--- stdout ---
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


```

## run_python run fixed balanced-init cluster vs best on autocorr fold 1

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, unit_rows, GROUPS, load, standardize, folds, hits

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dn = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dn[:, None] / dn
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    X = unit_rows(U)
    k = GROUPS
    order = np.argsort(X[:, 0], kind='stable')
    base = n // k
    lab = np.empty(n, dtype=int)
    lab[order[:base * k]] = np.repeat(np.arange(k), base)
    lab[order[base * k:]] = k - 1
    cent = None
    for it in range(20):
        cent = np.stack([X[lab == g].mean(0) if np.any(lab == g) else X[order[g * base]] for g in range(k)])
        new = ((X[:, None] - cent[None]) ** 2).sum(2).argmin(1)
        if np.array_equal(new, lab):
            break
        lab = new
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - cent[None]) ** 2).sum(2).argmin(1)
    return lab, gte

X, y, child = load("autocorr")
fr = folds(child, 1)
tr = np.concatenate([np.asarray(fr[j]) for j in range(1, 9)])
te = np.asarray(fr[0])
Za, Zb = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Za, Zb, 1)
print("time %.1f" % (time.time()-t0), "groups", len(set(gtr.tolist())), "sizes", np.bincount(gtr).tolist())
import best
gb, gt = best.cluster(Za, Zb, 1)
print("best hits", hits(gb, gt, y[tr], y[te]), "new hits", hits(gtr, gte, y[tr], y[te]))
```

```
script: scripts/step09.py
exit code: 0   time: 3.87 s
--- stdout ---
time 1.9 groups 7 sizes [46, 48, 80, 38, 49, 56, 67]
best hits [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True False  True  True  True  True  True  True False] new hits [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True False  True  True  True  True  True  True False]

```

## score 30-map ensemble + spectral embedding, balanced sort-based k-means init, 20 Lloyd iterations

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dn = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dn[:, None] / dn
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    X = unit_rows(U)
    k = GROUPS
    # balanced init: sort rows by first eigenvector, contiguous equal-size chunks
    order = np.argsort(X[:, 0], kind='stable')
    base = n // k
    lab = np.empty(n, dtype=int)
    lab[order[:base * k]] = np.repeat(np.arange(k), base)
    lab[order[base * k:]] = k - 1
    cent = None
    for it in range(20):
        cent = np.stack([X[lab == g].mean(0) if np.any(lab == g)
                         else X[order[g * base]] for g in range(k)])
        new = ((X[:, None] - cent[None]) ** 2).sum(2).argmin(1)
        if np.array_equal(new, lab):
            break
        lab = new
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - cent[None]) ** 2).sum(2).argmin(1)
    return lab, gte
```

```
mean 0.8671, best so far 0.8944 on the same seeds: -0.0273 (standard error 0.0026; children better / worse: 1 / 46)
  rqa       0.5984  (-0.0394)
  autocorr  0.8958  (-0.0104)
  spectr    0.9271  (-0.0544)
  mix       0.9514  (-0.0266)
  tsfresh   0.9630  (-0.0058)
time 24.7 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the 30-map vote_links ensemble (clipped features, 8x8 maps, 100 passes), spectral embedding of the normalized co-association matrix S into 7 eigenvectors, then instead of the random k-means init a deterministic balanced initialization — rows sorted by their first eigenvector coordinate are cut into 7 contiguous equal-size chunks — followed by 20 Lloyd iterations; test rows projected into the same embedding space and assigned to the nearest centroid. Scores (same seeds as best): mean 0.8671 vs 0.8944, i.e. -0.0273 (se 0.0026), worse on 46/47 children, and worse on all five feature sets (largest losses on spectr -0.054 and rqa -0.039). Verdict: clearly worse, not rescued. Most likely reason: the dominant eigenvector of the co-association matrix does not align with the task structure (it mainly reflects overall connectivity strength), so slicing rows along it and forcing nearly equal group sizes cuts the data across genuine task clusters rather than along them; the resulting balanced init drags the centroids into positions the random-init k-means (which vote_links uses) avoids. Guess: the near-equal-size constraint is the main harm, since task groups in these feature spaces are evidently not balanced in the spectral embedding.
