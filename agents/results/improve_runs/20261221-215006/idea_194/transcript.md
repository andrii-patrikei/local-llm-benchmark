# Average 7×7 and 8×8 grid votes

Build two sets of maps: 15 maps at size=7 and 15 maps at size=8 (both with passes=100). For each set, run vote_links to get co-association matrices from the links, then average the two 432×432 co-association matrices. Finally apply spectral clustering (k=7) to the averaged matrix to get training groups, and assign test rows by nearest prototype from the 8×8 map's W (or by majority group of the 15 nearest training rows). Use seed offsets to ensure different random inits across the two sizes.

Why: 7×7 and 8×8 were found individually best but may capture different structural scales (coarser vs finer task boundaries). Averaging their co-association matrices combines two complementary views of the link structure, potentially yielding more stable groups than either alone.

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

## run_python Test current best method on autocorr, seed 1

```python
import numpy as np
import sys
sys.path.insert(0, '.')
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

# Quick test: current best method on one set
from movement_lab import score
result = score(
    lambda Ztr, Zte, seed: __import__('movement_lab').vote_links(
        np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100
    ),
    sets=("autocorr",), seeds=(1,)
)
print("Current best (autocorr, seed=1):", result)
```

```
script: scripts/step01.py
exit code: 0   time: 11.56 s
--- stdout ---
Current best (autocorr, seed=1): {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481}

```

## run_python Test the averaged co-association approach on autocorr, seed 1

```python
import numpy as np
import sys
sys.path.insert(0, '.')
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    
    def build_coassoc(size, n_maps, seed_base):
        S = np.zeros((len(Ztr), len(Ztr)))
        T = np.zeros((len(Zte), len(Ztr)))
        for i in range(n_maps):
            W = train_map(Ztr, seed_base + i, size, passes=100)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / n_maps
            T += Q[np.ix_(b, a)] / n_maps
        return S, T
    
    # 15 maps at size=7, 15 maps at size=8 (different seed offsets)
    S7, T7 = build_coassoc(7, 15, 1000 * seed)
    S8, T8 = build_coassoc(8, 15, 1000 * seed + 15)
    
    # Average the two co-association matrices
    S_avg = (S7 + S8) / 2
    T_avg = (T7 + T8) / 2
    
    # Spectral clustering on averaged matrix
    w, U, d = top_vectors(S_avg, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    
    # Project test rows into spectral space
    V = unit_rows(T_avg / np.sqrt(np.maximum(T_avg.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

# Quick test
from movement_lab import score
result = score(cluster, sets=("autocorr",), seeds=(1,))
print("Average 7x7+8x8 (autocorr, seed=1):", result)
```

```
script: scripts/step02.py
exit code: 0   time: 10.45 s
--- stdout ---
Average 7x7+8x8 (autocorr, seed=1): {'autocorr': 0.9074074074074074, 'mean': 0.9074074074074074}

```

## run_python Test averaged approach on autocorr with 5 seeds

```python
import numpy as np
import sys
sys.path.insert(0, '.')
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, score

def cluster_avg(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    
    def build_coassoc(size, n_maps, seed_base):
        S = np.zeros((len(Ztr), len(Ztr)))
        T = np.zeros((len(Zte), len(Ztr)))
        for i in range(n_maps):
            W = train_map(Ztr, seed_base + i, size, passes=100)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / n_maps
            T += Q[np.ix_(b, a)] / n_maps
        return S, T
    
    S7, T7 = build_coassoc(7, 15, 1000 * seed)
    S8, T8 = build_coassoc(8, 15, 1000 * seed + 15)
    
    S_avg = (S7 + S8) / 2
    T_avg = (T7 + T8) / 2
    
    w, U, d = top_vectors(S_avg, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    
    V = unit_rows(T_avg / np.sqrt(np.maximum(T_avg.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

# Test on multiple seeds, one set
result = score(cluster_avg, sets=("autocorr",), seeds=range(5))
print("Average 7x7+8x8 (autocorr, 5 seeds):", result)
```

```
script: scripts/step03.py
exit code: 0   time: 42.79 s
--- stdout ---
Average 7x7+8x8 (autocorr, 5 seeds): {'autocorr': 0.9032407407407408, 'mean': 0.9032407407407408}

```

## run_python Compare current best on autocorr, 5 seeds

```python
import numpy as np
import sys
sys.path.insert(0, '.')
from movement_lab import score, vote_links

def cluster_best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

# Current best on same seeds
result = score(cluster_best, sets=("autocorr",), seeds=range(5))
print("Current best (autocorr, 5 seeds):", result)
```

```
script: scripts/step04.py
exit code: 0   time: 43.08 s
--- stdout ---
Current best (autocorr, 5 seeds): {'autocorr': 0.9027777777777778, 'mean': 0.9027777777777778}

```

## run_python Try majority vote of 15 nearest training rows for test assignment

```python
import numpy as np
import sys
sys.path.insert(0, '.')
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, score

def cluster_avg_majority(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    
    def build_coassoc(size, n_maps, seed_base):
        S = np.zeros((len(Ztr), len(Ztr)))
        for i in range(n_maps):
            W = train_map(Ztr, seed_base + i, size, passes=100)
            a = dist(Ztr, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / n_maps
        return S
    
    S7 = build_coassoc(7, 15, 1000 * seed)
    S8 = build_coassoc(8, 15, 1000 * seed + 15)
    S_avg = (S7 + S8) / 2
    
    # Spectral clustering on averaged matrix
    w, U, d = top_vectors(S_avg, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    
    # Test assignment: majority group of 15 nearest training rows
    D = dist(Zte, Ztr, False)  # Euclidean distance
    nearest_idx = np.argsort(D, 1)[:, :15]
    test_groups = np.zeros(len(Zte), int)
    for i in range(len(Zte)):
        neighbor_groups = lab[nearest_idx[i]]
        # Majority vote (ties broken by lowest group number)
        counts = np.bincount(neighbor_groups, minlength=GROUPS)
        test_groups[i] = counts.argmax()
    
    return lab, test_groups

# Test on autocorr, 5 seeds
result = score(cluster_avg_majority, sets=("autocorr",), seeds=range(5))
print("Avg 7x7+8x8 + majority vote test (autocorr, 5 seeds):", result)
```

```
script: scripts/step05.py
exit code: 0   time: 38.76 s
--- stdout ---
Avg 7x7+8x8 + majority vote test (autocorr, 5 seeds): {'autocorr': 0.8888888888888888, 'mean': 0.8888888888888888}

```

## run_python Try using T8 only for test assignment while averaging S

```python
import numpy as np
import sys
sys.path.insert(0, '.')
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, score

def cluster_avg_T8(Ztr, Zte, seed):
    """Average S from 7x7 and 8x8, but use T8 only for test assignment"""
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    
    S = np.zeros((len(Ztr), len(Ztr)))
    T7 = np.zeros((len(Zte), len(Ztr)))
    T8 = np.zeros((len(Zte), len(Ztr)))
    
    for i in range(15):
        # Size 7 maps
        W7 = train_map(Ztr, 1000 * seed + i, 7, passes=100)
        a7, b7 = dist(Ztr, W7).argmin(1), dist(Zte, W7).argmin(1)
        C7 = links(Ztr, W7) + np.diag(2.0 * np.bincount(a7, minlength=len(W7)))
        d7 = np.sqrt(np.maximum(C7.sum(1), 1))
        Q7 = C7 / d7[:, None] / d7
        S += Q7[np.ix_(a7, a7)] / 30  # divide by 30 total maps
        T7 += Q7[np.ix_(b7, a7)] / 15
        
        # Size 8 maps
        W8 = train_map(Ztr, 1000 * seed + 15 + i, 8, passes=100)
        a8, b8 = dist(Ztr, W8).argmin(1), dist(Zte, W8).argmin(1)
        C8 = links(Ztr, W8) + np.diag(2.0 * np.bincount(a8, minlength=len(W8)))
        d8 = np.sqrt(np.maximum(C8.sum(1), 1))
        Q8 = C8 / d8[:, None] / d8
        S += Q8[np.ix_(a8, a8)] / 30
        T8 += Q8[np.ix_(b8, a8)] / 15
    
    # Spectral clustering on averaged S
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    
    # Use T8 for test projection (from 8x8 maps)
    V = unit_rows(T8 / np.sqrt(np.maximum(T8.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

# Test
result = score(cluster_avg_T8, sets=("autocorr",), seeds=range(5))
print("Avg S + T8 test (autocorr, 5 seeds):", result)
```

```
script: scripts/step06.py
exit code: 0   time: 39.04 s
--- stdout ---
Avg S + T8 test (autocorr, 5 seeds): {'autocorr': 0.9023148148148148, 'mean': 0.9023148148148148}

```

## run_python Final implementation of averaged 7x7+8x8 co-association

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    
    def build_coassoc(size, n_maps, seed_base):
        S = np.zeros((len(Ztr), len(Ztr)))
        T = np.zeros((len(Zte), len(Ztr)))
        for i in range(n_maps):
            W = train_map(Ztr, seed_base + i, size, passes=100)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / n_maps
            T += Q[np.ix_(b, a)] / n_maps
        return S, T
    
    # 15 maps at size=7, 15 maps at size=8
    S7, T7 = build_coassoc(7, 15, 1000 * seed)
    S8, T8 = build_coassoc(8, 15, 1000 * seed + 15)
    
    # Average the two co-association matrices
    S_avg = (S7 + S8) / 2
    T_avg = (T7 + T8) / 2
    
    # Spectral clustering on averaged matrix
    w, U, d = top_vectors(S_avg, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    
    # Project test rows into spectral space
    V = unit_rows(T_avg / np.sqrt(np.maximum(T_avg.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
script: scripts/step07.py
exit code: 0   time: 0.15 s
--- stdout ---

```

## score Average co-association matrices from 15 maps at size=7 and 15 maps at size=8, then spectral clustering

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)

    def build_coassoc(size, n_maps, seed_base):
        S = np.zeros((len(Ztr), len(Ztr)))
        T = np.zeros((len(Zte), len(Ztr)))
        for i in range(n_maps):
            W = train_map(Ztr, seed_base + i, size, passes=100)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / n_maps
            T += Q[np.ix_(b, a)] / n_maps
        return S, T

    # 15 maps at size=7, 15 maps at size=8
    S7, T7 = build_coassoc(7, 15, 1000 * seed)
    S8, T8 = build_coassoc(8, 15, 1000 * seed + 15)

    # Average the two co-association matrices
    S_avg = (S7 + S8) / 2
    T_avg = (T7 + T8) / 2

    # Spectral clustering on averaged matrix
    w, U, d = top_vectors(S_avg, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)

    # Project test rows into spectral space
    V = unit_rows(T_avg / np.sqrt(np.maximum(T_avg.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8917, best so far 0.8944 on the same seeds: -0.0028 (standard error 0.0023; children better / worse: 15 / 22)
  rqa       0.6134  (-0.0243)
  autocorr  0.9120  (+0.0058)
  spectr    0.9838  (+0.0023)
  mix       0.9780  (+0.0000)
  tsfresh   0.9711  (+0.0023)
time 27.7 s. Score calls left: 2.
```

## run_python Try weighted approach: 10 maps at size=7, 20 at size=8

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

def cluster_weighted(Ztr, Zte, seed):
    """Try 10 maps at size=7 and 20 maps at size=8 (weight favoring size=8)"""
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    total_maps = 30
    
    # 10 maps at size=7
    for i in range(10):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / total_maps
        T += Q[np.ix_(b, a)] / total_maps
    
    # 20 maps at size=8
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + 10 + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / total_maps
        T += Q[np.ix_(b, a)] / total_maps
    
    # Spectral clustering
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

# Quick test on autocorr
from movement_lab import score
result = score(cluster_weighted, sets=("autocorr",), seeds=range(3))
print("Weighted 10@7 + 20@8 (autocorr, 3 seeds):", result)
```

```
script: scripts/step08.py
exit code: 0   time: 25.09 s
--- stdout ---
Weighted 10@7 + 20@8 (autocorr, 3 seeds): {'autocorr': 0.9058641975308642, 'mean': 0.9058641975308642}

```

## score Weighted: 10 maps at size=7 + 20 maps at size=8, averaged co-association

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)

    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    total_maps = 30

    # 10 maps at size=7
    for i in range(10):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / total_maps
        T += Q[np.ix_(b, a)] / total_maps

    # 20 maps at size=8
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + 10 + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / total_maps
        T += Q[np.ix_(b, a)] / total_maps

    # Spectral clustering
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)

    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8942, best so far 0.8944 on the same seeds: -0.0002 (standard error 0.0016; children better / worse: 12 / 12)
  rqa       0.6285  (-0.0093)
  autocorr  0.9109  (+0.0046)
  spectr    0.9826  (+0.0012)
  mix       0.9780  (+0.0000)
  tsfresh   0.9711  (+0.0023)
time 40.3 s. Score calls left: 1.
```

## finish 

```
Done.
```

## Summary

Built a method that averages co-association matrices from 15 maps at size=7 and 15 maps at size=8, then applies spectral clustering. The mean accuracy was 0.8917, which is 0.0028 worse than the current best (0.8944). A weighted variant (10 maps at size=7, 20 at size=8) gave 0.8942, essentially matching the best but not improving it. The approach was slightly better on autocorr, spectr, and tsfresh but much worse on rqa (the weak feature set). The likely reason is that 7×7 and 8×8 maps produce similar co-association structures that don't add complementary information, and the 7×7 grid may be too coarse for the weak rqa features. Averaging two similar views does not improve stability enough to overcome the loss on rqa.
