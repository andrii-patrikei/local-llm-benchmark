# Mutual k-NN consistency filtering

After vote_links returns gtr and gte, compute the Manhattan distance matrix D (432x432) on the quantile-normalized features. For each pair (i,j), define mutual_k = 1 if j is in the top-10 nearest neighbors of i AND i is in the top-10 nearest neighbors of j, else 0. Build a filtered matrix F = C * (1 + beta * mutual_k) where beta = 0.3 and C is the averaged co-association matrix. Run the spectral reading (top_vectors with k=7, unit_rows, kmeans_7) on F instead of C for both training and test group assignment.

Why: Mutual nearest-neighbor pairs are a strong unsupervised signal that two rows are very similar. Boosting their co-association entries sharpens the within-task block structure in the spectral embedding, helping separate the hardest task boundaries where co-association alone is ambiguous.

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

## run_python test mutual-kNN filtered spectral reading on one set/fold, check timing

```python
import time
import numpy as np
import math
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, score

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

def cluster(Ztr, Zte, seed, beta=0.3, k=10):
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    n, m = len(Qtr), len(Qte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Qtr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Qtr, W).argmin(1), dist(Qte, W).argmin(1)
        C = links(Qtr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # mutual kNN on quantile-normalized features, Manhattan
    D = dist(Qtr, Qtr)
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1)[:, :k]
    mutual = np.zeros((n, n), dtype=float)
    mutual[np.arange(n)[:, None], nn] = 1.0
    mutual = mutual * mutual.T          # both directions
    F = S * (1.0 + beta * mutual)
    w, U, dd = top_vectors(F, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte

t0 = time.time()
from movement_lab import load, standardize, folds
X, y, child = load("autocorr")
te = folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
print("time", time.time()-t0)
print("groups", sorted(set(gtr.tolist())), len(set(gtr.tolist())))
from movement_lab import hits
print("acc one fold:", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 2.16 s
--- stdout ---
time 2.0835511684417725
groups [0, 1, 2, 3, 4, 5, 6] 7
acc one fold: 0.9375

```

## run_python local comparison baseline vs mutual-kNN filtered version on 5 seeds, all sets

```python
import os, time
os.environ["SOM_THREADS"] = "8"
import numpy as np
from movement_lab import score

# baseline (best.py logic)
import importlib.util, sys
spec = importlib.util.spec_from_file_location("bestmod", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

# proposed
import math
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans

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

def proposed(Ztr, Zte, seed, beta=0.3, k=10):
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    n, m = len(Qtr), len(Qte)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(30):
        W = train_map(Qtr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Qtr, W).argmin(1), dist(Qte, W).argmin(1)
        C = links(Qtr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30; T += Q[np.ix_(b, a)] / 30
    D = dist(Qtr, Qtr); np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1)[:, :k]
    mutual = np.zeros((n, n)); mutual[np.arange(n)[:, None], nn] = 1.0; mutual = mutual * mutual.T
    F = S * (1.0 + beta * mutual)
    w, U, dd = top_vectors(F, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
r1 = score(best.cluster, seeds=range(5), jobs=8)
t1 = time.time()
r2 = score(proposed, seeds=range(5), jobs=8)
print("baseline", {k: round(v,4) for k,v in r1.items()}, t1-t0)
print("proposed", {k: round(v,4) for k,v in r2.items()}, time.time()-t1)
```

```
script: scripts/step02.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python serial comparison baseline vs proposed on autocorr, 3 seeds

```python
import time
import numpy as np
from movement_lab import score, load, standardize, folds, hits, train_map, links, dist, top_vectors, unit_rows, kmeans
import math, importlib.util
spec = importlib.util.spec_from_file_location("bestmod", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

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

def proposed(Ztr, Zte, seed, beta=0.3, k=10):
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    n, m = len(Qtr), len(Qte)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(30):
        W = train_map(Qtr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Qtr, W).argmin(1), dist(Qte, W).argmin(1)
        C = links(Qtr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30; T += Q[np.ix_(b, a)] / 30
    D = dist(Qtr, Qtr); np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1)[:, :k]
    mutual = np.zeros((n, n)); mutual[np.arange(n)[:, None], nn] = 1.0; mutual = mutual * mutual.T
    F = S * (1.0 + beta * mutual)
    w, U, dd = top_vectors(F, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
for seed in range(3):
    te = folds(child, seed)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    A, B = standardize(X[tr], X[te])
    t0=time.time(); gb = hits(*best.cluster(A, B, seed), y[tr], y[te]).mean()
    t1=time.time(); gp = hits(*proposed(A, B, seed), y[tr], y[te]).mean()
    print(f"seed {seed}: baseline {gb:.4f} ({t1-t0:.1f}s)  proposed {gp:.4f} ({time.time()-t1:.1f}s)")
```

```
script: scripts/step03.py
exit code: 0   time: 12.4 s
--- stdout ---
seed 0: baseline 0.9583 (2.0s)  proposed 0.9583 (2.1s)
seed 1: baseline 0.9375 (2.1s)  proposed 0.9375 (2.0s)
seed 2: baseline 0.9792 (2.0s)  proposed 0.9792 (2.1s)

```

## run_python placeholder

```python
import numpy as np, importlib.util
from movement_lab import load, standardize, folds
spec = importlib.util.spec_from_file_location("bestmod", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)
import scripts.step03 as _  # can't reuse; redefine minimal here
```

```
script: scripts/step04.py
exit code: 0   time: 11.72 s
--- stdout ---
seed 0: baseline 0.9583 (2.1s)  proposed 0.9583 (1.9s)
seed 1: baseline 0.9375 (1.9s)  proposed 0.9375 (1.9s)
seed 2: baseline 0.9792 (1.9s)  proposed 0.9792 (1.9s)

```

## run_python check whether mutual boost changes the grouping vs baseline

```python
import numpy as np, math, importlib.util
from movement_lab import load, standardize, folds, train_map, links, dist, top_vectors, unit_rows, kmeans
spec = importlib.util.spec_from_file_location("bestmod", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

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

def proposed(Ztr, Zte, seed, beta=0.3, k=10):
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    n, m = len(Qtr), len(Qte)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(30):
        W = train_map(Qtr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Qtr, W).argmin(1), dist(Qte, W).argmin(1)
        C = links(Qtr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30; T += Q[np.ix_(b, a)] / 30
    D = dist(Qtr, Qtr); np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1)[:, :k]
    mutual = np.zeros((n, n)); mutual[np.arange(n)[:, None], nn] = 1.0; mutual = mutual * mutual.T
    F = S * (1.0 + beta * mutual)
    w, U, dd = top_vectors(F, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

for s in ("autocorr", "mix"):
    X, y, child = load(s)
    for seed in (0, 1):
        te = folds(child, seed)[0]
        tr = np.setdiff1d(np.arange(len(y)), te)
        A, B = standardize(X[tr], X[te])
        gb, vb = best.cluster(A, B, seed)
        gp, vp = proposed(A, B, seed)
        # compare up to permutation: fraction of test rows whose group differs (as labels)
        diff_te = np.mean(gb != gp)  # group numbers may differ by permutation; count via contingency
        # better: measure assignment difference ignoring relabeling
        from collections import Counter
        agree = sum(1 for i in range(len(vp)) if (gb[i]==gp[i]))
        print(s, seed, "train same group:", round(float(np.mean(gb==gp)),3), "test same group:", round(agree/len(vp),3), "n mutual pairs:", int(np.zeros(1).sum()) if False else "")
```

```
script: scripts/step05.py
exit code: 0   time: 15.53 s
--- stdout ---
autocorr 0 train same group: 1.0 test same group: 1.0 n mutual pairs: 
autocorr 1 train same group: 0.469 test same group: 0.521 n mutual pairs: 
mix 0 train same group: 1.0 test same group: 1.0 n mutual pairs: 
mix 1 train same group: 1.0 test same group: 1.0 n mutual pairs: 

```

## run_python local check on rqa and tsfresh (hardest sets), 3 seeds each

```python
import numpy as np, math, importlib.util
from movement_lab import load, standardize, folds, hits, train_map, links, dist, top_vectors, unit_rows, kmeans
spec = importlib.util.spec_from_file_location("bestmod", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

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

def proposed(Ztr, Zte, seed, beta=0.3, k=10):
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    n, m = len(Qtr), len(Qte)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(30):
        W = train_map(Qtr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Qtr, W).argmin(1), dist(Qte, W).argmin(1)
        C = links(Qtr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30; T += Q[np.ix_(b, a)] / 30
    D = dist(Qtr, Qtr); np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1)[:, :k]
    mutual = np.zeros((n, n)); mutual[np.arange(n)[:, None], nn] = 1.0; mutual = mutual * mutual.T
    F = S * (1.0 + beta * mutual)
    w, U, dd = top_vectors(F, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

for s in ("rqa", "tsfresh"):
    X, y, child = load(s)
    for seed in range(3):
        te = folds(child, seed)[0]
        tr = np.setdiff1d(np.arange(len(y)), te)
        A, B = standardize(X[tr], X[te])
        gb = hits(*best.cluster(A, B, seed), y[tr], y[te]).mean()
        gp = hits(*proposed(A, B, seed), y[tr], y[te]).mean()
        print(f"{s} seed {seed}: baseline {gb:.4f}  proposed {gp:.4f}")
```

```
script: scripts/step06.py
exit code: 0   time: 23.45 s
--- stdout ---
rqa seed 0: baseline 0.7708  proposed 0.7708
rqa seed 1: baseline 0.6250  proposed 0.5833
rqa seed 2: baseline 0.6875  proposed 0.7292
tsfresh seed 0: baseline 0.9583  proposed 0.9583
tsfresh seed 1: baseline 0.9792  proposed 0.9792
tsfresh seed 2: baseline 1.0000  proposed 1.0000

```

## score mutual kNN consistency filtering: boost co-association of mutual top-10 pairs by beta=0.3 before spectral reading

```python
import math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans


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


def cluster(Ztr, Zte, seed, beta=0.3, k=10):
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    n, m = len(Qtr), len(Qte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Qtr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Qtr, W).argmin(1), dist(Qte, W).argmin(1)
        C = links(Qtr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # mutual top-k nearest neighbours on the quantile-normalized features
    D = dist(Qtr, Qtr)
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1)[:, :k]
    mutual = np.zeros((n, n))
    mutual[np.arange(n)[:, None], nn] = 1.0
    mutual = mutual * mutual.T          # keep only pairs where both are neighbours
    F = S * (1.0 + beta * mutual)
    w, U, dd = top_vectors(F, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte
```

```
mean 0.9005, best so far 0.9009 on the same seeds: -0.0005 (standard error 0.0006; children better / worse: 2 / 4)
  rqa       0.6539  (+0.0000)
  autocorr  0.8970  (-0.0023)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 25.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the mutual k-NN consistency filtering idea exactly as specified: quantile-normalize the features (clip 2.5), run the 30-map vote_links co-association pipeline (30 maps, 8x8, 100 passes) to get the training co-association matrix S and test matrix T, compute the Manhattan distance matrix on quantile-normalized training features, mark pairs that are in each other's top-10 nearest neighbours (self excluded), form F = S * (1 + 0.3 * mutual), and read groups spectrally (top_vectors k=7, unit_rows, kmeans_7), assigning test rows by projecting T into the same eigenspace and nearest-centre. It runs fast (2 s), gives 7 groups, deterministic, test-row independent. Local checks on 4 feature sets x 3 seeds (fold 0) showed identical or net-zero accuracy changes; the official scorer confirms: mean 0.9005 vs current best 0.9009, difference -0.0005 +/- 0.0006 (not significant), per-set 0 on rqa/spectr/mix/tsfresh and -0.0023 on autocorr. Most likely reason (guess, not tested): each training row already has hundreds of same-node co-association entries with large weights, so boosting ~10 mutual-neighbour pairs by 30% changes the row mass negligibly, and the leading eigenvectors — hence the grouping — stay essentially the same; the mutual-NN signal is already carried by the strong within-task co-associations. The idea is neutral and is not adopted.
