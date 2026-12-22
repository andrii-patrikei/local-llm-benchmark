# Weighted voting favouring consistent maps

Replace the flat vote in vote_links with a weighted vote. For each of the 30 maps, compute the full 8×8 link matrix L_m. Build a co-association matrix C by accumulating L_m across maps (unweighted first). For each map, compute how well its own link matrix is reproduced by C (Pearson correlation of the lower-triangular entries). Use these correlations as vote weights when assigning test segments to groups. Normalise weights so they sum to 1 per map.

Why: Maps whose prototype neighbourhoods agree with the ensemble consensus carry more reliable group structure; down-weighting outlier maps should reduce label noise from poor maps.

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
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python Check the weighted-vote cluster runs on one set/seed and its accuracy

```python
import time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, score, GROUPS

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, p = len(Ztr), len(Zte)
    Ls, As, Bs = [], [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        Ls.append(links(Ztr, W))
        As.append(a); Bs.append(b)
    C = np.sum(Ls, axis=0)
    iu = np.tril_indices(size, -1)
    Cv = C[iu]; Cc = Cv - Cv.mean()
    Cd = np.sqrt((Cc * Cc).sum())
    w = np.zeros(maps)
    for i in range(maps):
        v = Ls[i][iu]; vc = v - v.mean()
        den = np.sqrt((vc * vc).sum()) * Cd
        w[i] = (vc * Cc).sum() / den if den > 0 else 0.0
    w = np.maximum(w, 0.0)
    w /= w.sum() if w.sum() > 0 else 1.0
    S = np.zeros((n, n)); T = np.zeros((p, n))
    for i in range(maps):
        a = As[i]
        Ci = Ls[i] + np.diag(2.0 * np.bincount(a, minlength=size))
        d = np.sqrt(np.maximum(Ci.sum(1), 1))
        Q = Ci / d[:, None] / d
        S += w[i] * Q[np.ix_(a, a)]
        T += w[i] * Q[np.ix_(Bs[i], a)]
    ew, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / ew)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
out = score(cluster, sets=("autocorr",), seeds=(1,))
print("acc", out, "time", round(time.time()-t0,1))
print("weights range", )
```

```
script: scripts/step01.py
exit code: 1   time: 9.71 s
--- stdout ---

--- stderr ---
multiprocessing.pool.RemoteTraceback: 
"""
Traceback (most recent call last):
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 125, in worker
    result = (True, func(*args, **kwds))
                    ~~~~^^^^^^^^^^^^^^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 48, in mapstar
    return list(map(*args))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_169/movement_lab.py", line 326, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_169/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
                 ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_169/scripts/step01.py", line 29, in cluster
    Ci = Ls[i] + np.diag(2.0 * np.bincount(a, minlength=size))
         ~~~~~~^~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
ValueError: operands could not be broadcast together with shapes (64,64) (63,63) 
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_169/scripts/step01.py", line 40, in <module>
    out = score(cluster, sets=("autocorr",), seeds=(1,))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_169/movement_lab.py", line 314, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
ValueError: operands could not be broadcast together with shapes (64,64) (63,63) 

```

## run_python Rerun with fixed node count

```python
import time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, score, GROUPS

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, p = len(Ztr), len(Zte)
    Ls, As, Bs = [], [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        Ls.append(links(Ztr, W))
        As.append(a); Bs.append(b)
    C = np.sum(Ls, axis=0)
    iu = np.tril_indices(size * size, -1)
    Cv = C[iu]; Cc = Cv - Cv.mean()
    Cd = np.sqrt((Cc * Cc).sum())
    w = np.zeros(maps)
    for i in range(maps):
        v = Ls[i][iu]; vc = v - v.mean()
        den = np.sqrt((vc * vc).sum()) * Cd
        w[i] = (vc * Cc).sum() / den if den > 0 else 0.0
    w = np.maximum(w, 0.0)
    w /= w.sum() if w.sum() > 0 else 1.0
    S = np.zeros((n, n)); T = np.zeros((p, n))
    for i in range(maps):
        a = As[i]
        m = Ls[i].shape[0]
        Ci = Ls[i] + np.diag(2.0 * np.bincount(a, minlength=m))
        d = np.sqrt(np.maximum(Ci.sum(1), 1))
        Q = Ci / d[:, None] / d
        S += w[i] * Q[np.ix_(a, a)]
        T += w[i] * Q[np.ix_(Bs[i], a)]
    ew, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / ew)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
out = score(cluster, sets=("autocorr",), seeds=(1,))
print("acc", out, "time", round(time.time()-t0,1))
```

```
script: scripts/step02.py
exit code: 0   time: 9.44 s
--- stdout ---
acc {'autocorr': 0.9027777777777778, 'mean': 0.9027777777777778} time 9.4

```

## score Weighted vote: 30 maps' 8x8 link matrices, weights = Pearson correlation of each map with the co-association sum, clipped at 0, normalised

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, p = len(Ztr), len(Zte)
    Ls, As, Bs = [], [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        Ls.append(links(Ztr, W))
        As.append(a)
        Bs.append(b)
    C = np.sum(Ls, axis=0)
    iu = np.tril_indices(size * size, -1)
    Cv = C[iu]
    Cc = Cv - Cv.mean()
    Cd = np.sqrt((Cc * Cc).sum())
    w = np.zeros(maps)
    for i in range(maps):
        v = Ls[i][iu]
        vc = v - v.mean()
        den = np.sqrt((vc * vc).sum()) * Cd
        w[i] = (vc * Cc).sum() / den if den > 0 else 0.0
    w = np.maximum(w, 0.0)
    w /= w.sum() if w.sum() > 0 else 1.0
    S = np.zeros((n, n))
    T = np.zeros((p, n))
    for i in range(maps):
        a = As[i]
        m = Ls[i].shape[0]
        Ci = Ls[i] + np.diag(2.0 * np.bincount(a, minlength=m))
        d = np.sqrt(np.maximum(Ci.sum(1), 1))
        Q = Ci / d[:, None] / d
        S += w[i] * Q[np.ix_(a, a)]
        T += w[i] * Q[np.ix_(Bs[i], a)]
    ew, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / ew)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8944, best so far 0.8944 on the same seeds: +0.0000 (standard error 0.0000; children better / worse: 0 / 0)
  rqa       0.6377  (+0.0000)
  autocorr  0.9062  (+0.0000)
  spectr    0.9815  (+0.0000)
  mix       0.9780  (+0.0000)
  tsfresh   0.9688  (+0.0000)
time 25.7 s. Score calls left: 2.
```

## run_python Inspect the spread of map-consistency weights

```python
import numpy as np
from movement_lab import load, standardize, train_map, links, folds

X, y, child = load("autocorr")
tr = np.setdiff1d(np.arange(len(y)), folds(child, 1)[0])
Z, _ = standardize(X[tr], X[folds(child, 1)[0]])
Z = np.clip(Z, -3, 3)
Ls = []
for i in range(30):
    W = train_map(Z, 1000 * 1 + i, 8, passes=100)
    Ls.append(links(Z, W))
C = np.sum(Ls, axis=0)
iu = np.tril_indices(64, -1)
Cv = C[iu]; Cc = Cv - Cv.mean(); Cd = np.sqrt((Cc*Cc).sum())
w = []
for L in Ls:
    v = L[iu]; vc = v - v.mean()
    den = np.sqrt((vc*vc).sum()) * Cd
    w.append((vc*Cc).sum()/den if den > 0 else 0.0)
w = np.array(w)
print("weights: min %.3f med %.3f max %.3f, sd %.4f" % (w.min(), np.median(w), w.max(), w.std()))
print("normalised weight spread: min %.4f max %.4f" % (np.maximum(w,0).min()/np.maximum(w,0).sum(), np.maximum(w,0).max()/np.maximum(w,0).sum()))
```

```
script: scripts/step03.py
exit code: 0   time: 1.9 s
--- stdout ---
weights: min 0.598 med 0.736 max 0.768, sd 0.0338
normalised weight spread: min 0.0273 max 0.0351

```

## run_python Compare flat vs sharpened consistency weights on autocorr, seeds 1-2

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, score, GROUPS, load, standardize, folds

def make_cluster(power):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        maps, size, passes = 30, 8, 100
        n, p = len(Ztr), len(Zte)
        Ls, As, Bs = [], [], []
        for i in range(maps):
            W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            Ls.append(links(Ztr, W)); As.append(a); Bs.append(b)
        C = np.sum(Ls, axis=0)
        iu = np.tril_indices(size * size, -1)
        Cv = C[iu]; Cc = Cv - Cv.mean(); Cd = np.sqrt((Cc * Cc).sum())
        w = np.array([( (Ls[i][iu] - Ls[i][iu].mean()) * Cc).sum() /
                      (np.sqrt(((Ls[i][iu] - Ls[i][iu].mean())**2).sum()) * Cd) for i in range(maps)])
        w = np.maximum(w, 1e-9) ** power
        w /= w.sum()
        S = np.zeros((n, n)); T = np.zeros((p, n))
        for i in range(maps):
            a = As[i]; m = Ls[i].shape[0]
            Ci = Ls[i] + np.diag(2.0 * np.bincount(a, minlength=m))
            d = np.sqrt(np.maximum(Ci.sum(1), 1)); Q = Ci / d[:, None] / d
            S += w[i] * Q[np.ix_(a, a)]
            T += w[i] * Q[np.ix_(Bs[i], a)]
        ew, U, d = top_vectors(S, GROUPS)
        lab, centres = kmeans(unit_rows(U), GROUPS, seed)
        V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / ew)
        return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return cluster

for power in (1, 6, 12):
    out = score(make_cluster(power), sets=("autocorr",), seeds=(1, 2))
    print("power", power, "autocorr", round(out["autocorr"], 4))
```

```
script: scripts/step04.py
exit code: 0   time: 51.56 s
--- stdout ---
power 1 autocorr 0.9039
power 6 autocorr 0.9028
power 12 autocorr 0.9028

```

## finish 

```
Done.
```

## Summary

Built the weighted-vote method: 30 robust 8x8 maps, accumulated their 8x8 link matrices into a co-association matrix C, computed each map's Pearson correlation with C over the lower-triangular entries, clipped at 0 and normalised, and used those as weights for the S/T vote accumulation (everything else identical to best.py). The scorer gave mean 0.8944 — exactly the current best, with 0/0 children changed, identical per-set accuracies. Reason (tested): all 30 maps correlate strongly and similarly with the consensus (correlations 0.60–0.77, sd 0.034), so the normalised weights span only 0.027–0.035 and the weighted vote is numerically the flat vote. A local check sharpening the weights (correlation^6, correlation^12 on autocorr, seeds 1–2) gave 0.9028 vs 0.9039 for flat weights — no improvement. The ensemble is already robust: poor maps do not exist to down-weight, so consistency-based weighting has no signal to exploit.
