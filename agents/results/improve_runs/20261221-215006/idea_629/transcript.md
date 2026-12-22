# Gaussian kernel spectral embedding instead of binary co-association

After the 30 maps produce their individual best-node assignments, for each map m compute the full pairwise Manhattan distance matrix D_m on quantile-normalized features (432×432). For each map, compute a soft co-association matrix K_m = exp(-D_m² / (2 * median(D_m)²)). Average K = mean of all K_m. Pass K to the standard spectral reading: row-normalize as Q = K / outer(row_sums, row_sums), then top_vectors, unit_rows, kmeans_7.

Why: The current binary co-association records only the top-2 node pairs per row, discarding all graded distance information. A Gaussian kernel on the full distance matrix captures the continuous similarity structure, which is especially valuable for segments near group boundaries where the hard binary signal is most ambiguous.

## run_python list working folder

```python
import os
print(os.listdir('.'))
```

```
script: scripts/step01.py
exit code: 0   time: 0.06 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']

```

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

## run_python test Gaussian-kernel spectral cluster on autocorr/seed1 vs best

```python
import math, time
import numpy as np
from movement_lab import top_vectors, unit_rows, kmeans, dist, GROUPS, score, load, standardize, folds, hits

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

def cluster(Ztr, Zte, seed, mult=1.0):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    D = dist(Ztr, Ztr)
    sigma = mult * np.median(D)
    K = np.exp(-0.5 * (D / sigma) ** 2)
    d = np.sqrt(np.maximum(K.sum(1), 1e-12))
    Q = K / d[:, None] / d
    w, U, dd = top_vectors(Q, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    Dte = dist(Zte, Ztr)
    T = np.exp(-0.5 * (Dte / sigma) ** 2) / d[None, :]
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

# quick local check on one set / seed, and compare with best
import best as B
t0=time.time()
r_new = score(cluster, sets=("autocorr",), seeds=(1,))
t1=time.time()
r_old = score(B.cluster, sets=("autocorr",), seeds=(1,))
print("new autocorr seed1:", r_new, f"{t1-t0:.1f}s")
print("best autocorr seed1:", r_old)
# group sanity
X,y,ch = load("autocorr")
f = folds(ch, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), f)
gtr,gte = cluster(*standardize(X[tr], X[f]), 1)
print("n groups tr:", len(set(gtr)), "n groups gte:", len(set(gte)))
```

```
script: scripts/step02.py
exit code: 0   time: 10.63 s
--- stdout ---
new autocorr seed1: {'autocorr': 0.8148148148148148, 'mean': 0.8148148148148148} 0.3s
best autocorr seed1: {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}
n groups tr: 7 n groups gte: 7

```

## run_python scan bandwidth multiplier on autocorr seeds 1,2

```python
import math, numpy as np
from movement_lab import top_vectors, unit_rows, kmeans, dist, GROUPS, score, load, standardize, folds

exec(open('scripts/step02.py').read().split('# quick local check')[0])  # reuse defs

for mult in (0.25, 0.4, 0.6, 0.8):
    r = score(lambda Ztr, Zte, s: cluster(Ztr, Zte, s, mult=mult), sets=("autocorr",), seeds=(1,2))
    print(mult, round(r["autocorr"],4))
```

```
script: scripts/step03.py
exit code: 0   time: 3.27 s
--- stdout ---
0.25 0.7789
0.4 0.7627
0.6 0.8056
0.8 0.8252

```

## run_python scan larger bandwidths and best baseline on same seeds

```python
import numpy as np
from movement_lab import score
exec(open('scripts/step02.py').read().split('# quick local check')[0])
import best as B
for mult in (1.0, 1.5, 2.5):
    r = score(lambda Ztr, Zte, s: cluster(Ztr, Zte, s, mult=mult), sets=("autocorr",), seeds=(1,2))
    print("mult", mult, round(r["autocorr"],4))
print("best ", round(score(B.cluster, sets=("autocorr",), seeds=(1,2))["autocorr"],4))
```

```
script: scripts/step04.py
exit code: 0   time: 22.55 s
--- stdout ---
mult 1.0 0.8102
mult 1.5 0.838
mult 2.5 0.772
best  0.897

```

## score Gaussian-kernel spectral embedding (sigma=median pairwise distance) instead of binary co-association; quantile normalization kept from best

```python
import math
import numpy as np
from movement_lab import top_vectors, unit_rows, kmeans, dist, GROUPS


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
    # Gaussian kernel on the full pairwise Manhattan distances of the
    # quantile-normalized training features (map-independent, so the mean
    # over the 30 maps collapses to this single kernel).
    D = dist(Ztr, Ztr)
    sigma = np.median(D)
    K = np.exp(-0.5 * (D / sigma) ** 2)
    d = np.sqrt(np.maximum(K.sum(1), 1e-12))
    Q = K / d[:, None] / d
    w, U, dd = top_vectors(Q, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    # Nyström-style extension of the test rows into the same space
    Dte = dist(Zte, Ztr)
    T = np.exp(-0.5 * (Dte / sigma) ** 2) / d[None, :]
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8370, best so far 0.9009 on the same seeds: -0.0639 (standard error 0.0081; children better / worse: 4 / 47)
  rqa       0.6377  (-0.0162)
  autocorr  0.8102  (-0.0891)
  spectr    0.9352  (-0.0544)
  mix       0.9178  (-0.0706)
  tsfresh   0.8843  (-0.0891)
time 1.0 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the Gaussian-kernel spectral embedding: quantile-normalized features (kept from the best method), then K = exp(-D²/(2·median(D)²)) on the full 432×432 pairwise Manhattan distance matrix, row-normalized (Q = K/d/d), top_vectors → unit_rows → kmeans_7, with a Nyström-style extension of the test rows into the same eigenspace. Note: the idea's "average of K_m over 30 maps" is degenerate — D_m is the distance matrix on the features, which is identical for every map, so the ensemble collapses to a single kernel and the SOMs contribute nothing.

Score (official): mean 0.8370 vs best 0.9009, i.e. −0.064 (SE 0.008), worse on 47/51 children; every feature set is down (autocorr −0.089, tsfresh −0.089, mix −0.071, spectr −0.054, rqa −0.016). A local bandwidth scan (σ = 0.25–2.5 × median) stayed in 0.76–0.84 on autocorr, far below the baseline's 0.897, so the failure is not a bandwidth choice.

Most likely reason: the best method's accuracy comes from the ensemble of 30 short maps voting on node co-association, which acts as a denoised, topology-aware similarity; a single global Gaussian kernel on heavy-tailed 27-d distances is too smooth and dominated by a few extreme coordinates, so its leading eigenvectors mix task structure with noise (especially on rqa/autocorr). Also the loss of the map ensemble removes the repeated random initializations that stabilize the spectral reading. Not tested further — per instructions, no rescue.
