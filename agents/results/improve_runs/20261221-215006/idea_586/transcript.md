# Drop diagonal self-similarity from co-association

After averaging the 30 co-association matrices into C (432×432), zero out the diagonal (set C[i,i] = 0 for all i). Then proceed with the standard spectral reading: top_vectors on the modified C, unit_rows, k-means with k=7.

Why: Self-similarity (C[i,i]) inflates every row sum and biases the spectral embedding toward identity rather than toward inter-row cluster structure. Removing it lets the eigenvectors capture genuine between-segment relationships, which should sharpen group boundaries.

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

## run_python list working folder

```python
import os
print(sorted(os.listdir('.')))
```

```
script: scripts/step01.py
exit code: 0   time: 0.03 s
--- stdout ---
['best.py', 'libsom_core.so', 'movement_dev.npz', 'movement_lab.py', 'scripts', 'som_core.py', 'tmp', 'transcript.md']

```

## run_python smoke-test diagonal-zeroed variant on autocorr, seed 1

```python
import math, time
import numpy as np
import movement_lab as ml
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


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


def _vote_nodiag(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S[np.diag_indices_from(S)] = 0.0            # THE ONE CHANGE
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return _vote_nodiag(Ztr, Zte, seed)


X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1, 9)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("one call: %.1f s, groups=%s" % (time.time() - t0, sorted(set(gtr)) + sorted(set(gte))))
print("hits:", ml.hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step02.py
exit code: 0   time: 2.09 s
--- stdout ---
one call: 2.0 s, groups=[np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6), np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)]
hits: 0.9375

```

## run_python compare nodiag vs baseline on autocorr+mix, seeds 0-2

```python
import math, time
import numpy as np
import movement_lab as ml
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS
exec(open("best.py").read())   # baseline: _qnorm + vote_links(30, 8, 100)


def _vote_nodiag(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S[np.diag_indices_from(S)] = 0.0
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster_nodiag(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return _vote_nodiag(Ztr, Zte, seed)


t0 = time.time()
base = ml.score(cluster, sets=("autocorr", "mix"), seeds=range(3))
t1 = time.time()
new = ml.score(cluster_nodiag, sets=("autocorr", "mix"), seeds=range(3))
t2 = time.time()
print("baseline: ", {k: round(v, 4) for k, v in base.items()}, "%.0fs" % (t1 - t0))
print("nodiag:   ", {k: round(v, 4) for k, v in new.items()}, "%.0fs" % (t2 - t1))
print("diff per set:", {s: round(new[s] - base[s], 4) for s in ("autocorr", "mix")})
```

```
script: scripts/step03.py
exit code: 0   time: 107.41 s
--- stdout ---
baseline:  {'autocorr': 0.8958, 'mix': 0.9884, 'mean': 0.9421} 53s
nodiag:    {'autocorr': 0.8958, 'mix': 0.9884, 'mean': 0.9421} 55s
diff per set: {'autocorr': 0.0, 'mix': 0.0}

```

## run_python diagnose whether zeroing the diagonal changes S, eigenvectors, and the partition

```python
import numpy as np
import movement_lab as ml
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS
exec(open("best.py").read())

X, y, child = ml.load("autocorr")
te = ml.folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])

# build S once, with and without diagonal
S = np.zeros((len(Ztr), len(Ztr)))
for i in range(30):
    W = train_map(Ztr, 1000 * 1 + i, 8, passes=100)
    a = dist(Ztr, W).argmin(1)
    C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1), 1))
    Q = C / d[:, None] / d
    S += Q[np.ix_(a, a)] / 30

diag = S[np.diag_indices_from(S)]
rs = S.sum(1)
print("diag: mean %.4f max %.4f | rowsum: mean %.4f min %.4f" % (diag.mean(), diag.max(), rs.mean(), rs.min()))
print("diag share of rowsum: mean %.3f" % (diag / rs).mean())

S2 = S.copy(); S2[np.diag_indices_from(S2)] = 0.0
w1, U1, _ = top_vectors(S, 7)
w2, U2, _ = top_vectors(S2, 7)
print("eigenvalues:", np.round(w1, 3), np.round(w2, 3))
print("eigenvector corr (per col):", np.round([np.corrcoef(U1[:, j], U2[:, j])[0, 1] for j in range(7)], 4))

lab1, c1 = kmeans(unit_rows(U1), 7, 1)
lab2, c2 = kmeans(unit_rows(U2), 7, 1)
print("same partition:", np.array_equal(lab1, lab2), "| same hits on test:", None)
from collections import Counter
print("cluster sizes1:", sorted(Counter(lab1).values()))
print("cluster sizes2:", sorted(Counter(lab2).values()))
```

```
script: scripts/step04.py
exit code: 0   time: 1.9 s
--- stdout ---
diag: mean 0.5162 max 0.6061 | rowsum: mean 7.2623 min 2.9815
diag share of rowsum: mean 0.076
eigenvalues: [0.93  0.945 0.951 0.969 0.985 0.993 1.   ] [0.924 0.942 0.947 0.967 0.984 0.992 1.   ]
eigenvector corr (per col): [-0.9997 -0.9994 -0.9996 -0.9999 -0.9999 -0.9999 -0.9997]
same partition: True | same hits on test: None
cluster sizes1: [38, 47, 48, 48, 56, 67, 80]
cluster sizes2: [38, 47, 48, 48, 56, 67, 80]

```

## score best.py pipeline, but S diagonal zeroed before the spectral reading

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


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
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S[np.diag_indices_from(S)] = 0.0          # drop diagonal self-similarity
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9014, best so far 0.9009 on the same seeds: +0.0005 (standard error 0.0006; children better / worse: 4 / 2)
  rqa       0.6562  (+0.0023)
  autocorr  0.8993  (+0.0000)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 27.6 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: best.py's pipeline (quantile-normalize, 30 short robust 8x8 maps vote into a co-association matrix S, spectral reading) with the one change — S[i,i] zeroed before top_vectors/unit_rows/k-means. Scored on 5 seeds, all five sets: mean 0.9014 vs best 0.9009, +0.0005 with se 0.0006 — below the 0.005 noise floor. autocorr, spectr, mix, tsfresh give bit-identical accuracy; only rqa differs (+0.0023). Verdict: no effect, not worth adopting. Reason (verified in a diagnostic run): the diagonal of S is nearly constant across rows (mean 0.516, max 0.606, only ~7.6% of the mean row sum of 7.3), so zeroing it is equivalent to subtracting a multiple of the identity — it shifts all eigenvalues uniformly (~0.93→0.924 … 1.0→1.0) and leaves the eigenvectors essentially unchanged (per-column correlation ≥ 0.9997), and the k-means partition comes out literally identical. The anticipated "bias toward identity" does not bite because the self-similarity is nearly uniform across rows and the between-row co-association dominates the row sums. The small rqa uptick is untested — guess: fold-level noise or a slight reweighting from the changed row-sum normalization in top_vectors, not a real sharpening of boundaries.
