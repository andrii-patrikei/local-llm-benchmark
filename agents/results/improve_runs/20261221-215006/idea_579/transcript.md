# Power-transform co-association before spectral

After averaging all 30 co-association matrices into C (432×432) and normalizing rows, compute C_pow[i,j] = C[i,j]^0.7 before calling top_vectors. Keep all other steps identical. The exponent 0.7 slightly expands the dynamic range of weak-to-medium links relative to strong links, allowing spectral eigenvectors to capture finer cluster boundaries at task edges without discarding the dominant structure.

Why: The current C matrix is dominated by a few very strong intra-task links; exponent 0.7 is a gentler reweighting than the sqrt (exp=0.5) that failed badly, and unlike rank transforms it preserves magnitude ordering, which the spectral step needs.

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

## run_python Time one map and compare baseline vs power-transform variants on autocorr, seed 1

```python
import os, time, math
import numpy as np
import importlib.util

print("files:", sorted(os.listdir("."))[:20])
try:
    import som_core
    print("som_core available")
except Exception as e:
    print("som_core missing:", e)

spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)
_qnorm = best._qnorm

from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS

def make(p, transform_T):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
        S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
        for i in range(30):
            W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / 30
            T += Q[np.ix_(b, a)] / 30
        Sp = np.maximum(S, 0.0) ** p
        Tp = np.maximum(T, 0.0) ** p if transform_T else T
        w, U, dd = top_vectors(Sp, GROUPS)
        lab, centres = kmeans(unit_rows(U), GROUPS, seed)
        V = unit_rows(Tp / np.sqrt(np.maximum(Tp.sum(1), 1e-12))[:, None] / dd @ U / w)
        return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return cluster

# quick timing: one map on autocorr seed 1 fold
from movement_lab import load, standardize, folds
X, y, child = load("autocorr")
fl = folds(child, 1)
tr = np.setdiff1d(np.arange(len(y)), fl[0])
Ztr, Zte = standardize(X[tr], X[fl[0]])
Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
t0 = time.time(); W = train_map(Ztr, 1, 8, passes=100); print("one map:", round(time.time()-t0, 2), "s, rows:", len(Ztr))

from movement_lab import score
t0 = time.time()
r_base = score(make(1.0, False), sets=("autocorr",), seeds=(1,), jobs=4)
print("base  :", r_base, round(time.time()-t0, 1), "s")
t0 = time.time()
r_s = score(make(0.7, False), sets=("autocorr",), seeds=(1,), jobs=4)
print("S^0.7 :", r_s, round(time.time()-t0, 1), "s")
t0 = time.time()
r_b = score(make(0.7, True), sets=("autocorr",), seeds=(1,), jobs=4)
print("both  :", r_b, round(time.time()-t0, 1), "s")
```

```
script: scripts/step01.py
exit code: 0   time: 18.12 s
--- stdout ---
files: ['best.py', 'libsom_core.so', 'movement_dev.npz', 'movement_lab.py', 'scripts', 'som_core.py', 'tmp', 'transcript.md']
som_core available
one map: 0.06 s, rows: 384
base  : {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629} 6.0 s
S^0.7 : {'autocorr': 0.8935185185185185, 'mean': 0.8935185185185185} 5.9 s
both  : {'autocorr': 0.8935185185185185, 'mean': 0.8935185185185185} 6.2 s

```

## run_python Compare baseline vs power 0.7 on rqa and mix, seed 1

```python
import time
import numpy as np
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)
_qnorm = best._qnorm
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, score

def make(p):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
        S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
        for i in range(30):
            W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / 30
            T += Q[np.ix_(b, a)] / 30
        Sp = np.maximum(S, 0.0) ** p
        w, U, dd = top_vectors(Sp, GROUPS)
        lab, centres = kmeans(unit_rows(U), GROUPS, seed)
        V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
        return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return cluster

for s in ("rqa", "mix"):
    t0 = time.time()
    rb = score(make(1.0), sets=(s,), seeds=(1,), jobs=4)
    rp = score(make(0.7), sets=(s,), seeds=(1,), jobs=4)
    print(s, "base", round(rb["mean"], 4), "| pow0.7", round(rp["mean"], 4), "|", round(time.time()-t0,1), "s")
```

```
script: scripts/step02.py
exit code: 0   time: 24.23 s
--- stdout ---
rqa base 0.6597 | pow0.7 0.6412 | 12.0 s
mix base 0.9884 | pow0.7 0.9884 | 12.2 s

```

## score Power-transform (exp 0.7) the averaged co-association matrix S before top_vectors, all else identical to best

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
    # vote_links with power-transformed co-association before spectral
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    w, U, dd = top_vectors(np.maximum(S, 0.0) ** 0.7, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8951, best so far 0.9009 on the same seeds: -0.0058 (standard error 0.0017; children better / worse: 6 / 22)
  rqa       0.6377  (-0.0162)
  autocorr  0.8866  (-0.0127)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9745  (+0.0012)
time 25.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: copied vote_links (30 short robust 8x8 maps, qnorm clip 2.5) and applied the proposed change — elementwise power transform C^0.7 on the averaged, row-normalized co-association matrix S before top_vectors, everything else identical. Local checks on one seed per set agreed with the trend (autocorr −0.007, rqa −0.019, mix 0.000), and the full scorer confirmed: mean 0.8951 vs best 0.9009 (−0.0058), worse on 22/28 children, with the damage on rqa (−0.016) and autocorr (−0.013) and no gain on the other three sets. Conclusion: the power transform hurts. Likely reason: squaring-down the co-association values compresses the already-weak inter-node links toward the noise floor, so the leading eigenvectors of the row-normalized matrix pick up less reliable structure (the transform re-weights rows in a way that top_vectors' own row-sum scaling cannot undo); the dominant intra-task links were not the problem to begin with, and the spectral reading of the untransformed S is already near the ceiling on the strong sets (mix, spectr). Guess: the negative effect on rqa comes from the weakest feature set, where link magnitudes are smallest and the transform distorts them most — not tested per-set in depth.
