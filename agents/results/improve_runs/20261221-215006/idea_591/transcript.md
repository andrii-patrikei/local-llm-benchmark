# Inverse-variance weight per feature

Before _qnorm, compute for each of the 27 features a spread statistic from Ztr: the interquartile range IQR_j = Q3 - Q1 of column j. Compute weights w_j = (median of all IQR values) / (IQR_j + 1e-8). Apply these weights to the columns of Ztr and Zte before passing to _qnorm, i.e. Ztr_scaled = Ztr * w and Zte_scaled = Zte * w (broadcasting w across columns). Then run the rest of the pipeline (clip at 2.5, 30 maps, size 8, 100 passes) unchanged. The quantile normalization will then rank the re-weighted columns, so features with tighter spread get amplified relative to features with wider spread.

Why: Some features are nearly constant noise while others carry the task signal; equalizing their influence after quantile normalization gives the map training a better-conditioned geometry without discarding any feature, and it is a single multiplicative step that changes nothing else.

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

## run_python Run idea vs baseline on one feature set/seed: runtime, group count, accuracy

```python
import math, time
import numpy as np
from movement_lab import load, folds, standardize, vote_links, hits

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

def base(Ztr, Zte, seed):
    A, B = _qnorm(Ztr, Zte, 2.5)
    return vote_links(A, B, seed, maps=30, size=8, passes=100)

def idea(Ztr, Zte, seed):
    iqr = np.percentile(Ztr, 75, axis=0) - np.percentile(Ztr, 25, axis=0)
    w = np.median(iqr) / (iqr + 1e-8)
    A, B = _qnorm(Ztr * w, Zte * w, 2.5)
    return vote_links(A, B, seed, maps=30, size=8, passes=100)

X, y, child = load("autocorr")
te = folds(child, 1, k=9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

iqr = np.percentile(Ztr, 75, axis=0) - np.percentile(Ztr, 25, axis=0)
w = np.median(iqr) / (iqr + 1e-8)
print("weights: min %.2f med %.2f max %.2f" % (w.min(), np.median(w), w.max()))

t0 = time.time(); gb, gt = base(Ztr, Zte, 1); tb = time.time() - t0
t0 = time.time(); gi, gt2 = idea(Ztr, Zte, 1); ti = time.time() - t0
print("time base %.1f s, idea %.1f s" % (tb, ti))
print("groups: base %d, idea %d" % (len(set(gb.tolist())), len(set(gi.tolist()))))
print("train groups identical:", np.array_equal(gb, gi))
print("acc base %.4f, idea %.4f" % (hits(gb, gt, y[tr], y[te]).mean(), hits(gi, gt2, y[tr], y[te]).mean()))
```

```
script: scripts/step01.py
exit code: 0   time: 4.37 s
--- stdout ---
weights: min 0.87 med 1.00 max 3.10
time base 2.1 s, idea 2.1 s
groups: base 7, idea 7
train groups identical: True
acc base 0.9375, idea 0.9375

```

## run_python Measure test-row distortion and full 9-fold accuracy on autocorr seed 1

```python
import math, time
import numpy as np
from movement_lab import load, folds, standardize, vote_links, hits, score

exec(open('scripts/step01.py').read().split('X, y, child')[0])  # reuse defs? no, redefine cleanly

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

def base(Ztr, Zte, seed):
    A, B = _qnorm(Ztr, Zte, 2.5)
    return vote_links(A, B, seed, maps=30, size=8, passes=100)

def idea(Ztr, Zte, seed):
    iqr = np.percentile(Ztr, 75, axis=0) - np.percentile(Ztr, 25, axis=0)
    w = np.median(iqr) / (iqr + 1e-8)
    A, B = _qnorm(Ztr * w, Zte * w, 2.5)
    return vote_links(A, B, seed, maps=30, size=8, passes=100)

# how much do the test rows move before clustering?
X, y, child = load("autocorr")
te = folds(child, 1, k=9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
iqr = np.percentile(Ztr, 75, axis=0) - np.percentile(Ztr, 25, axis=0)
w = np.median(iqr) / (iqr + 1e-8)
A1, B1 = _qnorm(Ztr, Zte, 2.5)
A2, B2 = _qnorm(Ztr * w, Zte * w, 2.5)
print("train Q identical:", np.array_equal(A1, A2))
print("test Q changed rows: %d/%d, max abs diff %.2f" % ((np.abs(B1 - B2) > 1e-9).any(1).sum(), len(B2), np.abs(B1 - B2).max()))

t0 = time.time()
sb = score(base, sets=("autocorr",), seeds=(1,))
si = score(idea, sets=("autocorr",), seeds=(1,))
print("score time %.1f s" % (time.time() - t0))
print("autocorr seed1  base %.4f  idea %.4f" % (sb["autocorr"], si["autocorr"]))
```

```
script: scripts/step02.py
exit code: 0   time: 20.26 s
--- stdout ---
train Q identical: True
test Q changed rows: 0/48, max abs diff 0.00
score time 20.1 s
autocorr seed1  base 0.9005  idea 0.9005

```

## score Inverse-variance (IQR) feature weights applied to Ztr and Zte before _qnorm, rest of pipeline unchanged

```python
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


def _iqr_weights(Ztr):
    iqr = np.percentile(Ztr, 75, axis=0) - np.percentile(Ztr, 25, axis=0)
    return np.median(iqr) / (iqr + 1e-8)


def cluster(Ztr, Zte, seed):
    w = _iqr_weights(Ztr)
    Ztr, Zte = _qnorm(Ztr * w, Zte * w, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.9009, best so far 0.9009 on the same seeds: +0.0000 (standard error 0.0000; children better / worse: 0 / 0)
  rqa       0.6539  (+0.0000)
  autocorr  0.8993  (+0.0000)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 27.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed idea: per-feature inverse-variance weights w_j = median(IQR)/(IQR_j + 1e-8) computed from Ztr, applied to Ztr and Zte before _qnorm, with the rest of the pipeline (clip 2.5, vote_links, 30 maps, size 8, 100 passes) unchanged.

Scores: mean 0.9009, identical to the current best on all five feature sets (rqa 0.6539, autocorr 0.8993, spectr 0.9896, mix 0.9884, tsfresh 0.9734), +0.0000 everywhere, 0 children better / 0 worse. Verified earlier on one set/seed too: training groups identical, test quantiles identical (0/48 rows changed), accuracy identical (0.9005 both).

Most likely reason (verified, not a guess): _qnorm is a rank-based quantile normalization. Multiplying each column by a positive weight preserves the within-column ordering, so the training ranks, the tab lookups, and the searchsorted positions of the test rows (searched in the correspondingly scaled sorted column) are all unchanged — the weights are absorbed entirely by the rank transformation. The idea's premise that scaling changes the geometry handed to the map is false here, because qnorm already equalizes the columns' influence; the only way IQR weights could matter is if they were applied AFTER _qnorm, which is a different change and was not tested. The idea is inert, not harmful: it can neither improve nor degrade the method.
