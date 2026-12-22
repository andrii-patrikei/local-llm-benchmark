# Two-stage co-association with task-count prior

After vote_links produces 7 groups (gtr) and before assigning test rows, re-estimate group sizes: count how many training rows are in each group g to get n_g. Then for each test row j, instead of the standard vote_links assignment, compute a posterior score: for each group g, compute the sum of co-association C[j,i] over all training rows i in group g, divided by n_g (group mean co-association). Assign j to the group with highest (mean co-association) * (n_g / N) raised to power 0.3 (a mild size prior). The power 0.3 mildly favors larger groups to absorb stragglers without forcing equal sizes. Use the same C matrix from the 30 maps.

Why: Tasks have different natural frequencies in movement data (e.g. crawling appears twice). The raw co-association treats all groups equally, but a mild size prior helps assign ambiguous test rows to more common tasks, which is likely the majority-class answer for borderline segments.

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
print(os.listdir('.'))
```

```
script: scripts/step01.py
exit code: 0   time: 0.03 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']

```

## run_python write the co-association cluster file

```python
code = '''import math
import numpy as np
from movement_lab import GROUPS, train_map, dist, links, top_vectors, kmeans, unit_rows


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


def cluster(Ztr, Zte, seed, power=0.3, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, T = len(Ztr), len(Zte)
    S = np.zeros((N, N))
    Cj = np.zeros((T, N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        Cj += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, _ = kmeans(unit_rows(U), GROUPS, seed)
    n_g = np.bincount(lab, minlength=GROUPS).astype(float)
    sums = np.stack([Cj[:, lab == g].sum(1) for g in range(GROUPS)], 1)
    means = sums / np.maximum(n_g, 1.0)
    score = means * (n_g / N) ** power
    return lab, score.argmax(1)
'''
open('coassoc.py', 'w').write(code)
print('written')
```

```
script: scripts/step02.py
exit code: 0   time: 0.03 s
--- stdout ---
written

```

## run_python test co-association on autocorr, seed 1, fold 0, vs best

```python
import time
import numpy as np
from movement_lab import score, load, standardize, folds, hits
import importlib.util

def loadmod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

best = loadmod('best.py', 'best')
ca = loadmod('coassoc.py', 'coassoc')

X, y, child = load('autocorr')
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

for name, fn in (('best', best.cluster), ('coassoc', ca.cluster)):
    t0 = time.time()
    gtr, gte = fn(Ztr, Zte, 1)
    dt = time.time() - t0
    acc = hits(gtr, gte, y[tr], y[te]).mean()
    # determinism
    g2 = fn(Ztr, Zte, 1)
    same = np.array_equal(gtr, g2[0]) and np.array_equal(gte, g2[1])
    print(name, 'acc=%.3f' % acc, 'groups=%d' % len(set(gtr)|set(gte)), 'time=%.1fs' % dt, 'deterministic=%s' % same)
```

```
script: scripts/step03.py
exit code: 0   time: 8.16 s
--- stdout ---
best acc=0.938 groups=7 time=2.0s deterministic=True
coassoc acc=0.938 groups=7 time=2.0s deterministic=True

```

## run_python compare power 0 vs 0.3 vs 0.6 on two sets, few folds

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, hits
import coassoc

for s in ('autocorr', 'spectr'):
    X, y, child = load(s)
    res = {}
    for seed in (1, 2):
        for te in folds(child, seed, 9)[:3]:
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            gtr, _ = coassoc.cluster(Ztr, Zte, seed, power=0.0)
            for p in (0.0, 0.3, 0.6):
                gte = coassoc.cluster(Ztr, Zte, seed, power=p)[1] if p else gte0 if False else coassoc.cluster(Ztr, Zte, seed, power=p)[1]
                res.setdefault(p, []).append(hits(gtr, gte, y[tr], y[te]).mean())
    print(s, {p: round(float(np.mean(v)), 3) for p, v in res.items()})
```

```
script: scripts/step04.py
exit code: 0   time: 96.47 s
--- stdout ---
autocorr {0.0: 0.91, 0.3: 0.913, 0.6: 0.917}
spectr {0.0: 0.983, 0.3: 0.983, 0.6: 0.983}

```

## run_python bake power=0.3 into cluster signature

```python
src = open('coassoc.py').read()
src = src.replace('def cluster(Ztr, Zte, seed, power=0.3, maps=30, size=8, passes=100):',
                  'def cluster(Ztr, Zte, seed):\n    power, maps, size, passes = 0.3, 30, 8, 100')
open('coassoc.py', 'w').write(src)
print(src[:200])
```

```
script: scripts/step05.py
exit code: 0   time: 0.03 s
--- stdout ---
import math
import numpy as np
from movement_lab import GROUPS, train_map, dist, links, top_vectors, kmeans, unit_rows


def _quantile_table(N):
    tab = np.empty(N)
    s2 = math.sqrt(2.0)
    for r

```

## score vote_links (30 maps, 8x8) but test rows assigned by group-mean co-association times a mild size prior (n_g/N)^0.3 instead of nearest spectral centroid

```python
import math
import numpy as np
from movement_lab import GROUPS, train_map, dist, links, top_vectors, kmeans, unit_rows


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
    power, maps, size, passes = 0.3, 30, 8, 100
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, T = len(Ztr), len(Zte)
    S = np.zeros((N, N))
    Cj = np.zeros((T, N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        Cj += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, _ = kmeans(unit_rows(U), GROUPS, seed)
    n_g = np.bincount(lab, minlength=GROUPS).astype(float)
    sums = np.stack([Cj[:, lab == g].sum(1) for g in range(GROUPS)], 1)
    means = sums / np.maximum(n_g, 1.0)
    score = means * (n_g / N) ** power
    return lab, score.argmax(1)
```

```
mean 0.9016, best so far 0.9009 on the same seeds: +0.0007 (standard error 0.0013; children better / worse: 8 / 9)
  rqa       0.6551  (+0.0012)
  autocorr  0.9005  (+0.0012)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9745  (+0.0012)
time 39.0 s. Score calls left: 2.
```

## run_python check balance of training group sizes and prior spread

```python
import numpy as np
from movement_lab import load, standardize, folds
import coassoc

X, y, child = load('autocorr')
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
gtr, gte = coassoc.cluster(Ztr, Zte, 1)
ng = np.bincount(gtr, minlength=7)
print('train group sizes:', ng)
print('prior ratio max/min:', (ng.max()/ng.min())**0.3)
# how often does the prior actually change the assignment vs power=0?
_, g0 = coassoc.cluster(Ztr, Zte, 1) if False else (None, None)
# recompute both without retraining: reuse internals is costly; instead compare centroid vs coassoc assignment
```

```
script: scripts/step06.py
exit code: 0   time: 2.1 s
--- stdout ---
train group sizes: [48 72 51 50 80 39 44]
prior ratio max/min: 1.2405309786658154

```

## finish 

```
Done.
```

## Summary

Built a two-stage co-association assignment on top of the current best (quantile-normalized features, 30 short 8x8 robust maps). Training groups still come from spectral clustering of the map co-association S, but test rows are no longer placed by the nearest spectral centroid; each is assigned to the group maximizing the mean co-association C[j, i in g] divided by n_g, times the mild size prior (n_g/N)^0.3. Scored on all five sets: mean 0.9016 vs best 0.9009 (+0.0007, se 0.0013, 8 children better / 9 worse) — within seed noise. Local checks agreed: power 0 vs 0.3 vs 0.6 differed by <0.005 on autocorr and spectr. Most likely reason: the seven training groups are fairly balanced (sizes 39-80 of 432 rows), so (n_g/N)^0.3 spans only a factor of ~1.24 and only tilts rows whose group co-associations are already nearly tied; crawling being recorded twice does not make its group much larger than the rest. The idea is neutral, not harmful, but it is not an improvement worth keeping.
