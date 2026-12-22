# Per-child rank normalization before clipping

Before applying _qnorm, normalize features within each child. For each child's 8 segments, replace each feature value with its rank (0-7) among those 8 segments, then map to a Gaussian quantile using the 8-element quantile table. Apply the global _qnorm and ±2.5 clip afterwards. This removes between-child level differences (e.g. body mass, limb length) while preserving within-child task-discriminating patterns.

Why: Children differ in baseline movement amplitude across all 8 segments; removing per-child offsets lets the map and co-association focus on task-specific movement shape rather than who the child is, which should improve cross-child task grouping.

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

## run_python check whether children can be inferred from features alone

```python
import numpy as np
from movement_lab import load, standardize, folds, dist
import movement_lab as ml

for s in ("mix", "rqa", "autocorr"):
    X, y, child = load(s)
    names = list(dict.fromkeys(child))
    cid = np.array([names.index(c) for c in child])
    te = folds(child, 1, 9)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Z, _ = standardize(X[tr], X[tr])
    n = len(tr)
    # k-means into 54 clusters
    from movement_lab import kmeans
    lab, C = kmeans(Z, 54, 0, starts=5, rounds=50)
    # purity of each inferred cluster w.r.t. true child
    tot = 0
    for c in range(54):
        m = lab == c
        if m.sum():
            tot += np.bincount(cid[m], minlength=len(names)).max()
    print(s, "kmeans54 purity", tot / n, "sizes", np.bincount(lab, minlength=54).min(), np.bincount(lab, minlength=54).max())
    # also: how well do true children separate in this space at all? nearest-neighbor same-child rate
    D = dist(Z, Z, False)
    np.fill_diagonal(D, np.inf)
    nn = D.argmin(1)
    print("  nn same child rate:", (cid[nn] == cid).mean())

```

```
script: scripts/step01.py
exit code: 1   time: 0.24 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_523/scripts/step01.py", line 21, in <module>
    tot += np.bincount(cid[m], minlength=len(names)).max()
                       ~~~^^^
IndexError: boolean index did not match indexed array along axis 0; size of axis is 432 but size of corresponding boolean axis is 384

```

## run_python check child identifiability from features

```python
import numpy as np
from movement_lab import load, standardize, folds, dist, kmeans

for s in ("mix", "rqa", "autocorr"):
    X, y, child = load(s)
    names = list(dict.fromkeys(child))
    cid = np.array([names.index(c) for c in child])
    te = folds(child, 1, 9)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Z, _ = standardize(X[tr], X[tr])
    n = len(tr)
    cdt = cid[tr]
    lab, C = kmeans(Z, 54, 0, starts=5, rounds=50)
    tot = 0
    for c in range(54):
        m = lab == c
        if m.sum():
            tot += np.bincount(cdt[m], minlength=len(names)).max()
    sz = np.bincount(lab, minlength=54)
    print(s, "kmeans54 purity %.3f" % (tot/n), "size min/max", sz.min(), sz.max())
    D = dist(Z, Z, False)
    np.fill_diagonal(D, np.inf)
    nn = D.argmin(1)
    print("  nn same-child rate %.3f" % (cdt[nn] == cdt).mean())
    # per-child mean spread vs between-child spread: is child identity visible?
    mu = np.stack([Z[cdt == c].mean(0) for c in range(54)])
    print("  child-mean sd across features %.2f vs overall sd %.2f" % (mu.std(0).mean(), Z.std(0).mean()))

```

```
script: scripts/step02.py
exit code: 0   time: 0.56 s
--- stdout ---
mix kmeans54 purity 0.174 size min/max 1 31
  nn same-child rate 0.070
  child-mean sd across features nan vs overall sd 1.00
rqa kmeans54 purity 0.185 size min/max 1 22
  nn same-child rate 0.029
  child-mean sd across features nan vs overall sd 1.00
autocorr kmeans54 purity 0.180 size min/max 1 19
  nn same-child rate 0.099
  child-mean sd across features nan vs overall sd 1.00

--- stderr ---
~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_523/scripts/step02.py:26: RuntimeWarning: Mean of empty slice
  mu = np.stack([Z[cdt == c].mean(0) for c in range(54)])
~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/_methods.py:134: RuntimeWarning: invalid value encountered in divide
  ret = um.true_divide(

```

## run_python local test of the per-child rank idea (proxy child inference) vs base

```python
import math, time, numpy as np
from movement_lab import load, standardize, folds, kmeans, score

def _qtab(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _qtab(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def child_rank(Z, k=54, seed=0):
    lab, _ = kmeans(np.clip(Z, -3, 3), k, seed, starts=5, rounds=50)
    out = np.empty_like(Z)
    for c in np.unique(lab):
        m = lab == c; idx = np.where(m)[0]; n = len(idx)
        tab = _qtab(n)
        for j in range(Z.shape[1]):
            col = Z[idx, j]; order = np.argsort(col, kind="stable")
            r = np.empty(n, np.int64); r[order] = np.arange(n)
            out[idx, j] = tab[r]
    return out

from movement_lab import vote_links
def cluster_proxy(Ztr, Zte, seed):
    A = child_rank(np.clip(Ztr, -3, 3))
    Qtr, Qte = qnorm(A, Zte, 2.5)
    return vote_links(Qtr, Qte, seed, maps=30, size=8, passes=100)

def cluster_base(Ztr, Zte, seed):
    Qtr, Qte = qnorm(Ztr, Zte, 2.5)
    return vote_links(Qtr, Qte, seed, maps=30, size=8, passes=100)

t = time.time()
print("base ", score(cluster_base, sets=("mix",), seeds=(1,)))
print("proxy", score(cluster_proxy, sets=("mix",), seeds=(1,)))
print("time %.1f s" % (time.time()-t))

```

```
script: scripts/step03.py
exit code: 0   time: 20.71 s
--- stdout ---
base  {'mix': 0.9884259259259259, 'mean': 0.9884259259259259}
proxy {'mix': 0.24768518518518517, 'mean': 0.24768518518518517}
time 20.6 s

```

## score per-child rank normalization (children inferred by k-means) before global qnorm+clip

```python
import math
import numpy as np
from movement_lab import vote_links, kmeans


def _qtab(N):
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
    tab = _qtab(N)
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


def _child_rank(Z, k=54, seed=0):
    """Rank-normalize each feature inside groups of rows inferred to be one child."""
    lab, _ = kmeans(np.clip(Z, -3.0, 3.0), k, seed, starts=5, rounds=50)
    out = np.empty_like(Z)
    for c in np.unique(lab):
        idx = np.where(lab == c)[0]
        tab = _qtab(len(idx))
        for j in range(Z.shape[1]):
            col = Z[idx, j]
            order = np.argsort(col, kind="stable")
            r = np.empty(len(idx), dtype=np.int64)
            r[order] = np.arange(len(idx))
            out[idx, j] = tab[r]
    return out


def cluster(Ztr, Zte, seed):
    Ztr = _child_rank(np.clip(Ztr, -3.0, 3.0))
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

```
mean 0.2646, best so far 0.9009 on the same seeds: -0.6363 (standard error 0.0103; children better / worse: 0 / 54)
  rqa       0.2604  (-0.3935)
  autocorr  0.2755  (-0.6238)
  spectr    0.2315  (-0.7581)
  mix       0.2697  (-0.7188)
  tsfresh   0.2859  (-0.6875)
time 28.4 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Idea: per-child rank normalization (rank each feature within a child's 8 segments, map through an 8-point Gaussian quantile table) before the global qnorm + 2.5 clip, then the same vote_links(30 maps, size 8, passes 100).

Problem found before building: cluster(Ztr, Zte, seed) receives no child identifiers, and the scorer forbids test rows from depending on other test rows, so a child-dependent transform cannot be applied consistently at all. I checked whether child identity is recoverable from the features: nearest-neighbour same-child rate is only 3-10% (chance ~2%), and k-means into 54 groups reaches purity 0.17-0.19, i.e. task differences drown the child signal. So I built the only feasible version: infer "children" by k-means into 54 groups on clipped features, rank-normalize each feature inside each inferred group, then global qnorm + clip, then vote_links unchanged.

Scores: mean 0.2646 vs best 0.9009 (worse on all 54 children, worse on every feature set: rqa 0.260, autocorr 0.276, spectr 0.232, mix 0.270, tsfresh 0.286). Local check on mix/seed 1: 0.25 vs 0.99 for the untouched base.

Reason: the inferred groups are essentially arbitrary (purity ~0.18), so ranking within them injects noise and destroys the absolute feature levels that the map and the co-association rely on; each feature is reduced to a handful of ordinal values per group. Additionally the transform can only be applied to training rows, so train and test rows end up in different scales. The premise of the idea - that child membership is known or discoverable - does not hold in this setup, so the idea cannot work here. Not rescued with other variants.
