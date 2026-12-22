# Row-normalize then symmetrize C before spectral

After averaging the 30 co-association matrices into C (432x432), first row-normalize: set C[i,:] = C[i,:] / sum(C[i,:]) for each row. Then symmetrize: S = 0.5*(C + C.T). Pass S to top_vectors with k=7, then unit_rows and kmeans_7 as usual for both training and test assignment.

Why: Row-normalization removes the effect of varying row masses (some segments link to many nodes, others to few), so each row contributes equally to the spectral embedding. Symmetrization then ensures the eigenvectors capture bidirectional similarity rather than being biased by asymmetric row norms. The combination should make the 7 eigenvectors more cleanly aligned with the 7 task clusters.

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

## run_python check runtime, group count, and that the modified spectral step runs

```python
import time, numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, score
import math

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

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, M = len(Ztr), len(Zte)
    S = np.zeros((N, N)); T = np.zeros((M, N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # the idea: row-normalize, symmetrize, spectral
    P = S / np.maximum(S.sum(1, keepdims=True), 1e-12)
    P = 0.5 * (P + P.T)
    w, U, dd = top_vectors(P, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    Pt = T / np.maximum(T.sum(1, keepdims=True), 1e-12)
    V = unit_rows(Pt / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load = __import__('movement_lab').load("autocorr")
from movement_lab import standardize, folds
tr = np.setdiff1d(np.arange(len(y)), folds(child, 1)[0])
t0 = time.time()
gtr, gte = cluster(*standardize(X[tr], X[~np.isin(np.arange(len(y)), tr)]), 1)
print("time", time.time() - t0, "groups", len(set(gtr)), len(set(gte)))
```

```
script: scripts/step01.py
exit code: 0   time: 2.05 s
--- stdout ---
time 1.9651358127593994 groups 7 7

```

## run_python compare new spectral step vs baseline on autocorr, 5 seeds x folds

```python
import numpy as np, math, time
import movement_lab as ml
from movement_lab import vote_links, score

exec(open('scripts/step01.py').read().split('X, y, child')[0])  # reuse defs

X, y, child = ml.load("autocorr")
acc_new, acc_old = [], []
for seed in (1, 2, 3, 4, 5):
    for te in ml.folds(child, seed):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        g1 = cluster(Ztr, Zte, seed)
        g2 = vote_links(*_qnorm(Ztr, Zte, 2.5), seed, maps=30, size=8, passes=100)
        acc_new.append(ml.hits(*g1, y[tr], y[te]).mean())
        acc_old.append(ml.hits(*g2, y[tr], y[te]).mean())
print("new mean", np.mean(acc_new), "old mean", np.mean(acc_old))
```

```
script: scripts/step02.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python one-set comparison, 2 seeds x 9 folds, new vs baseline

```python
import numpy as np
import movement_lab as ml
from movement_lab import vote_links

exec(open('scripts/step01.py').read().split('X, y, child')[0])

X, y, child = ml.load("autocorr")
acc_new, acc_old = [], []
for seed in (1, 2):
    for te in ml.folds(child, seed):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        g1 = cluster(Ztr, Zte, seed)
        g2 = vote_links(*_qnorm(Ztr, Zte, 2.5), seed, maps=30, size=8, passes=100)
        acc_new.append(ml.hits(*g1, y[tr], y[te]).mean())
        acc_old.append(ml.hits(*g2, y[tr], y[te]).mean())
print("new", np.mean(acc_new), "old", np.mean(acc_old), "n", len(acc_new))
```

```
script: scripts/step03.py
exit code: 0   time: 70.44 s
--- stdout ---
new 0.8923611111111112 old 0.8969907407407407 n 18

```

## score row-normalize C, symmetrize, then top_vectors/kmeans (the idea)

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


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes = 30, 8, 100
    N, M = len(Ztr), len(Zte)
    S = np.zeros((N, N))
    T = np.zeros((M, N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # row-normalize, then symmetrize, then spectral
    P = S / np.maximum(S.sum(1, keepdims=True), 1e-12)
    P = 0.5 * (P + P.T)
    w, U, dd = top_vectors(P, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    Pt = T / np.maximum(T.sum(1, keepdims=True), 1e-12)
    V = unit_rows(Pt / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8977, best so far 0.9009 on the same seeds: -0.0032 (standard error 0.0014; children better / worse: 7 / 18)
  rqa       0.6435  (-0.0104)
  autocorr  0.8935  (-0.0058)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9745  (+0.0012)
time 26.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed change on top of the current best (qnorm + 30 vote_links maps, size 8, passes 100): after averaging the co-association matrices into C, row-normalized each row (C[i,:]/=sum), symmetrized S=0.5*(C+C.T), then top_vectors(k=7) -> unit_rows -> kmeans_7, with the test rows projected the same way (row-normalized T, divided by the row-sum sqrt, times U/w). It ran fast (≈2 s per fold) and gave 7 groups. Scorer verdict on 5 seeds: mean 0.8977 vs best 0.9009, i.e. -0.0032 (SE 0.0014, 7/18 children better/worse); worse on rqa (-0.0104) and autocorr (-0.0058), flat on spectr/mix/tsfresh. So the idea is slightly worse, not better. Most likely reason (guess): top_vectors already normalizes the similarity by sqrt(row sums) before taking eigenvectors, so dividing by row sums first double-normalizes and distorts the spectrum; the row-mass effect it was meant to remove is already handled by the sqrt normalization, and the extra row-stochastic step biases the embedding toward high-degree rows' neighborhoods, hurting the weak rqa/autocorr sets most. Did not pursue variants since the idea as specified degrades the result.
