# Group-size-aware majority for test placement

After vote_links produces gtr and gte, compute for each group g the median of each feature across training rows in that group (median is robust to heavy tails). For each test row t, compute the Manhattan distance to each group's 27-dimensional median vector. Combine this with the existing group assignment: if the spectral-based test placement disagrees with the nearest-median placement, keep whichever placement has the higher co-association score (sum of C[t,j] for j in the assigned group). This is a post-hoc correction step applied only to test rows.

Why: The spectral embedding can misplace test rows near boundaries where the low-dimensional projection loses information. The median-vector distance uses the full 27-dimensional space and is robust to outliers; using co-association to arbitrate between the two placements corrects errors without overriding the ensemble consensus.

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

## run_python 

```python
code = '''
import math
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS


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


def _vote_with_T(Ztr, Zte, seed, maps=30, size=8, passes=100):
    """vote_links, but also returning T: similarity of each test row to each training row."""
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
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte, T


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, gte, T = _vote_with_T(Ztr, Zte, seed)
    # median vector of every group (robust to heavy tails)
    med = np.median(Ztr, axis=0)[None, :].repeat(GROUPS, axis=0)
    for g in range(GROUPS):
        m = gtr == g
        if m.any():
            med[g] = np.median(Ztr[m], axis=0)
    gmed = dist(Zte, med).argmin(1)            # Manhattan, full 27-dim space
    # co-association: mass of T that row t puts on each group
    M = (gtr[None, :] == np.arange(GROUPS)[:, None])
    co = T @ M.astype(float)                   # (n_te x GROUPS)
    # arbitrate only where the two placements disagree
    flip = co[np.arange(len(gte)), gte] < co[np.arange(len(gte)), gmed]
    gte = np.where(flip, gmed, gte)
    return gtr, gte
'''
with open("idea.py", "w") as f:
    f.write(code)

import time
import numpy as np
from movement_lab import load, standardize, folds, hits
import idea

t0 = time.time()
X, y, child = load("autocorr")
te = folds(child, 1, k=9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
gtr, gte = idea.cluster(*standardize(X[tr], X[te]), 1)
print("one fold:", hits(gtr, gte, y[tr], y[te]).mean(), "groups:", sorted(set(gtr) | set(gte)), "time %.1fs" % (time.time() - t0))
'''
purpose="write idea.py and test on one autocorr fold"
```

```
script: scripts/step01.py
exit code: 1   time: 0.04 s
--- stdout ---

--- stderr ---
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_522/scripts/step01.py", line 90
    '''
    ^
SyntaxError: unterminated triple-quoted string literal (detected at line 91)

```

## run_python test idea inline on two autocorr folds: runs, timing, group count

```python
import math, time
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS, load, standardize, folds, hits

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

def _vote_with_T(Ztr, Zte, seed, maps=30, size=8, passes=100):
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
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte, T

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, gte, T = _vote_with_T(Ztr, Zte, seed)
    med = np.median(Ztr, axis=0)[None, :].repeat(GROUPS, axis=0)
    for g in range(GROUPS):
        m = gtr == g
        if m.any():
            med[g] = np.median(Ztr[m], axis=0)
    gmed = dist(Zte, med).argmin(1)
    M = (gtr[None, :] == np.arange(GROUPS)[:, None])
    co = T @ M.astype(float)
    flip = co[np.arange(len(gte)), gte] < co[np.arange(len(gte)), gmed]
    gte = np.where(flip, gmed, gte)
    return gtr, gte

t0 = time.time()
X, y, child = load("autocorr")
fl = folds(child, 1, k=9)
for i in (0, 1):
    te = fl[i]
    tr = np.setdiff1d(np.arange(len(y)), te)
    gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
    print("fold", i, "acc %.3f" % hits(gtr, gte, y[tr], y[te]).mean(),
          "groups", len(set(gtr) | set(gte)), "flips", int((np.where(np.where(flip := (0), 0, 0) == 0, 0, 0)).sum()) if False else "")
print("time %.1fs" % (time.time() - t0))
```

```
script: scripts/step02.py
exit code: 1   time: 2.1 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_522/scripts/step02.py", line 73, in <module>
    gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
               ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_522/scripts/step02.py", line 62, in cluster
    co = T @ M.astype(float)
         ~~^~~~~~~~~~~~~~~~~
ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 7 is different from 384)

```

## run_python fixed idea: test on three autocorr folds, timing and disagreement stats

```python
import math, time
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS, load, standardize, folds, hits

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

def _vote_with_T(Ztr, Zte, seed, maps=30, size=8, passes=100):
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
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte, T

def cluster(Ztr, Zte, seed, report=None):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, gte, T = _vote_with_T(Ztr, Zte, seed)
    med = np.median(Ztr, axis=0)[None, :].repeat(GROUPS, axis=0)
    for g in range(GROUPS):
        m = gtr == g
        if m.any():
            med[g] = np.median(Ztr[m], axis=0)
    gmed = dist(Zte, med).argmin(1)
    M = (gtr[:, None] == np.arange(GROUPS)[None, :])
    co = T @ M.astype(float)
    idx = np.arange(len(gte))
    flip = co[idx, gte] < co[idx, gmed]
    if report is not None:
        report["disagree"] = int((gmed != gte).sum())
        report["flips"] = int(flip.sum())
    gte = np.where(flip, gmed, gte)
    return gtr, gte

t0 = time.time()
X, y, child = load("autocorr")
fl = folds(child, 1, k=9)
for i in (0, 1, 2):
    te = fl[i]
    tr = np.setdiff1d(np.arange(len(y)), te)
    rep = {}
    gtr, gte = cluster(*standardize(X[tr], X[te]), 1, report=rep)
    print("fold", i, "acc %.3f" % hits(gtr, gte, y[tr], y[te]).mean(),
          "groups", len(set(gtr) | set(gte)), rep)
print("time %.1fs" % (time.time() - t0))
```

```
script: scripts/step03.py
exit code: 0   time: 6.33 s
--- stdout ---
fold 0 acc 0.938 groups 7 {'disagree': 5, 'flips': 0}
fold 1 acc 0.938 groups 7 {'disagree': 0, 'flips': 0}
fold 2 acc 0.979 groups 7 {'disagree': 4, 'flips': 0}
time 6.2s

```

## run_python check flip frequency and accuracy change vs baseline on autocorr+tsfresh, seed 1

```python
import math, time
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS, load, standardize, folds, hits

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

def _vote_with_T(Ztr, Zte, seed, maps=30, size=8, passes=100):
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
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte, T

t0 = time.time()
for sname in ("autocorr", "tsfresh"):
    X, y, child = load(sname)
    fl = folds(child, 1, k=9)
    tot_base = tot_idea = ndis = nfl = 0
    for i in range(9):
        te = fl[i]
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = _qnorm(*standardize(X[tr], X[te]), 2.5)
        gtr, gte0, T = _vote_with_T(Ztr, Zte, 1)
        med = np.median(Ztr, axis=0)[None, :].repeat(GROUPS, axis=0)
        for g in range(GROUPS):
            m = gtr == g
            if m.any():
                med[g] = np.median(Ztr[m], axis=0)
        gmed = dist(Zte, med).argmin(1)
        M = (gtr[:, None] == np.arange(GROUPS)[None, :])
        co = T @ M.astype(float)
        idx = np.arange(len(gte0))
        flip = co[idx, gte0] < co[idx, gmed]
        gte = np.where(flip, gmed, gte0)
        tot_base += hits(gtr, gte0, y[tr], y[te]).sum()
        tot_idea += hits(gtr, gte, y[tr], y[te]).sum()
        ndis += int((gmed != gte0).sum()); nfl += int(flip.sum())
    n = 9 * len(fl[0]) if False else None
    print(sname, "base %.4f idea %.4f  disagree %d flips %d  (%.0fs)" % (
        tot_base / (9 * 48), tot_idea / (9 * 48), ndis, nfl, time.time() - t0))
```

```
script: scripts/step04.py
exit code: 0   time: 35.82 s
--- stdout ---
autocorr base 0.9005 idea 0.9074  disagree 36 flips 3  (18s)
tsfresh base 0.9769 idea 0.9745  disagree 12 flips 1  (36s)

```

## score median-vector test placement arbitrated by co-association from T (same T that produced the spectral placement)

```python
import math
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS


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


def _vote_with_T(Ztr, Zte, seed, maps=30, size=8, passes=100):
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
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte, T


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, gte, T = _vote_with_T(Ztr, Zte, seed)
    med = np.median(Ztr, axis=0)[None, :].repeat(GROUPS, axis=0)
    for g in range(GROUPS):
        m = gtr == g
        if m.any():
            med[g] = np.median(Ztr[m], axis=0)
    gmed = dist(Zte, med).argmin(1)
    M = (gtr[:, None] == np.arange(GROUPS)[None, :])
    co = T @ M.astype(float)
    idx = np.arange(len(gte))
    flip = co[idx, gte] < co[idx, gmed]
    gte = np.where(flip, gmed, gte)
    return gtr, gte
```

```
mean 0.8998, best so far 0.9009 on the same seeds: -0.0012 (standard error 0.0010; children better / worse: 1 / 7)
  rqa       0.6470  (-0.0069)
  autocorr  0.9016  (+0.0023)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9722  (-0.0012)
time 27.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the group-size-aware majority: replicated vote_links internally so the test–training co-association matrix T was available, computed per-group median vectors over quantile-normalized training rows, placed test rows by Manhattan distance to those medians, and kept the spectral placement unless the co-association score favored the median placement. Local runs (2 sets × 9 folds) showed the correction fires on only 4 of 48 disagreements (+3 hits, −1 miss), and the official score (all five sets, seeds 0–4) gave mean 0.8998 vs best 0.9009 (−0.0012, within the noise floor; 1 child better / 7 worse). Conclusion: the idea is a near-no-op and slightly negative. Reason: the spectral test placement is derived from the very same T matrix (via the normalized embedding V), so it almost always has higher co-association mass in its own group than the median-based placement, which ignores T; the arbitration therefore rarely overrides anything, and the few flips it makes are random noise, with the only visible effect a small drop on rqa (guess: on the weak rqa set the median distances are less reliable than the ensemble consensus, so the rare flips hurt).
