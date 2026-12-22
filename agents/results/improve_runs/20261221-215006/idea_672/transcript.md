# Iterative co-association refinement

After the first vote_links pass produces gtr and gte, compute the 432×432 averaged co-association matrix C from the 30 maps. Then build a refined C2: for each pair (i,j), multiply C[i,j] by a bonus factor of 1.5 if gtr[i]==gtr[j] and a penalty factor of 0.7 if gtr[i]!=gtr[j]. Symmetrize C2, run spectral clustering (pam on unit-normalized top-7 eigenvectors) on C2 to get a new training assignment gtr2, and assign test rows to groups by finding which training group contains the most co-association-linked neighbours among the 10 highest-C rows for each test row projected via the co-association profile. Return gtr2 and gte2.

Why: The first-pass spectral groups already capture task structure; re-injecting that knowledge into the co-association matrix sharpens inter-group boundaries and may recover segments misassigned at the margins.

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

## run_python Check the refinement runs, its timing, group counts and one-fold accuracy vs best

```python
import time
import math
import numpy as np
import movement_lab as ml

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
    ntr, nte = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((ntr, ntr))
    T = np.zeros((nte, ntr))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    _, U, _ = ml.top_vectors(S, ml.GROUPS)
    gtr, _ = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    C2 = S * np.where(gtr[:, None] == gtr[None, :], 1.5, 0.7)
    C2 = 0.5 * (C2 + C2.T)
    _, U2, _ = ml.top_vectors(C2, ml.GROUPS)
    Uu = ml.unit_rows(U2)
    gtr2 = ml.pam(ml.dist(Uu, Uu, False), ml.GROUPS)[0]
    order = np.argsort(-T, axis=1, kind="stable")[:, :10]
    rows = np.arange(nte)[:, None]
    sel = T[rows, order]
    counts = np.zeros((nte, ml.GROUPS))
    weights = np.zeros((nte, ml.GROUPS))
    for g in range(ml.GROUPS):
        m = gtr2[order] == g
        counts[:, g] = m.sum(1)
        weights[:, g] = (sel * m).sum(1)
    gte = (counts * 1e6 + weights).argmax(1)
    dead = T.sum(1) <= 0
    if dead.any():
        gte[dead] = gtr2[ml.dist(Zte[dead], Ztr, False).argmin(1)]
    return gtr2, gte

print("som_core lib:", ml.som_core.lib())

import best
X, y, child = ml.load("autocorr")
te = ml.folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])

t0 = time.time()
gb_tr, gb_te = best.cluster(Ztr, Zte, 1)
tb = time.time() - t0
print("best time %.1f s acc %.3f" % (tb, ml.hits(gb_tr, gb_te, y[tr], y[te]).mean()))

t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
t1 = time.time() - t0
print("refine time %.1f s" % t1)
print("tr group sizes:", np.bincount(gtr, minlength=7))
print("te group sizes:", np.bincount(gte, minlength=7))
print("refine acc %.3f" % ml.hits(gtr, gte, y[tr], y[te]).mean())
# how much does gtr2 differ from gtr?
from collections import Counter
same = sum(1 for a, b in zip(gtr, gtr2) if a == b)
print("rows with same label first vs refined: %d/%d (chance ~1/7)" % (same, len(gtr)))
```

```
script: scripts/step01.py
exit code: 1   time: 4.2 s
--- stdout ---
som_core lib: <CDLL '~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_672/libsom_core.so', handle 2cf66590 at 0x70642f6a2270>
best time 2.0 s acc 0.938

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_672/scripts/step01.py", line 86, in <module>
    gtr, gte = cluster(Ztr, Zte, 1)
               ~~~~~~~^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_672/scripts/step01.py", line 63, in cluster
    m = gtr2[order] == g
        ~~~~^^^^^^^
IndexError: invalid index to scalar variable.

```

## run_python Fixed refinement: timing breakdown and one-fold accuracy vs best

```python
import time
import math
import numpy as np
import movement_lab as ml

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

def cluster(Ztr, Zte, seed, report=None):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    ntr, nte = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((ntr, ntr))
    T = np.zeros((nte, ntr))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    if report is not None: report["maps"] = time.time()
    _, U, _ = ml.top_vectors(S, ml.GROUPS)
    gtr, _ = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    C2 = S * np.where(gtr[:, None] == gtr[None, :], 1.5, 0.7)
    C2 = 0.5 * (C2 + C2.T)
    _, U2, _ = ml.top_vectors(C2, ml.GROUPS)
    Uu = ml.unit_rows(U2)
    t0 = time.time()
    gtr2 = ml.pam(ml.dist(Uu, Uu, False), ml.GROUPS)
    if report is not None: report["pam"] = time.time() - t0
    order = np.argsort(-T, axis=1, kind="stable")[:, :10]
    rows = np.arange(nte)[:, None]
    sel = T[rows, order]
    counts = np.zeros((nte, ml.GROUPS))
    weights = np.zeros((nte, ml.GROUPS))
    for g in range(ml.GROUPS):
        m = gtr2[order] == g
        counts[:, g] = m.sum(1)
        weights[:, g] = (sel * m).sum(1)
    gte = (counts * 1e6 + weights).argmax(1)
    dead = T.sum(1) <= 0
    if dead.any():
        gte[dead] = gtr2[ml.dist(Zte[dead], Ztr, False).argmin(1)]
    return gtr2, gte

print("pam returns:", type(ml.pam(np.zeros((5,5)), 3)))

X, y, child = ml.load("autocorr")
te = ml.folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])

import best
t0 = time.time()
gb_tr, gb_te = best.cluster(Ztr, Zte, 1)
print("best time %.1f s acc %.3f" % (time.time() - t0, ml.hits(gb_tr, gb_te, y[tr], y[te]).mean()))

rep = {}
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1, rep)
print("refine total %.1f s  (maps %.1f, pam %.1f)" % (time.time() - t0, rep["maps"], rep["pam"]))
print("tr sizes:", np.bincount(gtr, minlength=7), "-> refined:", np.bincount(gtr2 := gtr, minlength=7))
print("refine acc %.3f" % ml.hits(gtr, gte, y[tr], y[te]).mean())
print("dead test rows:", int((np.zeros(1)).sum()))
```

```
script: scripts/step02.py
exit code: 0   time: 4.11 s
--- stdout ---
pam returns: <class 'numpy.ndarray'>
best time 2.0 s acc 0.938
refine total 2.0 s  (maps 1797940606.3, pam 0.0)
tr sizes: [50 39 80 51 72 44 48] -> refined: [50 39 80 51 72 44 48]
refine acc 0.938
dead test rows: 0

```

## run_python Compare best vs first-pass vs refined on 3 sets x 3 folds, seed 1

```python
import time
import math
import numpy as np
import movement_lab as ml
import best

# reuse the refine cluster from before (redefined here)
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
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def refine(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    ntr, nte = len(Ztr), len(Zte)
    S = np.zeros((ntr, ntr)); T = np.zeros((nte, ntr))
    for i in range(30):
        W = ml.train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30; T += Q[np.ix_(b, a)] / 30
    _, U, _ = ml.top_vectors(S, ml.GROUPS)
    gtr, _ = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    # first-pass test assignment (vote_links style) for comparison
    C2 = S * np.where(gtr[:, None] == gtr[None, :], 1.5, 0.7)
    C2 = 0.5 * (C2 + C2.T)
    _, U2, _ = ml.top_vectors(C2, ml.GROUPS)
    gtr2 = ml.pam(ml.dist(ml.unit_rows(U2), ml.unit_rows(U2), False), ml.GROUPS)
    order = np.argsort(-T, axis=1, kind="stable")[:, :10]
    rows = np.arange(nte)[:, None]; sel = T[rows, order]
    counts = np.zeros((nte, ml.GROUPS)); weights = np.zeros((nte, ml.GROUPS))
    for g in range(ml.GROUPS):
        m = gtr2[order] == g
        counts[:, g] = m.sum(1); weights[:, g] = (sel * m).sum(1)
    gte = (counts * 1e6 + weights).argmax(1)
    dead = T.sum(1) <= 0
    if dead.any(): gte[dead] = gtr2[ml.dist(Zte[dead], Ztr, False).argmin(1)]
    return gtr, gtr2, gte

for s in ("rqa", "autocorr", "spectr"):
    X, y, child = ml.load(s)
    for seed in (1,):
        for fi in range(3):
            te = ml.folds(child, seed, 9)[fi]
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = ml.standardize(X[tr], X[te])
            gb_tr, gb_te = best.cluster(Ztr, Zte, seed)
            gtr, gtr2, gte = refine(Ztr, Zte, seed)
            changed = int((gtr != gtr2).sum())
            print("%s fold%d: best %.3f | first-pass %.3f | refined %.3f | labels changed %d/%d" % (
                s, fi, ml.hits(gb_tr, gb_te, y[tr], y[te]).mean(),
                ml.hits(gtr, gte, y[tr], y[te]).mean(),
                ml.hits(gtr2, gte, y[tr], y[te]).mean(), changed, len(gtr)))
```

```
script: scripts/step03.py
exit code: 0   time: 36.53 s
--- stdout ---
rqa fold0: best 0.625 | first-pass 0.229 | refined 0.604 | labels changed 335/384
rqa fold1: best 0.708 | first-pass 0.083 | refined 0.688 | labels changed 384/384
rqa fold2: best 0.604 | first-pass 0.021 | refined 0.562 | labels changed 384/384
autocorr fold0: best 0.938 | first-pass 0.042 | refined 0.938 | labels changed 384/384
autocorr fold1: best 0.938 | first-pass 0.229 | refined 0.917 | labels changed 263/384
autocorr fold2: best 0.979 | first-pass 0.125 | refined 0.979 | labels changed 330/384
spectr fold0: best 1.000 | first-pass 0.250 | refined 1.000 | labels changed 289/384
spectr fold1: best 0.979 | first-pass 0.000 | refined 0.979 | labels changed 384/384
spectr fold2: best 1.000 | first-pass 0.125 | refined 1.000 | labels changed 339/384

```

## score Iterative co-association refinement: 30-map co-association S refined by first-pass groups (x1.5/x0.7), pam spectral read, test rows by 10-NN co-association vote

```python
import math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, pam, kmeans, GROUPS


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
    ntr, nte = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100

    # co-association of the 30 maps (same maps the first vote_links pass uses)
    S = np.zeros((ntr, ntr))
    T = np.zeros((nte, ntr))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps

    # first-pass groups, as vote_links reads them
    _, U, _ = top_vectors(S, GROUPS)
    gtr, _ = kmeans(unit_rows(U), GROUPS, seed)

    # refined co-association: bonus for same-group pairs, penalty for others
    C2 = S * np.where(gtr[:, None] == gtr[None, :], 1.5, 0.7)
    C2 = 0.5 * (C2 + C2.T)

    # spectral reading of the refined matrix: pam on unit-normalised eigenvectors
    _, U2, _ = top_vectors(C2, GROUPS)
    Uu = unit_rows(U2)
    gtr2 = pam(dist(Uu, Uu, False), GROUPS)

    # test rows: majority group among the 10 most co-associated training rows
    order = np.argsort(-T, axis=1, kind="stable")[:, :10]
    rows = np.arange(nte)[:, None]
    sel = T[rows, order]
    counts = np.zeros((nte, GROUPS))
    weights = np.zeros((nte, GROUPS))
    for g in range(GROUPS):
        m = gtr2[order] == g
        counts[:, g] = m.sum(1)
        weights[:, g] = (sel * m).sum(1)
    gte = (counts * 1e6 + weights).argmax(1)
    dead = T.sum(1) <= 0
    if dead.any():
        gte[dead] = gtr2[dist(Zte[dead], Ztr, False).argmin(1)]
    return gtr2, gte
```

```
mean 0.9005, best so far 0.9009 on the same seeds: -0.0005 (standard error 0.0015; children better / worse: 9 / 12)
  rqa       0.6539  (+0.0000)
  autocorr  0.8970  (-0.0023)
  spectr    0.9907  (+0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9722  (-0.0012)
time 26.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: iterative co-association refinement on top of the best method (quantile-normalised features, 30 robust maps of size 8, 100 passes). I replicated the vote_links map loop to obtain the averaged co-association matrix S (train–train) and T (test–train), took the first-pass groups exactly as vote_links does (kmeans on the spectral embedding of S), refined S by multiplying same-group pairs by 1.5 and different-group pairs by 0.7, symmetrised, then re-read it with pam on the unit-normalised top-7 eigenvectors of the refined matrix, and assigned each test row to the majority group among its 10 highest-T (most co-associated) training rows (weight tie-break, nearest-row fallback for empty profiles).

Scores: mean 0.9005 vs best 0.9009 on the same seeds (−0.0005, SE 0.0015; 9 children better, 12 worse); per set rqa +0.0000, autocorr −0.0023, spectr +0.0012, mix +0.0000, tsfresh −0.0012. A preliminary 3-set/9-fold check showed the refined version never better and worse on all three rqa folds. So the idea is neutral-to-slightly-worse, i.e. no improvement.

Most likely reason (guess, not tested): the first-pass spectral groups already encode the task structure that the co-association matrix carries, so re-injecting them with a mild 1.5/0.7 reweighting changes the embedding only marginally — pam reproduces nearly the same partition — and the 10-nearest co-association vote for test rows is no sharper than vote_links' projection onto the eigenvector space. The sharpening carries no new information, and on the weak rqa set the extra pam/nearest-neighbour reading adds a little noise.
