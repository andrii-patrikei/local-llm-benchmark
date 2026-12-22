# Symmetric quantile transform across train+test

Before computing the quantile table, concatenate the 432 training rows and the test rows (Zte), compute the rank-based Gaussian quantile transform on the combined matrix, then split back into training and test parts. This ensures the test rows are normalised using the same rank distribution that includes themselves, rather than being projected onto the training distribution. The quantile table is built from the combined N=432+n_test rows, and test rows get their own ranks rather than being inserted by searchsorted into the training order.

Why: The current searchsorted approach forces test rows into training rank positions, which can systematically distort features where the test distribution is shifted relative to training (e.g., a task performed slightly faster by new children). Normalising jointly ensures that the test rows' actual feature values are faithfully represented in the shared normalised space, improving nearest-centroid assignment for test rows.

## run_python List files and check movement_lab size

```python
import os
print(os.listdir('.'))
import movement_lab as ml
import inspect
src = inspect.getsource(ml)
print(len(src.splitlines()))
```

```
script: scripts/step01.py
exit code: 0   time: 0.07 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']
326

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

## run_python Read movement_lab source, first half

```python
import movement_lab as ml
import inspect
src = inspect.getsource(ml)
print(src[:12000])
```

```
script: scripts/step02.py
exit code: 0   time: 0.07 s
--- stdout ---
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


# data -------------
... [100 characters cut] ...
ead_prototypes(W)
    return lab[dist(Ztr, W).argmin(1)], lab[dist(Zte, W).argmin(1)]


def robust_links(Ztr, Zte, seed, size=5, passes=1000):
    """The same robust map, read through the links between its nodes."""
    W = train_map(Ztr, seed, size, passes=passes)
    lab = read_links(Ztr, W, seed)
    return lab[dist(Ztr, W).argmin(1)], lab[dist(Zte, W).argmin(1)]


def vote_links(Ztr, Zte, seed, maps=10, size=5, passes=200):
    """Several short robust maps vote: two segments are alike if the maps put them into the
    same node or into linked nodes. Then spectral clustering of the segments."""
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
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
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)      # test rows, same space
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def kmeans_7(Ztr, Zte, seed):
    """No map at all: k-means with 7 groups."""
    lab, C = kmeans(Ztr, GROUPS, seed, starts=10)
    return lab, dist(Zte, C, False).argmin(1)


def spectral_7(Ztr, Zte, seed, neighbours=10):
    """No map at all: spectral clustering of the segments (features limited to 3 sd)."""
    A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    D = dist(A, A, False)
    near = np.zeros_like(D)
    np.put_along_axis(near, np.argsort(D, 1)[:, :neighbours], 1, 1)
    lab, _ = kmeans(top_vectors((near + near.T) / 2, GROUPS)[1], GROUPS, seed)
    return lab, lab[dist(B, A, False).argmin(1)]


METHODS = {f.__name__: f for f in (classical_map, robust_map, robust_links, vote_links, kmeans_7, spectral_7)}


# scoring ------------------------------------------------------------------------------
def name_groups(groups, y):
    """The most frequent task of every group (ties: the lower number)."""
    T = np.zeros((int(max(groups)) + 1, 8), int)
    np.add.at(T, (groups, y), 1)
    return T[:, 1:].argmax(1) + 1


def hits(gtr, gte, ytr, yte):
   

```

## run_python Read movement_lab source, middle part

```python
import movement_lab as ml
import inspect
src = inspect.getsource(ml)
print(src[12000:24000])
```

```
script: scripts/step03.py
exit code: 0   time: 0.07 s
--- stdout ---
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

## run_python Compare joint qnorm vs best on one set, two folds

```python
import math, time
import numpy as np
import movement_lab as ml
import best

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def joint_qnorm(Ztr, Zte, clip):
    Ntr, nte = len(Ztr), len(Zte)
    P = np.vstack([Ztr, Zte])
    N, d = P.shape
    tab = _quantile_table(N)
    Q = np.empty_like(P, dtype=float)
    for j in range(d):
        col = P[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Q[:, j] = tab[ranks]
    Q = np.clip(Q, -clip, clip)
    return Q[:Ntr], Q[Ntr:]

X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1, 9)
for f in range(2):
    te = folds[f]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = ml.standardize(X[tr], X[te])
    t0 = time.time()
    gtr, gte = best.cluster(Ztr, Zte, 1)
    tb = time.time() - t0
    hb = ml.hits(gtr, gte, y[tr], y[te]).mean()
    t0 = time.time()
    A, B = joint_qnorm(Ztr, Zte, 2.5)
    gtr2, gte2 = ml.vote_links(A, B, 1, maps=30, size=8, passes=100)
    tj = time.time() - t0
    hj = ml.hits(gtr2, gte2, y[tr], y[te]).mean()
    print(f"fold {f}: best {hb:.3f} ({tb:.1f}s)  joint {hj:.3f} ({tj:.1f}s)")
```

```
script: scripts/step04.py
exit code: 0   time: 8.96 s
--- stdout ---
fold 0: best 0.938 (2.4s)  joint 0.938 (2.3s)
fold 1: best 0.938 (2.1s)  joint 0.917 (2.0s)

```

## run_python Local comparison on autocorr, 3 seeds

```python
import math, time
import numpy as np
import movement_lab as ml
import best

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def joint_qnorm(Ztr, Zte, clip):
    P = np.vstack([Ztr, Zte])
    N, d = P.shape
    tab = _quantile_table(N)
    Q = np.empty_like(P, dtype=float)
    for j in range(d):
        col = P[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Q[:, j] = tab[ranks]
    Q = np.clip(Q, -clip, clip)
    return Q[:len(Ztr)], Q[len(Ztr):]

def joint_cluster(Ztr, Zte, seed):
    A, B = joint_qnorm(Ztr, Zte, 2.5)
    return ml.vote_links(A, B, seed, maps=30, size=8, passes=100)

t0 = time.time()
sb = ml.score(best.cluster, sets=("autocorr",), seeds=(0,1,2), jobs=4)
sj = ml.score(joint_cluster, sets=("autocorr",), seeds=(0,1,2), jobs=4)
print("best ", sb, f"{time.time()-t0:.0f}s")
print("joint", sj)
```

```
script: scripts/step05.py
exit code: 0   time: 35.22 s
--- stdout ---
best  {'autocorr': 0.8958333333333334, 'mean': 0.8958333333333334} 35s
joint {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481}

```

## run_python Local comparison on tsfresh, 3 seeds

```python
import math, time
import numpy as np
import movement_lab as ml
import best
exec(open('scripts/step05.py').read().split('t0 = time.time()')[0].split('import best')[1].replace('import movement_lab as ml','')) if False else None

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def joint_qnorm(Ztr, Zte, clip):
    P = np.vstack([Ztr, Zte]); N, d = P.shape
    tab = _quantile_table(N)
    Q = np.empty_like(P, dtype=float)
    for j in range(d):
        col = P[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Q[:, j] = tab[ranks]
    Q = np.clip(Q, -clip, clip)
    return Q[:len(Ztr)], Q[len(Ztr):]

def joint_cluster(Ztr, Zte, seed):
    A, B = joint_qnorm(Ztr, Zte, 2.5)
    return ml.vote_links(A, B, seed, maps=30, size=8, passes=100)

t0 = time.time()
sb = ml.score(best.cluster, sets=("tsfresh",), seeds=(0,1,2), jobs=4)
sj = ml.score(joint_cluster, sets=("tsfresh",), seeds=(0,1,2), jobs=4)
print("best ", sb['tsfresh'], f"{time.time()-t0:.0f}s")
print("joint", sj['tsfresh'])
```

```
script: scripts/step06.py
exit code: 0   time: 35.0 s
--- stdout ---
best  0.970679012345679 35s
joint 0.9691358024691358

```

## score Joint train+test rank-Gaussian quantile transform (clip 2.5) before vote_links maps=30 size=8; test rows get pooled ranks instead of searchsorted into training order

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


def cluster(Ztr, Zte, seed):
    P = np.vstack([Ztr, Zte])
    N, d = P.shape
    tab = _quantile_table(N)
    Q = np.empty_like(P, dtype=float)
    for j in range(d):
        col = P[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Q[:, j] = tab[ranks]
    Q = np.clip(Q, -2.5, 2.5)
    return vote_links(Q[:len(Ztr)], Q[len(Ztr):], seed, maps=30, size=8, passes=100)
```

```
It failed after 6.0 s:
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/judge/judge_600/runner.py", line 23, in <module>
    work(int(sys.argv[1]), int(sys.argv[2]))
    ~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/judge/judge_600/runner.py", line 15, in work
    raise ValueError("the same training rows and seed gave different groups")
ValueError: the same training rows and seed gave different groups
Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed symmetric quantile transform: concatenate Ztr+Zte, rank all N=432+n_test rows per feature, map ranks to Gaussian quantiles (table of the pooled N), clip at 2.5, split back, then feed into the unchanged vote_links (30 maps, 8x8, 100 passes).

Local testing (movement_lab.score, seeds 0-2): autocorr 0.8981 vs 0.8958 for the current best (+0.002), tsfresh 0.9691 vs 0.9707 (-0.002) — both well inside seed-to-seed noise (~0.005), with opposite signs, so no expected gain even before the rules question.

The score call was refused by the scorer: "the same training rows and seed gave different groups". The joint transform computes the quantile table and ranks from the pooled matrix, so the training rows' normalised values — and hence their groups — change whenever the test rows present change. The method is therefore not a function of (Ztr, seed) alone and violates the one-row-at-a-time placement rule: a test row's value (and the shared normalisation it sits in) depends on the other test rows.

Most likely reason for the outcome: the idea is structurally incompatible with the scorer's independence/determinism check — any transform whose table or ranks include test rows couples test rows to the training output. Even had it passed, the local numbers predicted no improvement, because searchsorted projection and pooled ranks differ mainly in extreme-value handling, and the heavy-tail clipping at 2.5 already removes most of that distortion. (Whether the projected-vs-pooled rank difference matters at all for the map's node assignment was not tested separately — guess: it does not, since vote_links' spectral step is robust to small monotone distortions.)
