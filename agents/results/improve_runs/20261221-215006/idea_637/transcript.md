# Iterative self-training with pseudo-labels

After vote_links produces gtr and gte, compute centroids for each group from quantile-normalized training features. For each test row, compute its distance to all 7 centroids using Manhattan distance. Assign the test row to the nearest centroid. Then recompute centroids including the reassigned test rows (weighted by a factor of 0.5 relative to training rows) and repeat the assignment. Run 3 iterations.

Why: Iterative refinement allows the centroids to adapt to the distribution of test rows, potentially correcting initial misassignments that arise from the spectral embedding's boundary effects. Including test rows at reduced weight shifts centroids toward the true test distribution.

## run_python List working folder and check movement_lab size

```python
import os
print(os.listdir('.'))
print(len(open('movement_lab.py').read()))
```

```
script: scripts/step01.py
exit code: 0   time: 0.03 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']
13929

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

## run_python Compare base vs centroid-refinement on two feature sets, seed 1

```python
import math, time
import numpy as np
from movement_lab import score, vote_links, load, standardize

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

def _refine(gtr, gte, Ztr, Zte, iters=3, w=0.5):
    ids = np.arange(7)
    C = np.empty((7, Ztr.shape[1]))
    all_mean = Ztr.mean(0)
    for j in ids:
        m = gtr == j
        C[j] = Ztr[m].mean(0) if m.any() else all_mean
    for it in range(iters):
        D = np.abs(Zte[:, None, :] - C[None]).sum(2)
        gte = D.argmin(1)
        num = Ztr.sum(0)
        den = float(len(Ztr))
        for j in ids:
            m = gte == j
            if m.any():
                num = num + w * Zte[m].sum(0)
                den += w * int(m.sum())
        C = num / den
    return gte

def cluster_best(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def cluster_new(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    gte = _refine(gtr, gte, Ztr, Zte)
    return gtr, gte

t0=time.time()
print("best :", score(cluster_best, sets=("rqa","autocorr"), seeds=(1,)))
print("new  :", score(cluster_new, sets=("rqa","autocorr"), seeds=(1,)))
print("time %.1f s" % (time.time()-t0))
```

```
script: scripts/step02.py
exit code: 0   time: 36.09 s
--- stdout ---
best : {'rqa': 0.6597222222222222, 'autocorr': 0.9004629629629629, 'mean': 0.7800925925925926}
new  : {'rqa': 0.125, 'autocorr': 0.125, 'mean': 0.125}
time 36.0 s

```

## run_python Diagnose why nearest-centroid refinement collapses to 0.125

```python
import math, numpy as np
from movement_lab import vote_links, load, standardize
exec(open('scripts/step02.py').read().split('def cluster_best')[0].split('import math')[1].replace('time', '')) if False else None

# re-define helpers inline
def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

X, y, child = load("rqa")
from movement_lab import folds
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = _qnorm(*standardize(X[tr], X[te]), 2.5)
gtr, gte0 = vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100)
print("gte0 counts:", np.bincount(gte0, minlength=7))
print("gtr counts :", np.bincount(gtr, minlength=7))

# centroids from training
C = np.stack([Ztr[gtr==j].mean(0) if (gtr==j).any() else Ztr.mean(0) for j in range(7)])
D = np.abs(Zte[:,None,:]-C[None]).sum(2)
g1 = D.argmin(1)
print("after 1 assignment:", np.bincount(g1, minlength=7))
# with test rows at 0.5
num = Ztr.sum(0); den = float(len(Ztr))
for j in range(7):
    m = g1==j
    if m.any(): num = num + 0.5*Zte[m].sum(0); den += 0.5*int(m.sum())
C2 = num/den
D2 = np.abs(Zte[:,None,:]-C2[None]).sum(2)
g2 = D2.argmin(1)
print("after 2:", np.bincount(g2, minlength=7))
print("centroid spread: mean pairwise dist between C:", np.abs(C[:,None,:]-C[None]).sum(2).mean())
print("mean |Zte| per col vs centroid:", np.abs(Zte).mean(), np.abs(C).mean())
```

```
script: scripts/step03.py
exit code: 0   time: 2.2 s
--- stdout ---
gte0 counts: [ 7 13  2  7  7  3  9]
gtr counts : [49 91 51 72 37 31 53]
after 1 assignment: [ 7 11  3  6  9  3  9]
after 2: [48  0  0  0  0  0  0]
centroid spread: mean pairwise dist between C: 25.718033954642387
mean |Zte| per col vs centroid: 0.7229028122354173 0.7286823787148428

```

## run_python Debug centroid collapse after including test rows

```python
import math, numpy as np
from movement_lab import vote_links, load, standardize, folds

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

X, y, child = load("rqa")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = _qnorm(*standardize(X[tr], X[te]), 2.5)
gtr, gte0 = vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100)
C = np.stack([Ztr[gtr==j].mean(0) if (gtr==j).any() else Ztr.mean(0) for j in range(7)])
D = np.abs(Zte[:,None,:]-C[None]).sum(2)
g1 = D.argmin(1)
num = Ztr.sum(0); den = float(len(Ztr))
for j in range(7):
    m = g1==j
    if m.any(): num = num + 0.5*Zte[m].sum(0); den += 0.5*int(m.sum())
C2 = num/den
print("C[0][:5]", C[0][:5])
print("C2[0][:5]", C2[0][:5])
print("diff norm C2-C:", np.abs(C2-C).sum(1))
D2 = np.abs(Zte[:,None,:]-C2[None]).sum(2)
print("row0 dists to C2:", D2[0])
print("row0 dists to C :", D[0])
print("any nan:", np.isnan(C2).any(), np.isinf(C2).any())
print("C2 row means:", C2.mean(1))
```

```
script: scripts/step04.py
exit code: 1   time: 2.11 s
--- stdout ---
C[0][:5] [-0.51655842  0.40394239 -1.18166181 -0.95415036 -0.86922999]

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_637/scripts/step04.py", line 40, in <module>
    print("C2[0][:5]", C2[0][:5])
                       ~~~~~^^^^
IndexError: invalid index to scalar variable.

```

## run_python Re-test refinement with correct per-group centroids

```python
import math, time
import numpy as np
from movement_lab import score, vote_links

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def _refine(gtr, gte, Ztr, Zte, iters=3, w=0.5):
    N, d = Ztr.shape
    num = Ztr.sum(0).reshape(1, 1) * np.ones((7, 1))   # placeholder
    num = np.zeros((7, d)); den = np.zeros(7)
    for j in range(7):
        m = gtr == j
        if m.any():
            num[j] = Ztr[m].sum(0); den[j] = int(m.sum())
    C = np.where(den[:, None] > 0, num / np.maximum(den, 1)[:, None], Ztr.mean(0))
    for it in range(iters):
        gte = np.abs(Zte[:, None, :] - C[None]).sum(2).argmin(1)
        num2 = num.copy(); den2 = den.copy()
        for j in range(7):
            m = gte == j
            if m.any():
                num2[j] = num2[j] + w * Zte[m].sum(0); den2[j] += w * int(m.sum())
        C = np.where(den2[:, None] > 0, num2 / np.maximum(den2, 1)[:, None], Ztr.mean(0))
    return gte

def cluster_best(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def cluster_new(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    return gtr, _refine(gtr, gte, Ztr, Zte)

t0 = time.time()
print("best :", score(cluster_best, sets=("rqa","autocorr"), seeds=(1,)))
print("new  :", score(cluster_new, sets=("rqa","autocorr"), seeds=(1,)))
print("time %.1f s" % (time.time()-t0))
```

```
script: scripts/step05.py
exit code: 1   time: 35.77 s
--- stdout ---
best : {'rqa': 0.6597222222222222, 'autocorr': 0.9004629629629629, 'mean': 0.7800925925925926}

--- stderr ---
multiprocessing.pool.RemoteTraceback: 
"""
Traceback (most recent call last):
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 125, in worker
    result = (True, func(*args, **kwds))
                    ~~~~^^^^^^^^^^^^^^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 48, in mapstar
    return list(map(*args))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_637/movement_lab.py", line 326, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_637/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
                 ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/
... [198 characters cut] ...
al-llm-benchmark/agents/runs/improve/20261221-215006/idea_637/scripts/step05.py", line 29, in _refine
    num = Ztr.sum(0).reshape(1, 1) * np.ones((7, 1))   # placeholder
          ~~~~~~~~~~~~~~~~~~^^^^^^
ValueError: cannot reshape array of size 27 into shape (1,1)
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_637/scripts/step05.py", line 57, in <module>
    print("new  :", score(cluster_new, sets=("rqa","autocorr"), seeds=(1,)))
                    ~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_637/movement_lab.py", line 314, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
ValueError: cannot reshape array of size 27 into shape (1,1)

```

## run_python Re-test refinement, fixed placeholder bug

```python
import math, time
import numpy as np
from movement_lab import score, vote_links

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def _refine(gtr, gte, Ztr, Zte, iters=3, w=0.5):
    N, d = Ztr.shape
    num = np.zeros((7, d)); den = np.zeros(7)
    for j in range(7):
        m = gtr == j
        if m.any():
            num[j] = Ztr[m].sum(0); den[j] = int(m.sum())
    C = np.where(den[:, None] > 0, num / np.maximum(den, 1)[:, None], Ztr.mean(0))
    for it in range(iters):
        gte = np.abs(Zte[:, None, :] - C[None]).sum(2).argmin(1)
        num2 = num.copy(); den2 = den.copy()
        for j in range(7):
            m = gte == j
            if m.any():
                num2[j] = num2[j] + w * Zte[m].sum(0); den2[j] += w * int(m.sum())
        C = np.where(den2[:, None] > 0, num2 / np.maximum(den2, 1)[:, None], Ztr.mean(0))
    return gte

def cluster_best(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def cluster_new(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    return gtr, _refine(gtr, gte, Ztr, Zte)

t0 = time.time()
print("best :", score(cluster_best, sets=("rqa","autocorr"), seeds=(1,)))
print("new  :", score(cluster_new, sets=("rqa","autocorr"), seeds=(1,)))
print("time %.1f s" % (time.time()-t0))
```

```
script: scripts/step06.py
exit code: 0   time: 35.84 s
--- stdout ---
best : {'rqa': 0.6597222222222222, 'autocorr': 0.9004629629629629, 'mean': 0.7800925925925926}
new  : {'rqa': 0.5995370370370371, 'autocorr': 0.8587962962962963, 'mean': 0.7291666666666667}
time 35.8 s

```

## run_python Compare base vs refinement on all five feature sets, seed 1

```python
import math, time
import numpy as np
from movement_lab import score, vote_links

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def _refine(gtr, gte, Ztr, Zte, iters=3, w=0.5):
    N, d = Ztr.shape
    num = np.zeros((7, d)); den = np.zeros(7)
    for j in range(7):
        m = gtr == j
        if m.any():
            num[j] = Ztr[m].sum(0); den[j] = int(m.sum())
    C = np.where(den[:, None] > 0, num / np.maximum(den, 1)[:, None], Ztr.mean(0))
    for it in range(iters):
        gte = np.abs(Zte[:, None, :] - C[None]).sum(2).argmin(1)
        num2 = num.copy(); den2 = den.copy()
        for j in range(7):
            m = gte == j
            if m.any():
                num2[j] = num2[j] + w * Zte[m].sum(0); den2[j] += w * int(m.sum())
        C = np.where(den2[:, None] > 0, num2 / np.maximum(den2, 1)[:, None], Ztr.mean(0))
    return gte

def cluster_best(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def cluster_new(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    return gtr, _refine(gtr, gte, Ztr, Zte)

t0 = time.time()
b = score(cluster_best, seeds=(1,), jobs=4)
n = score(cluster_new, seeds=(1,), jobs=4)
print("best :", {k: round(v,3) for k,v in b.items()})
print("new  :", {k: round(v,3) for k,v in n.items()})
print("time %.1f s" % (time.time()-t0))
```

```
script: scripts/step07.py
exit code: 0   time: 47.72 s
--- stdout ---
best : {'rqa': 0.66, 'autocorr': 0.9, 'spectr': 0.991, 'mix': 0.988, 'tsfresh': 0.977, 'mean': 0.903}
new  : {'rqa': 0.6, 'autocorr': 0.859, 'spectr': 0.961, 'mix': 0.961, 'tsfresh': 0.942, 'mean': 0.864}
time 47.6 s

```

## finish 

```
Done.
```

## Summary

Built the iterative pseudo-label refinement exactly as specified: after vote_links (quantile-normalized features, 30 maps, size 8), compute per-group centroids from training rows, assign each test row to the nearest centroid by Manhattan distance in the 27-d quantile space, then recompute centroids including reassigned test rows at weight 0.5 and repeat for 3 iterations. (First attempt had a bug that collapsed all centroids into one vector, giving 0.125; fixed to true per-group centroids.) Result on all five sets, seed 1: mean 0.864 vs 0.903 for the base — worse on every set (rqa 0.66→0.60, autocorr 0.90→0.859, spectr 0.991→0.961, mix 0.988→0.961, tsfresh 0.977→0.942). The drop is ~0.04, far above seed noise, so no score call was spent and no rescue attempted. Likely reason: the refinement replaces vote_links' spectral-embedding assignment with a crude nearest-centroid rule in the raw quantile-normalized feature space, where centroids do not separate the tasks (27 heavy-tailed correlated features); the first reassignment already discards the good spectral assignment, and folding test rows in at weight 0.5 blurs each centroid toward the overall test mixture.
