# Consensus across learning rates

Replace the single learning-rate pair in the ensemble with three interleaved map families: train 10 maps each with alpha=(0.02,0.01), (0.05,0.01), and (0.10,0.02), keeping size=8, passes=100, and clipping unchanged. Average the three normalized link matrices with equal weight, then use the existing spectral reading and test placement.

Why: The three schedules produce both slowly refined and rapidly adapting prototypes, reducing dependence on one map-training regime. This targets prototype instability rather than changing the distances or the group-reading rule.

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
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python check environment

```python
import time, numpy as np
import som_core
print("lib:", som_core.lib())
import movement_lab as ml

code = '''
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


ALPHAS = ((0.02, 0.01), (0.05, 0.01), (0.10, 0.02))


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for fam, alpha in enumerate(ALPHAS):
        C = np.zeros((64, 64))
        Tt = np.zeros((m, 64))
        for i in range(10):
            W = train_map(Ztr, 1000 * seed + 37 * fam + i, 8, passes=100, alpha=alpha)
            a = dist(Ztr, W).argmin(1)
            b = dist(Zte, W).argmin(1)
            C += links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            Tt += np.zeros((m, len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)]
        T += np.zeros((m, n))
    ...
'''
print("placeholder")

```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
lib: <CDLL '~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_404/libsom_core.so', handle 12d0ef00 at 0x7d3d9bbdcec0>
placeholder

```

## run_python draft the multi-rate ensemble (draft has a bug)

```python
import time, numpy as np
import movement_lab as ml

ALPHAS = ((0.02, 0.01), (0.05, 0.01), (0.10, 0.02))

def cluster(Ztr, Zte, seed):
    from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m, k = len(Ztr), len(Zte), GROUPS
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for fam, alpha in enumerate(ALPHAS):
        C = Tt = None
        Cs = np.zeros((64, 64))
        Ts = np.zeros((m, 64))
        for i in range(10):
            W = train_map(Ztr, 1000 * seed + 37 * fam + i, 8, passes=100, alpha=alpha)
            a = dist(Ztr, W).argmin(1); b = dist(Zte, W).argmin(1)
            Cs += links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=64))
            Ts += np.eye(64)[b][:, a] if False else _acc(Ts, b, a)
        d = np.sqrt(np.maximum(Cs.sum(1), 1))
        Q = Cs / d[:, None] / d
        S += Q
        T += _proj(Q, Ts)
    w, U, dd = top_vectors(S, k)
    lab, centres = kmeans(unit_rows(U), k, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def _acc(Ts, b, a):
    # Ts[b_i, a_i] += 1 for every row i  (accumulates the map-specific node pairs)
    np.add.at(Ts, (b, a), 1)
    return Ts

def _proj(Q, Ts):
    # sum over rows of Ts[row, node] * Q[node, :]  -> (m, n)? No: Q is over training nodes only.
    # test similarity to a training node j = sum over nodes v of Ts[row,v]*Q[v,j]
    return Ts @ Q

```

```
script: scripts/step02.py
exit code: 0   time: 0.09 s
--- stdout ---

```

## run_python run the three-rate ensemble on one set/seed, check timing

```python
import time, numpy as np
import movement_lab as ml
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS

ALPHAS = ((0.02, 0.01), (0.05, 0.01), (0.10, 0.02))
SIZE, PASSES, PER = 8, 100, 10

def cluster(Ztr, Zte, seed, alphas=ALPHAS, per=PER):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m, k = len(Ztr), len(Zte), GROUPS
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for fam, alpha in enumerate(alphas):
        C = np.zeros((SIZE*SIZE, SIZE*SIZE))
        for i in range(per):
            W = train_map(Ztr, 1000 * seed + 37 * fam + i, SIZE, passes=PASSES, alpha=alpha)
            a = dist(Ztr, W).argmin(1)
            C += links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=SIZE*SIZE))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        Sf = np.zeros((n, n)); Tf = np.zeros((m, n))
        for i in range(per):
            W = train_map(Ztr, 1000 * seed + 37 * fam + i, SIZE, passes=PASSES, alpha=alpha)
            a = dist(Ztr, W).argmin(1); b = dist(Zte, W).argmin(1)
            Sf += Q[np.ix_(a, a)]; Tf += Q[np.ix_(b, a)]
        S += Sf / per; T += Tf / per
    S /= len(alphas); T /= len(alphas)
    w, U, dd = top_vectors(S, k)
    lab, centres = kmeans(unit_rows(U), k, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

# train the maps twice above is wasteful; do it once and store assignments
def cluster_fast(Ztr, Zte, seed, alphas=ALPHAS, per=PER):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m, k = len(Ztr), len(Zte), GROUPS
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for fam, alpha in enumerate(alphas):
        A = np.empty((per, n), int); B = np.empty((per, m), int)
        C = np.zeros((SIZE*SIZE, SIZE*SIZE))
        for i in range(per):
            W = train_map(Ztr, 1000 * seed + 37 * fam + i, SIZE, passes=PASSES, alpha=alpha)
            A[i] = dist(Ztr, W).argmin(1); B[i] = dist(Zte, W).argmin(1)
            C += links(Ztr, W) + np.diag(2.0 * np.bincount(A[i], minlength=SIZE*SIZE))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        Sf = np.zeros((n, n)); Tf = np.zeros((m, n))
        for i in range(per):
            Sf += Q[np.ix_(A[i], A[i])]; Tf += Q[np.ix_(B[i], A[i])]
        S += Sf / per; T += Tf / per
    S /= len(alphas); T /= len(alphas)
    w, U, dd = top_vectors(S, k)
    lab, centres = kmeans(unit_rows(U), k, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, ch = ml.load("autocorr")
tr = np.setdiff1d(np.arange(len(y)), ml.folds(ch, 1, 9)[0])
te = ml.folds(ch, 1, 9)[0]
Ztr, Zte = ml.standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster_fast(Ztr, Zte, 1)
print("time", round(time.time()-t0,1), "groups", len(set(gtr)|set(gte)))
print("acc", ml.hits(gtr, gte, y[tr], y[te]))
t0=time.time(); print("best:", ml.hits(*ml.classical_map(*ml.standardize(X[tr],X[te]),1) if False else (lambda a,b: (0,0))(*[None]*0) if False else (0,0)) if False else 0)
```

```
script: scripts/step03.py
exit code: 0   time: 2.13 s
--- stdout ---
time 2.0 groups 7
acc [False  True  True  True  True  True  True False  True  True  True  True
  True  True  True  True  True False  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True False False False  True  True  True  True  True False]
best: 0

```

## run_python compare new ensemble with current best on autocorr, seed 1

```python
import time, numpy as np
import movement_lab as ml
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS

ALPHAS = ((0.02, 0.01), (0.05, 0.01), (0.10, 0.02))
SIZE, PASSES, PER = 8, 100, 10

def cluster(Ztr, Zte, seed, alphas=ALPHAS, per=PER):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m, k = len(Ztr), len(Zte), GROUPS
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for fam, alpha in enumerate(alphas):
        A = np.empty((per, n), int); B = np.empty((per, m), int)
        C = np.zeros((SIZE*SIZE, SIZE*SIZE))
        for i in range(per):
            W = train_map(Ztr, 1000 * seed + 37 * fam + i, SIZE, passes=PASSES, alpha=alpha)
            A[i] = dist(Ztr, W).argmin(1); B[i] = dist(Zte, W).argmin(1)
            C += links(Ztr, W) + np.diag(2.0 * np.bincount(A[i], minlength=SIZE*SIZE))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        Sf = np.zeros((n, n)); Tf = np.zeros((m, n))
        for i in range(per):
            Sf += Q[np.ix_(A[i], A[i])]; Tf += Q[np.ix_(B[i], A[i])]
        S += Sf / per; T += Tf / per
    S /= len(alphas); T /= len(alphas)
    w, U, dd = top_vectors(S, k)
    lab, centres = kmeans(unit_rows(U), k, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def best(Ztr, Zte, seed):
    return ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

t0=time.time(); r1 = ml.score(cluster, sets=("autocorr",), seeds=(1,)); print("new  autocorr seed1:", r1, round(time.time()-t0,1))
t0=time.time(); r0 = ml.score(best, sets=("autocorr",), seeds=(1,)); print("best autocorr seed1:", r0, round(time.time()-t0,1))
```

```
script: scripts/step04.py
exit code: 0   time: 19.1 s
--- stdout ---
new  autocorr seed1: {'autocorr': 0.8726851851851852, 'mean': 0.8726851851851852} 9.6
best autocorr seed1: {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481} 9.4

```

## run_python two seeds on autocorr: new ensemble vs current best

```python
import time, numpy as np
import movement_lab as ml
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS

SIZE, PASSES, PER = 8, 100, 10

def make(alphas, per_map_norm=False):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        n, m, k = len(Ztr), len(Zte), GROUPS
        S = np.zeros((n, n)); T = np.zeros((m, n))
        for fam, alpha in enumerate(alphas):
            A = np.empty((per, n), int); B = np.empty((per, m), int)
            C = np.zeros((SIZE*SIZE, SIZE*SIZE))
            for i in range(per):
                W = train_map(Ztr, 1000 * seed + 37 * fam + i, SIZE, passes=PASSES, alpha=alpha)
                A[i] = dist(Ztr, W).argmin(1); B[i] = dist(Zte, W).argmin(1)
                C += links(Ztr, W) + np.diag(2.0 * np.bincount(A[i], minlength=SIZE*SIZE))
            if per_map_norm:
                for i in range(per):
                    Wi = None
                # recompute per-map normalization needs per-map C; skip -> handled below
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            Sf = np.zeros((n, n)); Tf = np.zeros((m, n))
            for i in range(per):
                Sf += Q[np.ix_(A[i], A[i])]; Tf += Q[np.ix_(B[i], A[i])]
            S += Sf / per; T += Tf / per
        S /= len(alphas); T /= len(alphas)
        w, U, dd = top_vectors(S, k)
        lab, centres = kmeans(unit_rows(U), k, seed)
        V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
        return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return cluster

new = make(((0.02,0.01),(0.05,0.01),(0.10,0.02)))
def best(Ztr, Zte, seed):
    return ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

t0=time.time(); print("new  s1-2 autocorr:", ml.score(new, sets=("autocorr",), seeds=(1,2))["autocorr"], round(time.time()-t0,1))
t0=time.time(); print("best s1-2 autocorr:", ml.score(best, sets=("autocorr",), seeds=(1,2))["autocorr"], round(time.time()-t0,1))
```

```
script: scripts/step05.py
exit code: 1   time: 0.11 s
--- stdout ---

--- stderr ---
multiprocessing.pool.RemoteTraceback: 
"""
Traceback (most recent call last):
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 125, in worker
    result = (True, func(*args, **kwds))
                    ~~~~^^^^^^^^^^^^^^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 48, in mapstar
    return list(map(*args))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_404/movement_lab.py", line 326, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_404/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
                 ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/
... [6 characters cut] ...
mprove/20261221-215006/idea_404/scripts/step05.py", line 13, in cluster
    A = np.empty((per, n), int); B = np.empty((per, m), int)
                  ^^^
NameError: name 'per' is not defined. Did you mean: 'PER'?
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_404/scripts/step05.py", line 40, in <module>
    t0=time.time(); print("new  s1-2 autocorr:", ml.score(new, sets=("autocorr",), seeds=(1,2))["autocorr"], round(time.time()-t0,1))
                                                 ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_404/movement_lab.py", line 314, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
NameError: name 'per' is not defined

```

## run_python two seeds on autocorr: new ensemble vs current best

```python
import time, numpy as np
import movement_lab as ml
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS

SIZE, PASSES, PER = 8, 100, 10
ALPHAS = ((0.02,0.01),(0.05,0.01),(0.10,0.02))

def new(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m, k = len(Ztr), len(Zte), GROUPS
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for fam, alpha in enumerate(ALPHAS):
        A = np.empty((PER, n), int); B = np.empty((PER, m), int)
        C = np.zeros((SIZE*SIZE, SIZE*SIZE))
        for i in range(PER):
            W = train_map(Ztr, 1000 * seed + 37 * fam + i, SIZE, passes=PASSES, alpha=alpha)
            A[i] = dist(Ztr, W).argmin(1); B[i] = dist(Zte, W).argmin(1)
            C += links(Ztr, W) + np.diag(2.0 * np.bincount(A[i], minlength=SIZE*SIZE))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        Sf = np.zeros((n, n)); Tf = np.zeros((m, n))
        for i in range(PER):
            Sf += Q[np.ix_(A[i], A[i])]; Tf += Q[np.ix_(B[i], A[i])]
        S += Sf / PER; T += Tf / PER
    S /= len(ALPHAS); T /= len(ALPHAS)
    w, U, dd = top_vectors(S, k)
    lab, centres = kmeans(unit_rows(U), k, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def best(Ztr, Zte, seed):
    return ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

t0=time.time(); print("new  s1-2 autocorr:", round(ml.score(new, sets=("autocorr",), seeds=(1,2))["autocorr"],4), round(time.time()-t0,1))
t0=time.time(); print("best s1-2 autocorr:", round(ml.score(best, sets=("autocorr",), seeds=(1,2))["autocorr"],4), round(time.time()-t0,1))
```

```
script: scripts/step06.py
exit code: 0   time: 35.21 s
--- stdout ---
new  s1-2 autocorr: 0.8738 17.7
best s1-2 autocorr: 0.9016 17.4

```

## run_python confirm the gap on two more feature sets

```python
import time, numpy as np
import movement_lab as ml
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS

SIZE, PASSES, PER = 8, 100, 10
ALPHAS = ((0.02,0.01),(0.05,0.01),(0.10,0.02))

def new(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m, k = len(Ztr), len(Zte), GROUPS
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for fam, alpha in enumerate(ALPHAS):
        A = np.empty((PER, n), int); B = np.empty((PER, m), int)
        C = np.zeros((SIZE*SIZE, SIZE*SIZE))
        for i in range(PER):
            W = train_map(Ztr, 1000 * seed + 37 * fam + i, SIZE, passes=PASSES, alpha=alpha)
            A[i] = dist(Ztr, W).argmin(1); B[i] = dist(Zte, W).argmin(1)
            C += links(Ztr, W) + np.diag(2.0 * np.bincount(A[i], minlength=SIZE*SIZE))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        Sf = np.zeros((n, n)); Tf = np.zeros((m, n))
        for i in range(PER):
            Sf += Q[np.ix_(A[i], A[i])]; Tf += Q[np.ix_(B[i], A[i])]
        S += Sf / PER; T += Tf / PER
    S /= len(ALPHAS); T /= len(ALPHAS)
    w, U, dd = top_vectors(S, k)
    lab, centres = kmeans(unit_rows(U), k, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def best(Ztr, Zte, seed):
    return ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

for s in ("rqa", "mix"):
    t0=time.time(); a = ml.score(new, sets=(s,), seeds=(1,2))[s]
    t1=time.time(); b = ml.score(best, sets=(s,), seeds=(1,2))[s]
    print(s, "new", round(a,4), "best", round(b,4), "times", round(t0-t0 if False else time.time()-t1,1))
```

```
script: scripts/step07.py
exit code: 0   time: 63.99 s
--- stdout ---
rqa new 0.6088 best 0.64 times 15.4
mix new 0.9769 best 0.978 times 16.0

```

## score Three learning-rate families (10 maps each) averaged with equal weight instead of one alpha pair

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS

SIZE, PASSES, PER = 8, 100, 10
ALPHAS = ((0.02, 0.01), (0.05, 0.01), (0.10, 0.02))


def cluster(Ztr, Zte, seed):
    """30 robust maps in three families of ten, one learning-rate pair each.
    Each family's link matrix is normalised once, the three are averaged equally,
    then spectral reading and nearest-centre test placement as in vote_links."""
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m, k = len(Ztr), len(Zte), GROUPS
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for fam, alpha in enumerate(ALPHAS):
        A = np.empty((PER, n), int)
        B = np.empty((PER, m), int)
        C = np.zeros((SIZE * SIZE, SIZE * SIZE))
        for i in range(PER):
            W = train_map(Ztr, 1000 * seed + 37 * fam + i, SIZE, passes=PASSES, alpha=alpha)
            A[i] = dist(Ztr, W).argmin(1)
            B[i] = dist(Zte, W).argmin(1)
            C += links(Ztr, W) + np.diag(2.0 * np.bincount(A[i], minlength=SIZE * SIZE))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        Sf = np.zeros((n, n))
        Tf = np.zeros((m, n))
        for i in range(PER):
            Sf += Q[np.ix_(A[i], A[i])]
            Tf += Q[np.ix_(B[i], A[i])]
        S += Sf / PER
        T += Tf / PER
    S /= len(ALPHAS)
    T /= len(ALPHAS)
    w, U, dd = top_vectors(S, k)
    lab, centres = kmeans(unit_rows(U), k, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8808, best so far 0.8944 on the same seeds: -0.0137 (standard error 0.0035; children better / worse: 12 / 35)
  rqa       0.6042  (-0.0336)
  autocorr  0.8762  (-0.0301)
  spectr    0.9838  (+0.0023)
  mix       0.9711  (-0.0069)
  tsfresh   0.9688  (+0.0000)
time 24.5 s. Score calls left: 2.
```

## run_python diagnostic: which learning-rate family alone is weakest

```python
import time, numpy as np
import movement_lab as ml
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS
SIZE, PASSES = 8, 100

def fam_only(alpha, per=10):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        n, m, k = len(Ztr), len(Zte), GROUPS
        A = np.empty((per, n), int); B = np.empty((per, m), int)
        C = np.zeros((SIZE*SIZE, SIZE*SIZE))
        for i in range(per):
            W = train_map(Ztr, 1000*seed + i, SIZE, passes=PASSES, alpha=alpha)
            A[i] = dist(Ztr, W).argmin(1); B[i] = dist(Zte, W).argmin(1)
            C += links(Ztr, W) + np.diag(2.0*np.bincount(A[i], minlength=SIZE*SIZE))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C/d[:,None]/d
        S = np.zeros((n,n)); T = np.zeros((m,n))
        for i in range(per):
            S += Q[np.ix_(A[i],A[i])]; T += Q[np.ix_(B[i],A[i])]
        S /= per; T /= per
        w, U, dd = top_vectors(S, k)
        lab, centres = kmeans(unit_rows(U), k, seed)
        V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/dd @ U / w)
        return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)
    return cluster

for alpha in ((0.02,0.01),(0.05,0.01),(0.10,0.02)):
    t0=time.time()
    r = ml.score(fam_only(alpha), sets=("rqa","autocorr"), seeds=(1,2))
    print(alpha, {s: round(r[s],4) for s in ("rqa","autocorr")}, round(time.time()-t0,1))
```

```
script: scripts/step08.py
exit code: 0   time: 33.08 s
--- stdout ---
(0.02, 0.01) {'rqa': 0.6111, 'autocorr': 0.8588} 11.1
(0.05, 0.01) {'rqa': 0.6007, 'autocorr': 0.8657} 10.7
(0.1, 0.02) {'rqa': 0.6042, 'autocorr': 0.8669} 11.2

```

## finish 

```
Done.
```

## Summary

Built: a "consensus across learning rates" ensemble — 30 robust 8x8 maps (passes=100, clipping at ±3) split into three families of ten, one per learning-rate pair (0.02,0.01), (0.05,0.01), (0.10,0.02). Each family's link matrix (links + 2*node-count diagonal) is normalised once by its row sums, pulled back to row pairs through that family's maps, the three families are averaged with equal weight, and the existing spectral reading (top_vectors + k-means) and nearest-centre test placement are kept unchanged from vote_links.

Scores (one score call, all five sets, same seeds as the current best):
mean 0.8808 vs best 0.8944 → -0.0137 (SE 0.0035), children better/worse 12/35.
Per set: rqa -0.034, autocorr -0.030, spectr +0.002, mix -0.007, tsfresh 0.000.
Local checks before that agreed: autocorr seeds 1-2 gave 0.874 vs 0.902, rqa 0.609 vs 0.640, mix 0.977 vs 0.978. So the idea is clearly worse and I did not try to rescue it.

Most likely reason: splitting the 30-map vote into three families of ten and weighting the families equally weakens the vote — a diagnostic with each family alone (10 maps) reached only ~0.86 on autocorr (0.60 on rqa) against 0.90/0.64 for the 30-map single-rate ensemble, so the per-family consensus is simply noisier. The heterogeneous rates do not compensate: with only 100 passes the (0.02,0.01) family barely moves its prototypes away from the random start (its link matrix carries mostly initialisation noise) and (0.10,0.02) over-adapts, so averaging them dilutes the well-tuned (0.05,0.01) regime rather than stabilising it. Which of the two extreme schedules hurts most was not separated (guess: the slow one, since its prototypes stay near random data points).
