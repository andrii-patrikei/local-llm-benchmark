# Consensus pre-clustering before spectral reading

After the 30-map ensemble produces the averaged co-association matrix C, run a first-pass k-means with k=7 directly on the top 7 eigenvectors of the row-normalized C (using top_vectors and the existing k-means call). Use these 7 labels as soft pseudo-labels: for each training row, compute the fraction of its 7-nearest neighbors (in C) that share its cluster. Rows with fraction below 0.5 are flagged as boundary rows. For boundary rows, zero out their entries in C (set C[i,:] and C[:,i] to zero), then recompute top_vectors and spectral reading on the cleaned C. Everything else stays the same.

Why: Spectral clustering on C can be dragged by boundary rows that co-associate with multiple tasks; removing their global influence sharpens the eigenvectors toward cleaner within-task structure, giving the 7-group split more stable separation.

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

## run_python run one fold of the new method, check time, flags, group count

```python
import time, numpy as np
import movement_lab as ml

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist_ = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # first pass: k-means on top eigenvectors of row-normalized S
    R = S / np.maximum(S.sum(1, keepdims=True), 1e-12)
    w0, U0, _ = ml.top_vectors(S, GROUPS := 7)
    lab0, _ = ml.kmeans(ml.unit_rows(U0), 7, seed)
    # neighbour agreement: fraction of 7 nearest in R sharing cluster
    n = len(S)
    idx = np.argsort(-R, axis=1)[:, 1:8]
    agree = (lab0[idx] == lab0[:, None]).mean(1)
    flag = agree < 0.5
    print("flagged", flag.sum())
    Sc = S.copy()
    Sc[flag, :] = 0.0
    Sc[:, flag] = 0.0
    w, U, d = ml.top_vectors(Sc, 7)
    lab, centres = ml.kmeans(ml.unit_rows(U), 7, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = ml.load("autocorr")
te = ml.folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
t0 = time.time()
gtr, gte = cluster(*ml.standardize(X[tr], X[te]), 1)
print("time", time.time() - t0, "groups", len(set(gtr) | set(gte)))
print("acc", ml.hits(gtr, gte, y[tr], y[te]).mean())
print("lib", ml.__dict__.get("som_core"))
import som_core; print("som lib:", som_core.lib())
```

```
script: scripts/step01.py
exit code: 0   time: 2.01 s
--- stdout ---
flagged 8
time 1.9223217964172363 groups 7
acc 0.9375
lib <module 'som_core' from '~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_489/som_core.py'>
som lib: <CDLL '~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_489/libsom_core.so', handle 2bcb04c0 at 0x7aba142caa50>

```

## run_python score new method on autocorr, 3 seeds, compare to best 0.8944 mean

```python
import time, numpy as np
import movement_lab as ml

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    R = S / np.maximum(S.sum(1, keepdims=True), 1e-12)
    U0 = ml.top_vectors(S, 7)[1]
    lab0 = ml.kmeans(ml.unit_rows(U0), 7, seed)[0]
    idx = np.argsort(-R, axis=1)[:, 1:8]
    flag = (lab0[idx] == lab0[:, None]).mean(1) < 0.5
    Sc = S.copy()
    Sc[flag, :] = 0.0
    Sc[:, flag] = 0.0
    w, U, d = ml.top_vectors(Sc, 7)
    lab, centres = ml.kmeans(ml.unit_rows(U), 7, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
print(ml.score(cluster, sets=("autocorr",), seeds=(1,2,3)))
print("elapsed", time.time() - t0)
```

```
script: scripts/step02.py
exit code: 0   time: 26.11 s
--- stdout ---
{'autocorr': 0.9027777777777778, 'mean': 0.9027777777777778}
elapsed 26.016010761260986

```

## run_python baseline vote_links on autocorr, same seeds, for comparison

```python
import time
import movement_lab as ml
t0 = time.time()
print("best:", ml.score(ml.vote_links, sets=("autocorr",), seeds=(1,2,3), code=None) if False else ml.score(lambda Ztr,Zte,s: ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), s, maps=30, size=8, passes=100), sets=("autocorr",), seeds=(1,2,3)))
print("elapsed", time.time()-t0)
```

```
script: scripts/step03.py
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
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_489/movement_lab.py", line 326, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_489/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
                 ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/
... [567 characters cut] ...
llowing exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_489/scripts/step03.py", line 4, in <module>
    print("best:", ml.score(ml.vote_links, sets=("autocorr",), seeds=(1,2,3), code=None) if False else ml.score(lambda Ztr,Zte,s: ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), s, maps=30, size=8, passes=100), sets=("autocorr",), seeds=(1,2,3)))
                                                                                                       ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_489/movement_lab.py", line 314, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
NameError: name 'np' is not defined

```

## run_python baseline best.py on autocorr, same seeds

```python
import time
import movement_lab as ml
from best import cluster as best_cluster
t0 = time.time()
print("best:", ml.score(best_cluster, sets=("autocorr",), seeds=(1,2,3)))
print("elapsed", time.time()-t0)
```

```
script: scripts/step04.py
exit code: 0   time: 25.74 s
--- stdout ---
best: {'autocorr': 0.9027777777777778, 'mean': 0.9027777777777778}
elapsed 25.657885789871216

```

## score Consensus pre-clustering: k-means on S eigenvectors, zero boundary rows (<0.5 neighbour agreement), recompute spectral reading

```python
import numpy as np
import movement_lab as ml


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    R = S / np.maximum(S.sum(1, keepdims=True), 1e-12)
    lab0 = ml.kmeans(ml.unit_rows(ml.top_vectors(S, 7)[1]), 7, seed)[0]
    idx = np.argsort(-R, axis=1)[:, 1:8]
    flag = (lab0[idx] == lab0[:, None]).mean(1) < 0.5
    Sc = S.copy()
    Sc[flag, :] = 0.0
    Sc[:, flag] = 0.0
    w, U, d = ml.top_vectors(Sc, 7)
    lab, centres = ml.kmeans(ml.unit_rows(U), 7, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8896, best so far 0.8944 on the same seeds: -0.0049 (standard error 0.0015; children better / worse: 6 / 21)
  rqa       0.6146  (-0.0231)
  autocorr  0.9097  (+0.0035)
  spectr    0.9815  (+0.0000)
  mix       0.9757  (-0.0023)
  tsfresh   0.9664  (-0.0023)
time 24.4 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the consensus pre-clustering idea: in the 30-map vote_links ensemble, computed the averaged co-association matrix S over training rows, ran k-means on the top 7 eigenvectors of row-normalized S, flagged rows whose 7 nearest neighbours in S (fraction) agree with their cluster less than 0.5 as boundary rows, zeroed their rows/columns in S, and redid the spectral reading and test assignment on the cleaned matrix. Score across all five sets: mean 0.8896 vs best 0.8944 (-0.0049, worse on 21/27 children comparisons), with rqa dropping -0.0231 and the other four sets flat. Likely reason: only ~8 of 432 rows get flagged per fold (verified on autocorr), so zeroing them out barely changes the eigenvectors — and on rqa, whose structure is weakest, the small perturbation plus the second k-means pass (extra randomness) destabilizes the reading rather than sharpening it. The mechanism (boundary rows dragging spectral clustering) is not active enough at a 0.5 threshold to help.
