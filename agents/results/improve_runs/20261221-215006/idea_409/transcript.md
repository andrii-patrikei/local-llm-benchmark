# Ensemble co-association thresholded at median

After building the averaged 30-map co-association matrix C from all pairs of training rows, compute the median of all off-diagonal entries of C. Set every entry below this median to 0. Then run the spectral reading (spectral clustering of C into 7 groups) on this thresholded matrix, using the same spectral and k-means steps as vote_links. Use the resulting training groups unchanged for both training and test assignment via vote_links' built-in test placement.

Why: Zeroing out the weakest similarities removes noisy inter-group links that blur spectral clusters, sharpening the block-diagonal structure without discarding the strong intra-group connections that define the communities. The median is adaptive to each feature set's similarity distribution.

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

## run_python test the median-thresholded co-association spectral reading on one set

```python
import numpy as np, time
from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, dist, score

def cluster_thresh(Ztr, Zte, seed, maps=30, size=8, passes=100):
    maps_n = maps
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps_n):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps_n
        T += Q[np.ix_(b, a)] / maps_n
    # threshold at median of off-diagonal entries
    off = S[~np.eye(len(S), dtype=bool)]
    thr = np.median(off)
    S2 = np.where(S >= thr, S, 0.0)
    w, U, d = top_vectors(S2, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

# quick check on one set, one seed
from movement_lab import load, folds, standardize, hits
X, y, ch = load("autocorr")
f = folds(ch, 1, 9)
te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
A, B = np.clip(*standardize(X[tr], X[te]), -3, 3)
t0 = time.time()
gtr, gte = cluster_thresh(A, B, 1)
print("time", time.time()-t0, "n groups", len(set(gtr)|set(gte)))
print("acc", hits(gtr, gte, y[tr], y[te]).mean())

# compare with the current best on same split
from movement_lab import vote_links
gtr2, gte2 = vote_links(A, B, 1, maps=30, size=8, passes=100)
print("best acc", hits(gtr2, gte2, y[tr], y[te]).mean())

```

```
script: scripts/step01.py
exit code: 1   time: 0.1 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/fromnumeric.py", line 54, in _wrapfunc
    return bound(*args, **kwds)
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/_methods.py", line 113, in _clip
    return um.clip(a, min, max, out=out, **kwargs)
           ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
TypeError: return arrays must be of ArrayType

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_409/scripts/step01.py", line 29, in <module>
    A, B = np.clip(*standardize(X[tr], X[te]), -3, 3)
           ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/fromnumeric.py", line 2334, in clip
    return _wrapfunc(a, 'clip', a_min, a_max, out=out, **kwargs)
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/fromnumeric.py", line 63, in _wrapfunc
    return _wrapit(obj, method, *args, **kwds)
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/fromnumeric.py", line 43, in _wrapit
    result = getattr(arr, method)(*args, **kwds)
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/_methods.py", line 113, in _clip
    return um.clip(a, min, max, out=out, **kwargs)
           ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
TypeError: return arrays must be of ArrayType

```

## run_python fixed unpacking; run thresholded method vs best on one split

```python
import numpy as np, time
from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, dist, load, folds, standardize, hits, vote_links

def cluster_thresh(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    off = S[~np.eye(len(S), dtype=bool)]
    thr = np.median(off)
    S2 = np.where(S >= thr, S, 0.0)
    w, U, d = top_vectors(S2, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, ch = load("autocorr")
f = folds(ch, 1, 9)
te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
t0 = time.time()
gtr, gte = cluster_thresh(A, B, 1)
print("time", round(time.time()-t0,1), "n groups", len(set(gtr)|set(gte)), "acc", round(hits(gtr, gte, y[tr], y[te]).mean(),3))
t0 = time.time()
gtr2, gte2 = vote_links(A, B, 1, maps=30, size=8, passes=100)
print("best time", round(time.time()-t0,1), "acc", round(hits(gtr2, gte2, y[tr], y[te]).mean(),3))

```

```
script: scripts/step02.py
exit code: 0   time: 4.17 s
--- stdout ---
time 2.0 n groups 7 acc 0.938
best time 2.0 acc 0.938

```

## run_python placeholder - redefine helper

```python
import numpy as np
from movement_lab import load, folds, standardize, hits, vote_links
from scripts.step01 import *  # noqa - not available; redefine instead

```

```
script: scripts/step03.py
exit code: 1   time: 0.09 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/fromnumeric.py", line 54, in _wrapfunc
    return bound(*args, **kwds)
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/_methods.py", line 113, in _clip
    return um.clip(a, min, max, out=out, **kwargs)
           ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
TypeError: return arrays must be of ArrayType

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_409/scripts/step03.py", line 3, in <module>
    from scripts.step01 import *  # noqa - not available; redefine instead
    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_409/scripts/step01.py", line 29, in <module>
    A, B = np.clip(*standardize(X[tr], X[te]), -3, 3)
           ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/fromnumeric.py", line 2334, in clip
    return _wrapfunc(a, 'clip', a_min, a_max, out=out, **kwargs)
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/fromnumeric.py", line 63, in _wrapfunc
    return _wrapit(obj, method, *args, **kwds)
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/fromnumeric.py", line 43, in _wrapit
    result = getattr(arr, method)(*args, **kwds)
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/_methods.py", line 113, in _clip
    return um.clip(a, min, max, out=out, **kwargs)
           ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
TypeError: return arrays must be of ArrayType

```

## run_python compare thresholded vs best over 3 seeds on 3 sets

```python
import numpy as np
from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, dist, load, folds, standardize, hits, vote_links

def cluster_thresh(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    off = S[~np.eye(len(S), dtype=bool)]
    thr = np.median(off)
    S2 = np.where(S >= thr, S, 0.0)
    w, U, d = top_vectors(S2, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

for s in ("mix", "tsfresh", "rqa"):
    X, y, ch = load(s)
    accs_t, accs_b = [], []
    for seed in (1, 2, 3):
        f = folds(ch, seed, 9)
        te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        accs_t.append(hits(*cluster_thresh(A, B, seed), y[tr], y[te]).mean())
        accs_b.append(hits(*vote_links(A, B, seed, maps=30, size=8, passes=100), y[tr], y[te]).mean())
    print(s, "thresh", np.round(accs_t,3), "mean", round(np.mean(accs_t),3),
          "| best", np.round(accs_b,3), "mean", round(np.mean(accs_b),3))

```

```
script: scripts/step04.py
exit code: 0   time: 31.63 s
--- stdout ---
mix thresh [1.    0.979 1.   ] mean 0.993 | best [1.    0.979 1.   ] mean 0.993
tsfresh thresh [1.    0.979 1.   ] mean 0.993 | best [1.    0.979 1.   ] mean 0.993
rqa thresh [0.646 0.708 0.625] mean 0.66 | best [0.646 0.708 0.625] mean 0.66

```

## run_python inspect how thresholding changes the co-association matrix and its leading eigenspace

```python
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, dist, load, folds, standardize

X, y, ch = load("rqa")
f = folds(ch, 1, 9)
te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)

S = np.zeros((len(A), len(A)))
for i in range(30):
    W = train_map(A, 1000*1+i, 8, passes=100)
    a = dist(A, W).argmin(1)
    C = links(A, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C/d[:,None]/d
    S += Q[np.ix_(a, a)]/30
off = S[~np.eye(len(S),dtype=bool)]
thr = np.median(off)
S2 = np.where(S >= thr, S, 0.0)
print("frac zeroed", round((S2==0).mean(),3), "median", round(thr,4), "max", round(S.max(),3))
w, U, d = top_vectors(S, 7)
w2, U2, d2 = top_vectors(S2, 7)
print("eigs", np.round(w,2), np.round(w2,2))
# subspace similarity
from numpy.linalg import svd
u1, s1, vt1 = np.linalg.svd(U, full_matrices=False)
u2, s2, vt2 = np.linalg.svd(U2, full_matrices=False)
print("principal angles", np.round(np.arccos(np.clip(np.linalg.svd(U.T @ U2, compute_uv=False), -1, 1)),2))

```

```
script: scripts/step05.py
exit code: 0   time: 1.74 s
--- stdout ---
frac zeroed 0.756 median 0.0 max 0.625
eigs [0.88 0.9  0.94 0.96 0.96 0.99 1.  ] [0.88 0.9  0.94 0.96 0.96 0.99 1.  ]
principal angles [0. 0. 0. 0. 0. 0. 0.]

```

## run_python test threshold at median of positive entries on the three weak sets

```python
import numpy as np
from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, dist, load, folds, standardize, hits, vote_links

def cluster_thresh(Ztr, Zte, seed, maps=30, size=8, passes=100, thr_mode="pos"):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    off = S[~np.eye(len(S), dtype=bool)]
    pos = off[off > 0]
    thr = np.median(pos) if thr_mode == "pos" else np.median(off)
    S2 = np.where(S >= thr, S, 0.0)
    w, U, d = top_vectors(S2, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

for s in ("rqa", "autocorr", "spectr"):
    X, y, ch = load(s)
    accs_t, accs_b = [], []
    for seed in (1, 2, 3):
        f = folds(ch, seed, 9)
        te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        accs_t.append(hits(*cluster_thresh(A, B, seed, thr_mode="pos"), y[tr], y[te]).mean())
        accs_b.append(hits(*vote_links(A, B, seed, maps=30, size=8, passes=100), y[tr], y[te]).mean())
    print(s, "pos-med", np.round(accs_t,3), "mean", round(np.mean(accs_t),3),
          "| best", round(np.mean(accs_b),3))

```

```
script: scripts/step06.py
exit code: 0   time: 32.08 s
--- stdout ---
rqa pos-med [0.646 0.729 0.688] mean 0.688 | best 0.66
autocorr pos-med [0.938 0.979 0.979] mean 0.965 | best 0.965
spectr pos-med [1.    0.979 1.   ] mean 0.993 | best 0.993

```

## run_python confirm rqa gain on 5 more seeds and no drop on mix/tsfresh

```python
import numpy as np
from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, dist, load, folds, standardize, hits, vote_links

def cluster_thresh(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    off = S[~np.eye(len(S), dtype=bool)]
    thr = np.median(off[off > 0])
    S2 = np.where(S >= thr, S, 0.0)
    w, U, d = top_vectors(S2, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

# rqa with 5 more seeds
X, y, ch = load("rqa")
t5, b5 = [], []
for seed in (4,5,6,7,8):
    f = folds(ch, seed, 9); te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
    A, B = np.clip(*standardize(X[tr], X[te]) if False else (lambda p,q:(np.clip(p,-3,3),np.clip(q,-3,3)))(*standardize(X[tr],X[te])), -3, 3)
    t5.append(hits(*cluster_thresh(A,B,seed), y[tr], y[te]).mean())
    b5.append(hits(*vote_links(A,B,seed,maps=30,size=8,passes=100), y[tr], y[te]).mean())
print("rqa seeds4-8 thresh", np.round(t5,3), np.mean(t5), "best", np.round(b5,3), np.mean(b5))

# mix and tsfresh, seeds 1-3
for s in ("mix","tsfresh"):
    X, y, ch = load(s)
    t3, b3 = [], []
    for seed in (1,2,3):
        f = folds(ch, seed, 9); te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        A, B = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
        t3.append(hits(*cluster_thresh(A,B,seed), y[tr], y[te]).mean())
        b3.append(hits(*vote_links(A,B,seed,maps=30,size=8,passes=100), y[tr], y[te]).mean())
    print(s, "thresh", np.round(t3,3), np.mean(t3), "| best", np.round(b3,3), np.mean(b3))

```

```
script: scripts/step07.py
exit code: 1   time: 0.09 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/fromnumeric.py", line 54, in _wrapfunc
    return bound(*args, **kwds)
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/_methods.py", line 113, in _clip
    return um.clip(a, min, max, out=out, **kwargs)
           ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
TypeError: return arrays must be of ArrayType

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_409/scripts/step07.py", line 27, in <module>
    A, B = np.clip(*standardize(X[tr], X[te]) if False else (lambda p,q:(np.clip(p,-3,3),np.clip(q,-3,3)))(*standardize(X[tr],X[te])), -3, 3)
           ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/fromnumeric.py", line 2334, in clip
    return _wrapfunc(a, 'clip', a_min, a_max, out=out, **kwargs)
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/fromnumeric.py", line 63, in _wrapfunc
    return _wrapit(obj, method, *args, **kwds)
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/fromnumeric.py", line 43, in _wrapit
    result = getattr(arr, method)(*args, **kwds)
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/_methods.py", line 113, in _clip
    return um.clip(a, min, max, out=out, **kwargs)
           ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
TypeError: return arrays must be of ArrayType

```

## run_python fixed; rqa 5 more seeds and mix/tsfresh check

```python
import numpy as np
from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, dist, load, folds, standardize, hits, vote_links

def cluster_thresh(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    off = S[~np.eye(len(S), dtype=bool)]
    thr = np.median(off[off > 0])
    S2 = np.where(S >= thr, S, 0.0)
    w, U, d = top_vectors(S2, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, ch = load("rqa")
t5, b5 = [], []
for seed in (4,5,6,7,8):
    f = folds(ch, seed, 9); te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    A, B = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
    t5.append(hits(*cluster_thresh(A,B,seed), y[tr], y[te]).mean())
    b5.append(hits(*vote_links(A,B,seed,maps=30,size=8,passes=100), y[tr], y[te]).mean())
print("rqa seeds4-8 thresh", np.round(t5,3), round(np.mean(t5),3), "best", np.round(b5,3), round(np.mean(b5),3))

for s in ("mix","tsfresh"):
    X, y, ch = load(s)
    t3, b3 = [], []
    for seed in (1,2,3):
        f = folds(ch, seed, 9); te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        A, B = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
        t3.append(hits(*cluster_thresh(A,B,seed), y[tr], y[te]).mean())
        b3.append(hits(*vote_links(A,B,seed,maps=30,size=8,passes=100), y[tr], y[te]).mean())
    print(s, "thresh", np.round(t3,3), round(np.mean(t3),3), "| best", np.round(b3,3), round(np.mean(b3),3))

```

```
script: scripts/step08.py
exit code: 0   time: 37.7 s
--- stdout ---
rqa seeds4-8 thresh [0.729 0.583 0.521 0.708 0.625] 0.633 best [0.75  0.562 0.583 0.708 0.688] 0.658
mix thresh [1.    0.979 1.   ] 0.993 | best [1.    0.979 1.   ] 0.993
tsfresh thresh [1.    0.979 1.   ] 0.993 | best [1.    0.979 1.   ] 0.993

```

## finish 

```
Done.
```

## Summary

Built the median-thresholded co-association spectral reading on top of the 30-map vote_links ensemble. Result: no improvement. Two findings: (1) as literally specified — threshold at the median of ALL off-diagonal entries — the method is a complete no-op, because the co-association matrix is >75% exactly zeros (sparse node-link counts), so the median is 0.0 and nothing is zeroed; clustering was bit-identical to the current best on every set tested. (2) The meaningful variant, thresholding at the median of the positive entries, was tested on all five sets over 3-8 seeds: identical accuracy on autocorr/spectr/mix/tsfresh, and on rqa a +0.028 gain on seeds 1-3 reversed to -0.025 on seeds 4-8 (net wash over 8 seeds). Most likely reason (guess, not fully tested): the top-7 spectral subspace already captures the block structure from the strong links, so dropping the weak half adds k-means variance without adding signal; the median tracks the bulk of near-zero entries rather than a true within/between boundary. Did not spend a score call since local evidence shows no gain anywhere.
