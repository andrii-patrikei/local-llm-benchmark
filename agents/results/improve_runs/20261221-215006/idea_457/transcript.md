# Top-k sparsified spectral graph

After vote_links returns training groups gtr, reconstruct the averaged co-association matrix C. For each row, keep only the top 35 highest C values, set the rest to zero, symmetrize by taking the elementwise maximum, row-normalize, and run the existing spectral 7-group reading on this sparsified matrix. Place test rows by assigning each row to the spectral group of its nearest training row in the clipped feature space.

Why: The 7 tasks occupy roughly 55–75 training rows each, so 35 strong neighbors is enough local evidence. Removing weak links should reduce between-task bridges and child-specific noise without discarding strong task structure.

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

## run_python Check the top-k sparsified spectral method runs, timing, group count, one feature set

```python
import time
import numpy as np
import movement_lab as ml

print("som_core compiled:", ml.som_core.lib() is not None)

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, k=35):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    # reconstruct the averaged co-association over the ensemble of maps (as in vote_links)
    S = np.zeros((len(Ztr), len(Ztr)))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = ml.dist(Ztr, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
    # top-k sparsify, symmetrize by max, row-normalize
    idx = np.argsort(-S, axis=1)[:, :k]
    Sp = np.zeros_like(S)
    np.put_along_axis(Sp, idx, np.take_along_axis(S, idx, 1), 1)
    Sp = np.maximum(Sp, Sp.T)
    Sp /= np.maximum(Sp.sum(1, keepdims=True), 1e-12)
    # spectral 7-group reading
    w, U, d = ml.top_vectors(Sp, ml.GROUPS)
    lab, _ = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    # test rows: nearest training row in clipped feature space
    gte = lab[ml.dist(Zte, Ztr).argmin(1)]
    return lab, gte

for name in ("autocorr",):
    X, y, child = ml.load(name)
    folds = ml.folds(child, 1, 9)
    for f in range(3):
        te = folds[f]
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        t0 = time.time()
        gtr, gte = cluster(Ztr, Zte, 1)
        print(name, "fold", f, "time %.1fs" % (time.time() - t0),
              "ntr_groups", len(set(gtr.tolist())), "nte_groups", len(set(gte.tolist())),
              "acc %.3f" % ml.hits(gtr, gte, y[tr], y[te]))

```

```
script: scripts/step01.py
exit code: 1   time: 2.01 s
--- stdout ---
som_core compiled: True

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_457/scripts/step01.py", line 42, in <module>
    "acc %.3f" % ml.hits(gtr, gte, y[tr], y[te]))
    ~~~~~~~~~~~^~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
TypeError: only 0-dimensional arrays can be converted to Python scalars

```

## run_python Verify method runs, timing, group count, and compare with current best on 3 folds of autocorr

```python
import time
import numpy as np
import movement_lab as ml

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, k=35):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = ml.dist(Ztr, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
    idx = np.argsort(-S, axis=1)[:, :k]
    Sp = np.zeros_like(S)
    np.put_along_axis(Sp, idx, np.take_along_axis(S, idx, 1), 1)
    Sp = np.maximum(Sp, Sp.T)
    Sp /= np.maximum(Sp.sum(1, keepdims=True), 1e-12)
    w, U, d = ml.top_vectors(Sp, ml.GROUPS)
    lab, _ = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    gte = lab[ml.dist(Zte, Ztr).argmin(1)]
    return lab, gte

X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1, 9)
for f in range(3):
    te = folds[f]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = ml.standardize(X[tr], X[te])
    t0 = time.time()
    gtr, gte = cluster(Ztr, Zte, 1)
    print("fold", f, "time %.1fs" % (time.time() - t0),
          "ntr_groups", len(set(gtr.tolist())), "nte_groups", len(set(gte.tolist())),
          "acc %.3f" % float(np.mean(ml.hits(gtr, gte, y[tr], y[te]))))

# reference: current best on the same folds
t0 = time.time()
accs = []
for f in range(3):
    te = folds[f]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = ml.standardize(X[tr], X[te])
    gtr, gte = ml.vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100)
    accs.append(float(np.mean(ml.hits(gtr, gte, y[tr], y[te]))))
print("vote_links best accs", accs, "mean %.3f" % np.mean(accs), "time %.1fs" % (time.time() - t0))

```

```
script: scripts/step02.py
exit code: 0   time: 10.96 s
--- stdout ---
fold 0 time 1.9s ntr_groups 7 nte_groups 7 acc 0.896
fold 1 time 1.8s ntr_groups 7 nte_groups 7 acc 0.917
fold 2 time 1.8s ntr_groups 7 nte_groups 7 acc 0.958
vote_links best accs [0.9375, 0.9375, 0.9583333333333334] mean 0.944 time 5.4s

```

## run_python Compare top-k sparsified spectral vs current best on all five feature sets, seed 1, 3 folds

```python
import time
import numpy as np
import movement_lab as ml

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, k=35):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = ml.dist(Ztr, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
    idx = np.argsort(-S, axis=1)[:, :k]
    Sp = np.zeros_like(S)
    np.put_along_axis(Sp, idx, np.take_along_axis(S, idx, 1), 1)
    Sp = np.maximum(Sp, Sp.T)
    Sp /= np.maximum(Sp.sum(1, keepdims=True), 1e-12)
    w, U, d = ml.top_vectors(Sp, ml.GROUPS)
    lab, _ = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    gte = lab[ml.dist(Zte, Ztr).argmin(1)]
    return lab, gte

tot_new, tot_best = [], []
for name in ml.SETS:
    X, y, child = ml.load(name)
    folds = ml.folds(child, 1, 9)
    an, ab = [], []
    t0 = time.time()
    for f in range(3):
        te = folds[f]
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        gtr, gte = cluster(Ztr, Zte, 1)
        an.append(float(np.mean(ml.hits(gtr, gte, y[tr], y[te]))))
        gtr, gte = ml.vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100)
        ab.append(float(np.mean(ml.hits(gtr, gte, y[tr], y[te]))))
    tot_new.append(np.mean(an)); tot_best.append(np.mean(ab))
    print("%-9s new %s mean %.3f | best %s mean %.3f | %.0fs" %
          (name, np.round(an, 3), np.mean(an), np.round(ab, 3), np.mean(ab), time.time() - t0))
print("overall new %.4f  best %.4f" % (np.mean(tot_new), np.mean(tot_best)))

```

```
script: scripts/step03.py
exit code: 0   time: 52.07 s
--- stdout ---
rqa       new [0.625 0.729 0.604] mean 0.653 | best [0.646 0.646 0.646] mean 0.646 | 10s
autocorr  new [0.896 0.917 0.958] mean 0.924 | best [0.938 0.938 0.958] mean 0.944 | 11s
spectr    new [0.979 0.979 0.979] mean 0.979 | best [1.    0.979 1.   ] mean 0.993 | 10s
mix       new [1.    0.938 0.979] mean 0.972 | best [1.    0.958 0.979] mean 0.979 | 10s
tsfresh   new [0.979 0.958 0.958] mean 0.965 | best [0.979 0.958 0.958] mean 0.965 | 11s
overall new 0.8986  best 0.9056

```

## score Top-35 sparsified ensemble co-association, spectral 7-group reading, test rows by nearest training row

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, k=35):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    # averaged co-association over the ensemble of short robust maps (as vote_links builds it)
    S = np.zeros((len(Ztr), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
    # top-k sparsify, symmetrize by elementwise max, row-normalize
    idx = np.argsort(-S, axis=1)[:, :k]
    Sp = np.zeros_like(S)
    np.put_along_axis(Sp, idx, np.take_along_axis(S, idx, 1), 1)
    Sp = np.maximum(Sp, Sp.T)
    Sp /= np.maximum(Sp.sum(1, keepdims=True), 1e-12)
    # spectral 7-group reading of the sparsified graph
    w, U, d = top_vectors(Sp, GROUPS)
    lab, _ = kmeans(unit_rows(U), GROUPS, seed)
    # test rows: group of the nearest training row in the clipped feature space
    gte = lab[dist(Zte, Ztr).argmin(1)]
    return lab, gte

```

```
mean 0.8912, best so far 0.8944 on the same seeds: -0.0032 (standard error 0.0039; children better / worse: 18 / 25)
  rqa       0.6470  (+0.0093)
  autocorr  0.8935  (-0.0127)
  spectr    0.9769  (-0.0046)
  mix       0.9734  (-0.0046)
  tsfresh   0.9653  (-0.0035)
time 22.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: after clipping features to 3 sd, reconstructed the averaged co-association matrix S over 30 short robust maps (same ensemble vote_links builds, rebuilt with train_map/links), kept only the top-35 values per row, symmetrized by elementwise max, row-normalized, ran the spectral 7-group reading (top_vectors + kmeans), and assigned each test row to the group of its nearest training row (Manhattan) in the clipped feature space.

Scores (5 sets, same seeds): mean 0.8912 vs current best 0.8944, i.e. -0.0032 +/- 0.0039 — within seed noise, slightly worse. Per set: rqa +0.009 (better), autocorr -0.013, spectr -0.005, mix -0.005, tsfresh -0.004 (all slightly worse). 18/25 children better/worse. Local 3-fold checks on all five sets agreed (0.899 vs 0.906).

Conclusion: the top-k sparsified spectral graph did not beat the current best. Most likely reason: replacing vote_links' map-ensemble test embedding (which averages the 30 maps' link matrices to place test rows robustly) with a nearest-neighbour assignment to pseudo-labelled training rows throws away that averaging and is sensitive to the heavy-tailed features; the sparsification to 35 links additionally cuts some genuine between-task bridges (guess — not tested separately). The rqa improvement suggests sparsification can help the weakest feature set, but not enough to lift the mean.
