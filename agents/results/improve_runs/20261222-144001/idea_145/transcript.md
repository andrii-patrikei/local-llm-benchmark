# Add second-best node votes to link matrix

In the current vote_links, the link matrix C from links() counts only pairs of nodes that are best and second-best for the same row. Extend this: for each map, after finding the best node a and second-best b for each training row, also record the third-best node c. Build a secondary link matrix C2 counting co-occurrence of (b, c) pairs. Then set C_combined = C + 0.3 * C2 before normalizing into Q. This captures weaker 'side character' relationships between nodes that are not the top two but still co-occur, giving the spectral cut more structure to separate crawling from cone shuffle.

Why: The main failure in rqa is that crawling splits into two groups and cone shuffle merges with bench jumping. These are subtle distinctions carried by weak links between nodes that are 3rd-best choices. Adding third-best co-occurrences gives the spectral method more material to find the boundary between these confusable tasks.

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

... [10432 characters cut] ...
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
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

```

## run_python time one fold of the modified vote_links and check groups

```python
import time
import numpy as np
import movement_lab as ml

print("som_core lib:", ml.som_core.lib())

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    n = len(Ztr)
    for i in range(20):
        W = ml.train_map(Ztr, 1000 * seed + i, 7, passes=200)
        Dt, Ds = ml.dist(Ztr, W), ml.dist(Zte, W)
        tt = Dt.argsort(1)[:, :3]
        a, b, c = tt[:, 0], tt[:, 1], tt[:, 2]
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (a, b), 1)
        C2 = np.zeros((len(W), len(W)))
        np.add.at(C2, (b, c), 1)
        C += 0.3 * C2
        C = C + C.T
        C[np.diag_indices_from(C)] += 2.0 * np.bincount(a, minlength=len(W))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(Ds.argmin(1), a)] / 20
    w, U, d = ml.top_vectors(S, ml.GROUPS)
    lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = ml.load("rqa")
folds = ml.folds(child, 1, k=9)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
t0 = time.time()
gtr, gte = cluster(*ml.standardize(X[tr], X[te]), 1)
print("time per fold:", round(time.time() - t0, 1), "s")
print("groups:", len(set(gtr) | set(gte)))
h = ml.hits(gtr, gte, y[tr], y[te])
print("one-fold accuracy:", h.mean())
```

```
script: scripts/step01.py
exit code: 0   time: 1.72 s
--- stdout ---
som_core lib: <CDLL '~/LLMs/local-llm-benchmark/agents/runs/improve/20261222-144001/idea_145/libsom_core.so', handle 40411a20 at 0x70310069e270>
time per fold: 1.6 s
groups: 7
one-fold accuracy: 0.8125

```

## run_python compare best vs third-best-links on rqa and autocorr, seed 1

```python
import time
import numpy as np
import movement_lab as ml

def make(use3):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
        S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
        for i in range(20):
            W = ml.train_map(Ztr, 1000 * seed + i, 7, passes=200)
            Dt, Ds = ml.dist(Ztr, W), ml.dist(Zte, W)
            if use3:
                tt = Dt.argsort(1)[:, :3]
                a, b, c = tt[:, 0], tt[:, 1], tt[:, 2]
                C = np.zeros((len(W), len(W)))
                np.add.at(C, (a, b), 1)
                C2 = np.zeros((len(W), len(W)))
                np.add.at(C2, (b, c), 1)
                C += 0.3 * C2
                C += C.T
            else:
                a, b = ml.links(Ztr, W) and (Dt.argmin(1), np.argsort(Dt, 1)[:, 1])
                C = ml.links(Ztr, W)
            C[np.diag_indices_from(C)] += 2.0 * np.bincount(a, minlength=len(W))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / 20
            T += Q[np.ix_(Ds.argmin(1), a)] / 20
        w, U, d = ml.top_vectors(S, ml.GROUPS)
        lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
        V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
        return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return cluster

for s in ("rqa", "autocorr"):
    X, y, child = ml.load(s)
    for name, cl in (("best", make(False)), ("third", make(True))):
        accs = []
        t0 = time.time()
        for te in ml.folds(child, 1, k=9):
            tr = np.setdiff1d(np.arange(len(y)), te)
            accs.append(ml.hits(*cl(*ml.standardize(X[tr], X[te]), 1), y[tr], y[te]).mean())
        print(s, name, round(float(np.mean(accs)), 4), f"({time.time()-t0:.0f}s)")
```

```
script: scripts/step02.py
exit code: 1   time: 0.18 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261222-144001/idea_145/scripts/step02.py", line 42, in <module>
    accs.append(ml.hits(*cl(*ml.standardize(X[tr], X[te]), 1), y[tr], y[te]).mean())
                         ~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261222-144001/idea_145/scripts/step02.py", line 22, in cluster
    a, b = ml.links(Ztr, W) and (Dt.argmin(1), np.argsort(Dt, 1)[:, 1])
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
ValueError: The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()

```

## run_python compare best vs third-best-links on rqa and autocorr, seed 1

```python
import time
import numpy as np
import movement_lab as ml

def make(use3):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
        S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
        for i in range(20):
            W = ml.train_map(Ztr, 1000 * seed + i, 7, passes=200)
            Dt, Ds = ml.dist(Ztr, W), ml.dist(Zte, W)
            a = Dt.argmin(1)
            if use3:
                tt = Dt.argsort(1)[:, :3]
                b, c = tt[:, 1], tt[:, 2]
                C = np.zeros((len(W), len(W)))
                np.add.at(C, (a, b), 1)
                C2 = np.zeros((len(W), len(W)))
                np.add.at(C2, (b, c), 1)
                C += 0.3 * C2
                C += C.T
            else:
                C = ml.links(Ztr, W)
            C[np.diag_indices_from(C)] += 2.0 * np.bincount(a, minlength=len(W))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / 20
            T += Q[np.ix_(Ds.argmin(1), a)] / 20
        w, U, d = ml.top_vectors(S, ml.GROUPS)
        lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
        V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
        return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return cluster

for s in ("rqa", "autocorr"):
    X, y, child = ml.load(s)
    for name, cl in (("best", make(False)), ("third", make(True))):
        accs = []
        t0 = time.time()
        for te in ml.folds(child, 1, k=9):
            tr = np.setdiff1d(np.arange(len(y)), te)
            accs.append(ml.hits(*cl(*ml.standardize(X[tr], X[te]), 1), y[tr], y[te]).mean())
        print(s, name, round(float(np.mean(accs)), 4), f"({time.time()-t0:.0f}s)")
```

```
script: scripts/step03.py
exit code: 0   time: 63.41 s
--- stdout ---
rqa best 0.8056 (15s)
rqa third 0.8056 (15s)
autocorr best 0.9653 (17s)
autocorr third 0.9653 (17s)

```

## run_python verify C2 is nonzero and how much it changes Q and final groups

```python
import numpy as np
import movement_lab as ml

X, y, child = ml.load("rqa")
te = ml.folds(child, 1, k=9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)

W = ml.train_map(Ztr, 1000, 7, passes=200)
Dt = ml.dist(Ztr, W)
tt = Dt.argsort(1)[:, :3]
a, b, c = tt[:, 0], tt[:, 1], tt[:, 2]
C = np.zeros((49, 49)); np.add.at(C, (a, b), 1)
C2 = np.zeros((49, 49)); np.add.at(C2, (b, c), 1)
print("C sum:", C.sum(), "C2 sum:", C2.sum())
print("overlap of nonzero pairs:", np.count_nonzero((C + C.T > 0) & (C2 + C2.T > 0)))
print("fraction of C2 mass also in C:", ((C + C.T)[(C2 + C2.T) > 0].sum()) / (C2.sum() * 2))

# how much does Q change?
def Q_of(C):
    C = C + C.T
    C[np.diag_indices_from(C)] += 2.0 * np.bincount(a, minlength=49)
    d = np.sqrt(np.maximum(C.sum(1), 1))
    return C / d[:, None] / d
Q0, Q1 = Q_of(C), Q_of(C + 0.3 * C2)
print("mean |Q1-Q0|:", np.abs(Q1 - Q0).mean(), "max:", np.abs(Q1 - Q0).max())

# full comparison of final groups on this fold
def run(use3):
    S, T = np.zeros((len(Ztr),)*2), np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = ml.train_map(Ztr, 1000 * 1 + i, 7, passes=200)
        Dt, Ds = ml.dist(Ztr, W), ml.dist(Zte, W)
        a = Dt.argmin(1)
        if use3:
            tt = Dt.argsort(1)[:, :3]
            C = np.zeros((49, 49)); np.add.at(C, (a, tt[:, 1]), 1)
            C2 = np.zeros((49, 49)); np.add.at(C2, (tt[:, 1], tt[:, 2]), 1)
            C += 0.3 * C2; C += C.T
        else:
            C = ml.links(Ztr, W)
        C[np.diag_indices_from(C)] += 2.0 * np.bincount(a, minlength=49)
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20; T += Q[np.ix_(Ds.argmin(1), a)] / 20
    w, U, d = ml.top_vectors(S, ml.GROUPS)
    lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, 1)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

l0, t0 = run(False)
l1, t1 = run(True)
print("train groups identical:", np.array_equal(l0, l1), " test groups identical:", np.array_equal(t0, t1))
print("acc:", ml.hits(l0, t0, y[tr], y[te]).mean(), ml.hits(l1, t1, y[tr], y[te]).mean())
```

```
script: scripts/step04.py
exit code: 0   time: 3.43 s
--- stdout ---
C sum: 384.0 C2 sum: 384.0
overlap of nonzero pairs: 126
fraction of C2 mass also in C: 0.7916666666666666
mean |Q1-Q0|: 0.0038925894995962174 max: 0.11830985915492953
train groups identical: False  test groups identical: False
acc: 0.8125 0.8125

```

## score vote_links with third-best (b,c) co-occurrences added at weight 0.3 to the link matrix

```python
import numpy as np
import movement_lab as ml


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = ml.train_map(Ztr, 1000 * seed + i, 7, passes=200)
        Dt, Ds = ml.dist(Ztr, W), ml.dist(Zte, W)
        tt = Dt.argsort(1)[:, :3]
        a, b, c = tt[:, 0], tt[:, 1], tt[:, 2]
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (a, b), 1)
        C2 = np.zeros((len(W), len(W)))
        np.add.at(C2, (b, c), 1)
        C += 0.3 * C2
        C += C.T
        C[np.diag_indices_from(C)] += 2.0 * np.bincount(a, minlength=len(W))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(Ds.argmin(1), a)] / 20
    w, U, d = ml.top_vectors(S, ml.GROUPS)
    lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8874, best so far 0.8872 on the same seeds: +0.0003 (standard error 0.0008; children better / worse: 4 / 3)
  rqa       0.8108  (+0.0000)
  autocorr  0.9641  (+0.0006)
time 18.4 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the idea: in the 20-map vote_links (size 7, passes 200, clipped to ±2), each map's link matrix C was extended with a secondary matrix C2 counting (second-best, third-best) node co-occurrences at weight 0.3, before the symmetric normalization into Q and the spectral cut of the 384x384 segment similarity. Verified it is not a silent bug: C2 is nonzero, ~79% of its mass overlaps pairs already in C, mean |Q1-Q0| ~0.004, and the final groups do change. Scores: rqa +0.0000 (0.8108), autocorr +0.0006, mean +0.0003 (SE 0.0008) vs the current best — all far below the 0.005 threshold, i.e. noise, not a win. Local seed-1 check on rqa and autocorr gave exactly equal accuracies too. Conclusion: the idea does not improve the method. Most likely reason (guess, not tested): the third-best co-occurrences mostly duplicate the top-two links (79% overlap) and the resulting perturbation of Q is too small to move the 7-way spectral cut, so crawling/cone-shuffle confusions are untouched; the bottleneck is the weak rqa features, not the link structure.
