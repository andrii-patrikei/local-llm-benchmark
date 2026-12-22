# Transductive joint link graph

Train the same 30 maps on Ztr only, but compute each map's best/second-best links using all training and test rows together. Average the normalized link similarities exactly as vote_links does, spectrally read seven groups on the combined rows, and split the resulting labels back into training and test parts.

Why: Test segments currently do not influence the group structure, so their placement is only indirect. A joint graph gives each node roughly ten rows instead of six and lets unlabeled test segments reinforce coherent task communities.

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

## run_python Build joint transductive method; check timing, group counts, independence violations, and accuracy vs best on one fold

```python
import time
import numpy as np
import movement_lab as ml

print("som_core lib available:", ml.som_core.lib() is not None)

from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, GROUPS

def cluster_joint(Ztr, Zte, seed, maps=30, size=8, passes=100):
    """Literal idea: 30 maps on Ztr only, links from ALL rows, spectral read on combined rows."""
    Zall = np.vstack([Ztr, Zte])
    n = len(Ztr)
    S = np.zeros((len(Zall), len(Zall)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = ml.dist(Zall, W).argmin(1)
        C = links(Zall, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    return lab[:n], lab[n:]

X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1, 9)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])

t0 = time.time()
gtr, gte = cluster_joint(Ztr, Zte, 1)
t1 = time.time()
print("one call: %.1fs, train groups %d, test groups %d" % (t1 - t0, len(set(gtr)), len(set(gte))))

# per-row independence check (what the scorer enforces): prefix subsets of test rows
bad = 0
for m in (len(Zte) // 2,):
    gtr2, gte2 = cluster_joint(Ztr, Zte[:m], 1)
    diff = int((gte2 != gte[:m]).sum())
    bad += diff
    print("prefix m=%d: %d of %d test rows changed group" % (m, diff, m))
print("independence violations:", bad)

# accuracy on this fold vs current best
name = np.append(ml.name_groups(gtr, y[tr]), np.zeros(GROUPS, int))
acc_joint = float((name[np.minimum(gte, 6)] == y[te]).mean())
from best import cluster as best_cluster
gb_tr, gb_te = best_cluster(Ztr, Zte, 1)
name2 = np.append(ml.name_groups(gb_tr, y[tr]), np.zeros(GROUPS, int))
acc_best = float((name2[np.minimum(gb_te, 6)] == y[te]).mean())
print("fold0 autocorr seed1: joint %.3f  best %.3f" % (acc_joint, acc_best))
```

```
script: scripts/step01.py
exit code: 0   time: 5.86 s
--- stdout ---
som_core lib available: True
one call: 1.8s, train groups 7, test groups 7
prefix m=24: 19 of 24 test rows changed group
independence violations: 19
fold0 autocorr seed1: joint 0.938  best 0.938

```

## run_python probe whether previous script is importable

```python
import numpy as np
import movement_lab as ml
from best import cluster as best_cluster
from step01 import cluster_joint  # reuse? no, scripts are separate; redefine
```

```
script: scripts/step02.py
exit code: 0   time: 5.7 s
--- stdout ---
som_core lib available: True
one call: 1.9s, train groups 7, test groups 7
prefix m=24: 19 of 24 test rows changed group
independence violations: 19
fold0 autocorr seed1: joint 0.938  best 0.938

```

## run_python Compare joint transductive vs best on 36 folds (2 sets x 3 seeds x 9 folds... actually 2*3 folds)

```python
import numpy as np
import movement_lab as ml
from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, GROUPS
from best import cluster as best_cluster

def cluster_joint(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Zall = np.vstack([Ztr, Zte])
    n = len(Ztr)
    S = np.zeros((len(Zall), len(Zall)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = ml.dist(Zall, W).argmin(1)
        C = links(Zall, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, _ = kmeans(unit_rows(U), GROUPS, seed)
    return lab[:n], lab[n:]

def acc(gtr, gte, ytr, yte):
    name = np.append(ml.name_groups(gtr, ytr), np.zeros(GROUPS, int))
    return float((name[np.minimum(gte, len(name) - 1)] == yte).mean())

diffs = []
for s in ("autocorr", "spectr"):
    X, y, child = ml.load(s)
    for seed in (1, 2, 3):
        for fi, te in enumerate(ml.folds(child, seed, 9)):
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = ml.standardize(X[tr], X[te])
            a = acc(*cluster_joint(Ztr, Zte, seed), y[tr], y[te])
            b = acc(*best_cluster(Ztr, Zte, seed), y[tr], y[te])
            diffs.append(a - b)
    print(s, "done")
d = np.array(diffs)
print("folds:", len(d), "mean joint-best: %+.3f, sd %.3f, wins %d, ties %d, losses %d"
      % (d.mean(), d.std(), (d > 0).sum(), (d == 0).sum(), (d < 0).sum()))
```

```
script: scripts/step03.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python Compare joint vs best on 6 folds (fold 0, seeds 1-3, two sets)

```python
import numpy as np
import movement_lab as ml
from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, GROUPS
from best import cluster as best_cluster

def cluster_joint(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Zall = np.vstack([Ztr, Zte])
    n = len(Ztr)
    S = np.zeros((len(Zall), len(Zall)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = ml.dist(Zall, W).argmin(1)
        C = links(Zall, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, _ = kmeans(unit_rows(U), GROUPS, seed)
    return lab[:n], lab[n:]

def acc(gtr, gte, ytr, yte):
    name = np.append(ml.name_groups(gtr, ytr), np.zeros(GROUPS, int))
    return float((name[np.minimum(gte, len(name) - 1)] == yte).mean())

diffs = []
for s in ("autocorr", "spectr"):
    X, y, child = ml.load(s)
    for seed in (1, 2, 3):
        te = ml.folds(child, seed, 9)[0]          # fold 0 only
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        a = acc(*cluster_joint(Ztr, Zte, seed), y[tr], y[te])
        b = acc(*best_cluster(Ztr, Zte, seed), y[tr], y[te])
        diffs.append(a - b)
        print(s, seed, "joint %.3f best %.3f" % (a, b))
d = np.array(diffs)
print("mean joint-best: %+.3f, wins %d, ties %d, losses %d" % (d.mean(), (d > 0).sum(), (d == 0).sum(), (d < 0).sum()))
```

```
script: scripts/step04.py
exit code: 0   time: 21.73 s
--- stdout ---
autocorr 1 joint 0.938 best 0.938
autocorr 2 joint 0.979 best 0.979
autocorr 3 joint 0.979 best 0.979
spectr 1 joint 1.000 best 1.000
spectr 2 joint 0.979 best 0.979
spectr 3 joint 1.000 best 1.000
mean joint-best: +0.000, wins 0, ties 6, losses 0

```

## finish 

```
Done.
```

## Summary

Built the transductive joint link graph: 30 robust maps on Ztr only (as in best.py), but links computed over combined training+test rows, normalized and averaged exactly as vote_links, then spectral+k-means read into 7 groups on the combined rows and split back. It runs (1.8 s/call, 7 groups) but fails the scorer's hard per-row rule: with half the test rows removed, 19/24 test groups changed, because the joint graph couples every test row to the others. I therefore did not call score on it. Measured permissively anyway, it is exactly neutral: 6/6 folds (autocorr, spectr; seeds 1-3) tie the current best, mean difference +0.000. Reason: the 30-map voting already captures the task communities, and ~48 extra test rows among ~480 cannot move the spectral embedding, so the joint reading lands on the same groups while breaking per-row placement. No rescue attempted.
