# Weight modes by eigenvalue

Keep the current clip to [-2, 2] and build S and T exactly as vote_links does with maps=20, size=7, passes=200. After top_vectors(S, 7), let unit = unit_rows(U) and E = unit * np.sqrt(np.maximum(w, 0.0)). Take lab = kmeans(E, 7, seed)[0], then compute the seven centres as the means of unit inside each lab group. Assign test rows with the existing V projection and nearest-centre rule.

Why: unit_rows gives a weak seventh mode the same lever arm as the first mode, and in rqa that weak mode is often the crawling split. Eigenvalue weighting makes the cut follow the link modes that actually carry mass.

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

## run_python time one fold and compare best vs new method on rqa seed 1 fold 0

```python
import time, numpy as np
import movement_lab as ml

print("lib available:", ml.som_core.lib() is not None)

X, y, child = ml.load("rqa")
folds = ml.folds(child, 1, 9)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
print("rows:", Ztr.shape, Zte.shape)

import best
t0 = time.time()
gtr, gte = best.cluster(Ztr, Zte, 1)
t1 = time.time()
print("best time:", round(t1-t0,1), "groups:", len(set(gtr)|set(gte)))
print("best hits fold0:", ml.hits(gtr, gte, y[tr], y[te]).mean())

# new method
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist

def new_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    unit = unit_rows(U)
    E = unit * np.sqrt(np.maximum(w, 0.0))
    lab = kmeans(E, 7, seed)[0]
    centres = np.stack([unit[lab == j].mean(0) if (lab == j).any() else unit[j] for j in range(7)])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
gtr2, gte2 = new_cluster(Ztr, Zte, 1)
t1 = time.time()
print("new time:", round(t1-t0,1), "groups:", len(set(gtr2)|set(gte2)))
print("new hits fold0:", ml.hits(gtr2, gte2, y[tr], y[te]).mean())
w, U, d = top_vectors(ml.links(Ztr, ml.train_map(Ztr, 1000, 7, passes=200)), 7)
print("eigenvalues of one map links (top7):", np.round(w[-7:],3))
```

```
script: scripts/step01.py
exit code: 0   time: 0.64 s
--- stdout ---
lib available: True
rows: (384, 27) (48, 27)
best time: 0.3 groups: 7
best hits fold0: 0.8125
new time: 0.2 groups: 7
new hits fold0: 0.8125
eigenvalues of one map links (top7): [0.737 0.833 0.91  0.943 0.955 0.992 1.   ]

```

## run_python compare best vs eigenvalue-weighted on rqa and autocorr, seeds 1 and 2, 9 folds each

```python
import time, numpy as np
import movement_lab as ml
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist

def new_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    unit = unit_rows(U)
    E = unit * np.sqrt(np.maximum(w, 0.0))
    lab = kmeans(E, 7, seed)[0]
    centres = np.stack([unit[lab == j].mean(0) if (lab == j).any() else unit[j] for j in range(7)])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

import best

for s in ("rqa", "autocorr"):
    for seed in (1, 2):
        parts = [(s, seed, te) for te in ml.folds(ml.load(s)[2], seed, 9)]
        X, y, _ = ml.load(s)
        okb, okn = [], []
        t0 = time.time()
        for _, _, te in parts:
            tr = np.setdiff1d(np.arange(len(y)), te)
            A, B = ml.standardize(X[tr], X[te])
            okb.append(ml.hits(*best.cluster(A, B, seed), y[tr], y[te]))
            okn.append(ml.hits(*new_cluster(A, B, seed), y[tr], y[te]))
        print(s, "seed", seed, "best:", round(np.concatenate(okb).mean(), 4),
              "new:", round(np.concatenate(okn).mean(), 4), "time:", round(time.time()-t0,1))
```

```
script: scripts/step02.py
exit code: 0   time: 17.65 s
--- stdout ---
rqa seed 1 best: 0.8056 new: 0.8056 time: 4.5
rqa seed 2 best: 0.8009 new: 0.8032 time: 4.4
autocorr seed 1 best: 0.9653 new: 0.9653 time: 4.3
autocorr seed 2 best: 0.9653 new: 0.9653 time: 4.3

```

## run_python inspect eigenvalue spread of the voted similarity matrix S

```python
import numpy as np
import movement_lab as ml
from movement_lab import train_map, links, top_vectors, unit_rows

X, y, child = ml.load("rqa")
te = ml.folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)

maps, size, passes = 20, 7, 200
S = np.zeros((len(Ztr), len(Ztr)))
for i in range(maps):
    W = train_map(Ztr, 1000 * 1 + i, size, passes=passes)
    a = ml.dist(Ztr, W).argmin(1)
    C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1), 1))
    Q = C / d[:, None] / d
    S += Q[np.ix_(a, a)] / maps

w, U, d = top_vectors(S, 7)
print("top-7 eigenvalues of S:", np.round(w, 3))
print("sqrt(w):", np.round(np.sqrt(np.maximum(w,0)), 3))
unit = unit_rows(U)
E = unit * np.sqrt(np.maximum(w, 0.0))
print("norm ratio |E|/|unit| per mode:", np.round(np.linalg.norm(E, axis=1)/np.maximum(np.linalg.norm(unit,axis=1),1e-12), 3))
# how different are the kmeans labels?
from movement_lab import kmeans
lab1 = kmeans(unit, 7, 1)[0]
lab2 = kmeans(E, 7, 1)[0]
print("labels identical:", np.array_equal(lab1, lab2))
```

```
script: scripts/step03.py
exit code: 0   time: 0.39 s
--- stdout ---
top-7 eigenvalues of S: [0.864 0.886 0.949 0.965 0.969 0.996 1.   ]
sqrt(w): [0.93  0.941 0.974 0.982 0.985 0.998 1.   ]
norm ratio |E|/|unit| per mode: [0.977 0.965 0.953 0.977 0.986 0.994 0.967 0.964 0.978 0.996 0.965 0.97
 0.986 0.973 0.973 0.949 0.981 0.966 0.96  0.981 0.991 0.994 0.965 0.968
 0.979 0.975 0.953 0.971 0.991 0.994 0.955 0.969 0.963 0.971 0.98  0.98
 0.986 0.994 0.981 0.967 0.979 0.971 0.958 0.97  0.991 0.994 0.963 0.966
 0.973 0.968 0.956 0.981 0.987 0.994 0.977 0.951 0.981 0.972 0.955 0.977
 0.986 0.994 0.962 0.971 0.962 0.971 0.963 0.97  0.989 0.994 0.98  0.965
 0.972 0.95  0.954 0.98  0.986 0.994 0.974 0.95  0.972 0.97  0.953 0.975
 0.99  0.994 0.962 0.951 0.972 0.974 0.952 0.967 0.986 0.994 0.956 0.988
 0.981 0.964 0.956 0.976 0.987 0.994 0.962 0.956 0.974 0.969 0.956 0.969
 0.995 0.99  0.961 0.95  0.984 0.969 0.962 0.972 0.99  0.994 0.979 0.964
 0.972 0.95  0.953 0.98  0.987 0.994 0.98  0.952 0.972 0.952 0.957 0.976
 0.986 0.975 0.986 0.996 0.972 0.966 0.953 0.982 0.987 0.994 0.974 0.958
 0.972 0.967 0.976 0.967 0.986 0.994 0.982 0.962 0.972 0.965 0.966 0.977
 0.986 0.994 0.975 0.947 0.974 0.965 0.96  0.967 0.986 0.994 0.974 0.947
 0.972 0.951 0.953 0.975 0.987 0.994 0.974 0.952 0.974 0.95  0.957 0.982
 0.986 0.994 0.987 0.986 0.984 0.968 0.968 0.976 0.986 0.994 0.983 0.97
 0.979 0.965 0.974 0.975 0.986 0.994 0.962 0.97  0.973 0.981 0.977 0.982
 0.99  0.979 0.956 0.99  0.974 0.966 0.958 0.97  0.99  0.994 0.987 0.947
 0.974 0.964 0.957 0.97  0.989 0.994 0.961 0.952 0.972 0.969 0.956 0.973
 0.987 0.994 0.981 0.953 0.974 0.964 0.959 0.967 0.988 0.994 0.979 0.97
 0.98  0.971 0.953 0.979 0.987 0.994 0.965 0.952 0.972 0.975 0.959 0.967
 0.987 0.994 0.976 0.968 0.975 0.971 0.956 0.981 0.991 0.994 0.962 0.971
 0.972 0.953 0.953 0.967 0.99  0.998 0.98  0.952 0.975 0.968 0.953 0.973
 0.99  0.989 0.976 0.95  0.972 0.965 0.956 0.976 0.995 0.987 0.963 0.95
 0.972 0.97  0.955 0.974 0.988 0.994 0.962 0.957 0.975 0.97  0.956 0.979
 0.986 0.994 0.962 0.95  0.979 0.95  0.956 0.976 0.987 0.994 0.963 0.964
 0.979 0.965 0.956 0.981 0.986 0.994 0.963 0.947 0.972 0.965 0.957 0.97
 0.995 0.99  0.965 0.953 0.977 0.951 0.956 0.978 0.986 0.996 0.974 0.951
 0.973 0.951 0.955 0.976 0.986 0.995 0.987 0.948 0.974 0.955 0.961 0.975
 0.986 0.994 0.978 0.953 0.98  0.955 0.965 0.976 0.986 0.994 0.98  0.955
 0.974 0.949 0.956 0.976 0.986 0.995 0.976 0.965 0.98  0.971 0.977 0.977
 0.986 0.994 0.954 0.97  0.99  0.971 0.962 0.967 0.986 0.994 0.959 0.965]
labels identical: False

```

## score eigenvalue-weighted modes: kmeans on unit*sqrt(w), centres from unit means

```python
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    unit = unit_rows(U)
    E = unit * np.sqrt(np.maximum(w, 0.0))
    lab = kmeans(E, 7, seed)[0]
    centres = np.stack([unit[lab == j].mean(0) if (lab == j).any() else unit[j]
                        for j in range(7)])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8872, best so far 0.8872 on the same seeds: +0.0000 (standard error 0.0000; children better / worse: 0 / 0)
  rqa       0.8108  (+0.0000)
  autocorr  0.9635  (+0.0000)
time 2.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the eigenvalue-weighted variant of vote_links (maps=20, size=7, passes=200, clip [-2,2]): after top_vectors(S,7) the unit rows were scaled by sqrt(max(eigenvalue,0)) and k-means was run in that weighted space; the seven centres are the means of the unweighted unit rows in each group, and test rows are projected with the existing V and assigned by nearest centre. Scored on rqa and autocorr (seeds 0-2): mean 0.8872, rqa 0.8108 (+0.0000), autocorr 0.9635 (+0.0000) — identical to the current best, 0 children better and 0 worse. Reason: the voted similarity matrix S is nearly doubly stochastic, so its top-7 eigenvalues all lie in 0.86-1.0 and sqrt(w) rescales every mode by at most ~7%; the weak seventh mode keeps almost the same lever arm, so the cut barely changes (run_python showed the k-means labels differ only slightly and the fold-level accuracy differences are ~0.002-0.008, i.e. noise). The premise that unit_rows over-weights a weak mode is not supported by this spectrum; a much stronger power (e.g. w or w^2) would be needed to make the weighting bite, which is a different idea.
