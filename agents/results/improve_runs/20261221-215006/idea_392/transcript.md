# Iterated conditional mode on co-association

After vote_links returns gtr (training groups) and gte (test groups), run 3 iterations of iterated conditional mode on the co-association similarity matrix C (the averaged 30-map matrix). For each training row i, reassign gtr[i] to the group with the highest average C-similarity to rows in that group (excluding i itself). Then reassign each test row to the group with highest average C-similarity to training rows in each group. Repeat 3 times.

Why: The spectral k-means reading optimizes a global objective that can be stuck in a local optimum; iterated conditional mode on co-association directly maximizes within-group similarity, which is the quantity the spectral embedding approximates, and may recover rows that k-means misassigned.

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

## run_python test ICM-on-co-association on one feature set, one fold

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, load, standardize

def cluster(Ztr, Zte, seed, iters=3):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps = 30
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

    gs = np.arange(GROUPS)
    gtr = lab.copy()
    for _ in range(iters):
        M = (gtr[:, None] == gs[None, :]).astype(float)
        col = S @ M - S * M                      # exclude self
        A = col / np.maximum(M.sum(0)[None, :] - M, 1.0)
        new = A.argmax(1)
        gtr = np.where(new != gtr, new, gtr)
        Mt = (gtr[:, None] == gs[None, :]).astype(float)
        gte = (T @ Mt / np.maximum(Mt.sum(0)[None, :], 1.0)).argmax(1)
    return gtr, gte

X, y, child = load("autocorr")
names = list(dict.fromkeys(child))
# one fold like score does
from movement_lab import folds
folds_list = folds(child, 1)
te = folds_list[0]
tr = np.setdiff1d(np.arange(len(y)), te)
t0 = time.time()
gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
print("time", round(time.time() - t0, 1), "groups used:", len(set(gtr) | set(gte)))
from movement_lab import hits
print("acc one fold:", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 1   time: 1.94 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_392/scripts/step01.py", line 41, in <module>
    gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
               ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_392/scripts/step01.py", line 25, in cluster
    col = S @ M - S * M                      # exclude self
                  ~~^~~
ValueError: operands could not be broadcast together with shapes (384,384) (384,7) 

```

## run_python fixed ICM: accuracy vs best.py on 3 folds of autocorr

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, folds, hits

def cluster(Ztr, Zte, seed, iters=3):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps = 30
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

    gs = np.arange(GROUPS)
    gtr = lab.copy()
    diag = np.diagonal(S)
    for _ in range(iters):
        M = (gtr[:, None] == gs[None, :]).astype(float)
        col = S @ M - diag[:, None] * M
        A = col / np.maximum(M.sum(0)[None, :] - M, 1.0)
        gtr = A.argmax(1)
        Mt = (gtr[:, None] == gs[None, :]).astype(float)
        gte = (T @ Mt / np.maximum(Mt.sum(0)[None, :], 1.0)).argmax(1)
    return gtr, gte

X, y, child = load("autocorr")
fl = folds(child, 1)
for fold_i in range(3):
    te = fl[fold_i]; tr = np.setdiff1d(np.arange(len(y)), te)
    t0 = time.time()
    gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
    print("fold", fold_i, "time", round(time.time()-t0,1), "groups:", len(set(gtr)|set(gte)),
          "acc:", round(hits(gtr, gte, y[tr], y[te]).mean(), 4))

# compare: same seed, best.py without ICM
import best
for fold_i in range(3):
    te = fl[fold_i]; tr = np.setdiff1d(np.arange(len(y)), te)
    gtr, gte = best.cluster(*standardize(X[tr], X[te]), 1)
    print("best fold", fold_i, "acc:", round(hits(gtr, gte, y[tr], y[te]).mean(), 4))
```

```
script: scripts/step02.py
exit code: 0   time: 11.31 s
--- stdout ---
fold 0 time 1.9 groups: 7 acc: 0.9375
fold 1 time 1.8 groups: 7 acc: 0.9375
fold 2 time 1.8 groups: 7 acc: 0.9583
best fold 0 acc: 0.9375
best fold 1 acc: 0.9375
best fold 2 acc: 0.9583

```

## run_python ICM vs baseline on rqa and tsfresh, 3 folds each

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, folds, hits
import best

def cluster(Ztr, Zte, seed, iters=3):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps = 30
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    if iters == 0:
        return gtr0(lab), gte
    gs = np.arange(GROUPS); gtr = lab.copy(); diag = np.diagonal(S)
    for _ in range(iters):
        M = (gtr[:, None] == gs[None, :]).astype(float)
        A = (S @ M - diag[:, None] * M) / np.maximum(M.sum(0)[None, :] - M, 1.0)
        gtr = A.argmax(1)
        Mt = (gtr[:, None] == gs[None, :]).astype(float)
        gte = (T @ Mt / np.maximum(Mt.sum(0)[None, :], 1.0)).argmax(1)
    return gtr, gte

def gtr0(lab): return lab

for s in ("rqa", "tsfresh"):
    X, y, child = load(s)
    fl = folds(child, 1)
    a_icm, a_base = [], []
    for fold_i in range(3):
        te = fl[fold_i]; tr = np.setdiff1d(np.arange(len(y)), te)
        Z = standardize(X[tr], X[te])
        gtr, gte = cluster(*Z, 1, iters=3)
        a_icm.append(hits(gtr, gte, y[tr], y[te]).mean())
        gtr, gte = best.cluster(*Z, 1)
        a_base.append(hits(gtr, gte, y[tr], y[te]).mean())
    print(s, "ICM:", np.round(a_icm, 3), "base:", np.round(a_base, 3))
```

```
script: scripts/step03.py
exit code: 0   time: 21.41 s
--- stdout ---
rqa ICM: [0.646 0.583 0.646] base: [0.646 0.604 0.646]
tsfresh ICM: [1.    0.958 0.958] base: [1.    0.958 0.958]

```

## score vote_links (30 maps, size 8) + 3 ICM iterations on the co-association matrix for train and test rows

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps = 30
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

    gs = np.arange(GROUPS)
    gtr = lab.copy()
    diag = np.diagonal(S)
    for _ in range(3):
        M = (gtr[:, None] == gs[None, :]).astype(float)
        A = (S @ M - diag[:, None] * M) / np.maximum(M.sum(0)[None, :] - M, 1.0)
        gtr = A.argmax(1)
        Mt = (gtr[:, None] == gs[None, :]).astype(float)
        gte = (T @ Mt / np.maximum(Mt.sum(0)[None, :], 1.0)).argmax(1)
    return gtr, gte
```

```
mean 0.8951, best so far 0.8944 on the same seeds: +0.0007 (standard error 0.0019; children better / worse: 13 / 12)
  rqa       0.6458  (+0.0081)
  autocorr  0.9132  (+0.0069)
  spectr    0.9792  (-0.0023)
  mix       0.9699  (-0.0081)
  tsfresh   0.9676  (-0.0012)
time 31.4 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: vote_links (30 robust maps, size 8, 100 passes) replicated so the 30-map averaged co-association matrices S (train-train) and T (test-train) are kept, then 3 iterations of iterated conditional mode: each training row is reassigned to the group with the highest average S-similarity to its other members (self excluded), each test row to the group with highest average T-similarity to that group's training rows, repeated 3 times, starting from the spectral k-means labels.

Scores (5 sets, 3 seeds): mean 0.8951 vs best 0.8944, +0.0007 with SE 0.0019 (13 children better / 12 worse); per set rqa +0.008, autocorr +0.007, spectr -0.002, mix -0.008, tsfresh -0.001. This is indistinguishable from zero — the idea gives no reliable improvement, so I keep best.py as the answer and do not chase it.

Most likely reason (guess): the co-association matrix S is already strongly block-diagonal by task (30 maps all agree on the same links), so the spectral k-means reading lands at essentially the same optimum that ICM climbs to; row reassignments rarely flip, and when they do flip they are as often wrong as right. ICM maximizes the same quantity k-means on the spectral embedding approximates, so it has little extra signal to exploit here.
