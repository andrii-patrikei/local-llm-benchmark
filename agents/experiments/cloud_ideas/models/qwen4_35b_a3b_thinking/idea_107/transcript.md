# Stiff sheet for vote maps

Keep the current clipping and the vote_links structure with maps=20, size=7, passes=200. Copy the vote_links body into cluster, but for every map use W = train_map(Ztr, 1000*seed+i, size, robust=False, passes=passes) instead of the default robust=True. Leave the S and T construction, top_vectors, kmeans and test projection unchanged.

Why: After each child is compared with itself, the outliers that caused robust clipping are mostly gone. A stiffer Euclidean/full-pull map should transmit the weak rqa task differences to neighboring prototypes instead of damping them at one sd.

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

## run_python time and check the stiff (robust=False) vote_links on rqa

```python
import time, numpy as np
import movement_lab as ml
import som_core
print("lib:", som_core.lib())

def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200, robust=False):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    GROUPS = 7
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, robust=robust, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = ml.top_vectors(S, GROUPS)
    lab, centres = ml.kmeans(unit_rows(U) if False else ml.unit_rows(U), GROUPS, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = ml.load("rqa")
for seed in (1,):
    for te in ml.folds(child, seed, k=9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        A, B = ml.standardize(X[tr], X[te])
        t0 = time.time()
        gtr, gte = cluster(A, B, seed)
        print(seed, len(set(gtr)|set(gte)), round(time.time()-t0,1),
              ml.hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 2.42 s
--- stdout ---
lib: <CDLL '~/LLMs/local-llm-benchmark/agents/runs/idea_race/qwen4_35b_a3b_thinking/idea_107/libsom_core.so', handle 61dbc30 at 0x7966f5faa270>
1 7 0.3 0.7708333333333334
1 7 0.3 0.8333333333333334
1 7 0.3 0.8333333333333334
1 7 0.3 0.7916666666666666
1 7 0.3 0.7916666666666666
1 7 0.3 0.8541666666666666
1 7 0.3 0.75
1 7 0.3 0.7708333333333334
1 7 0.3 0.7916666666666666

```

## run_python compare stiff vs current best on rqa, seeds 1-3

```python
import time, numpy as np
import movement_lab as ml
from best import cluster as best_cluster

X, y, child = ml.load("rqa")
res_b, res_s = [], []
def stiff(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr,-2,2), np.clip(Zte,-2,2)
    S = np.zeros((len(Ztr),len(Ztr))); T = np.zeros((len(Zte),len(Ztr)))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000*seed+i, size, robust=False, passes=passes)
        a, b = ml.dist(Ztr,W).argmin(1), ml.dist(Zte,W).argmin(1)
        C = ml.links(Ztr,W) + np.diag(2.0*np.bincount(a,minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1),1)); Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps; T += Q[np.ix_(b,a)]/maps
    w,U,d = ml.top_vectors(S,7)
    lab,C = ml.kmeans(ml.unit_rows(U),7,seed)
    V = ml.unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d@U/w)
    return lab, ((V[:,None]-C[None])**2).sum(2).argmin(1)

for seed in range(3):
    for te in ml.folds(child, seed, k=9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        A,B = ml.standardize(X[tr],X[te])
        res_b.append(ml.hits(*best_cluster(A,B,seed), y[tr], y[te]).mean())
        res_s.append(ml.hits(*stiff(A,B,seed), y[tr], y[te]).mean())
print("best rqa seed1-3:", round(float(np.mean(res_b)),4))
print("stiff rqa seed1-3:", round(float(np.mean(res_s)),4))
```

```
script: scripts/step02.py
exit code: 0   time: 13.67 s
--- stdout ---
best rqa seed1-3: 0.8032
stiff rqa seed1-3: 0.7894

```

## score vote_links with classical (robust=False) maps for all 20 maps

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, robust=False, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(b, a)] / 20
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8756, best so far 0.8872 on the same seeds: -0.0116 (standard error 0.0042; children better / worse: 8 / 22)
  rqa       0.7870  (-0.0237)
  autocorr  0.9641  (+0.0006)
time 2.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: vote_links copied into cluster() with all 20 short maps trained classically (train_map(..., size=7, passes=200, robust=False)) instead of robustly; clipping at 2 sd, Manhattan links, S/T construction, top_vectors, kmeans and test projection unchanged. Result: mean 0.8756 vs best 0.8872 (rqa 0.7870, -0.0237; autocorr 0.9641, +0.0006) — clearly worse on the weak set, neutral on the strong one. Local check on rqa (seeds 1-3) agreed: 0.789 vs 0.803. Reason (not fully tested): the classical Euclidean map with a full pull lets large feature values drag the prototypes, so a few extreme segments dominate the winner/second-best links; the Manhattan winner plus one-sd clipping is what makes the voting robust on the weak rqa features. Not rescued further, as instructed.
