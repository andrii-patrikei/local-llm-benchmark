# Child-level majority for test groups

After vote_links produces gtr for training rows and initial gte for test rows, use the child array returned by load() for the test rows. For each test child with 8 segments, compute a majority vote over its 8 assigned groups; if the majority is tied, keep the original vote_links groups for that child. Replace each child's 8 test assignments with the majority group.

Why: All 7 tasks are movement tasks, so a child’s segments are likely to show a common execution profile across tasks. This uses within-child consistency without seeing labels and may reduce noisy segment-level assignments.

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

## run_python Check data shape (tasks per child), time one fold, and compare baseline vs child-majority on one fold

```python
import time
import numpy as np
from movement_lab import load, folds, standardize, hits, vote_links
import som_core
print("som_core:", som_core.lib())

# baseline best method, exactly as in best.py
def _quantile_table(N):
    import math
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
    Qtr = np.empty_like(Ztr); Qte = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def best_cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def majority_cluster(Ztr, Zte, seed, child_te):
    gtr, gte = best_cluster(Ztr, Zte, seed)
    out = gte.copy()
    for c in np.unique(child_te):
        rows = np.where(child_te == c)[0]
        vals, cnts = np.unique(gte[rows], return_counts=True)
        win = vals[cnts == cnts.max()]
        if len(win) == 1:
            out[rows] = win[0]
    return gtr, out

X, y, child = load("autocorr")
names = list(dict.fromkeys(child))
cidx = {n: i for i, n in enumerate(names)}
ci = np.array([cidx[c] for c in child])
print("segments per child:", np.bincount(ci).min(), np.bincount(ci).max())
print("tasks per child (first 3):", [sorted(set(y[ci==i])) for i in range(3)])

# timing on one fold
seed = 1
fl = folds(child, seed, 9)
te = fl[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = best_cluster(Ztr, Zte, seed)
print("one fold time: %.1fs" % (time.time()-t0))
print("baseline acc:", hits(gtr, gte, y[tr], y[te]).mean())
gtr2, gte2 = majority_cluster(Ztr, Zte, seed, ci[te])
print("child-majority acc:", hits(gtr2, gte2, y[tr], y[te]).mean())
# how many distinct groups do children end up with under majority?
print("distinct groups after majority (test):", len(np.unique(gte2)))
```

```
script: scripts/step01.py
exit code: 0   time: 4.31 s
--- stdout ---
som_core: <CDLL '~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_619/libsom_core.so', handle 28de4c60 at 0x74bafaca2270>
segments per child: 8 8
tasks per child (first 3): [[np.int8(1), np.int8(2), np.int8(3), np.int8(4), np.int8(5), np.int8(6), np.int8(7)], [np.int8(1), np.int8(2), np.int8(3), np.int8(4), np.int8(5), np.int8(6), np.int8(7)], [np.int8(1), np.int8(2), np.int8(3), np.int8(4), np.int8(5), np.int8(6), np.int8(7)]]
one fold time: 2.2s
baseline acc: 0.9375
child-majority acc: 0.3125
distinct groups after majority (test): 6

```

## run_python Compare baseline vs child-majority over 45 folds (5 seeds x 9 folds) on autocorr

```python
import numpy as np
from movement_lab import load, folds, standardize, hits
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

def majority_gte(gte, cte):
    out = gte.copy()
    for c in np.unique(cte):
        rows = np.where(cte == c)[0]
        vals, cnts = np.unique(gte[rows], return_counts=True)
        win = vals[cnts == cnts.max()]
        if len(win) == 1:
            out[rows] = win[0]
    return out

X, y, child = load("autocorr")
names = list(dict.fromkeys(child))
cidx = {n: i for i, n in enumerate(names)}
ci = np.array([cidx[c] for c in child])

b_acc, m_acc = [], []
for seed in (1, 2, 3, 4, 5):
    for te in folds(child, seed, 9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        gtr, gte = best.cluster(Ztr, Zte, seed)
        b_acc.append(hits(gtr, gte, y[tr], y[te]).mean())
        m_acc.append(hits(gtr, majority_gte(gte, ci[te]), y[tr], y[te]).mean())
print("baseline  mean acc over 45 folds:", round(float(np.mean(b_acc)), 4))
print("majority  mean acc over 45 folds:", round(float(np.mean(m_acc)), 4))
print("difference:", round(float(np.mean(m_acc) - np.mean(b_acc)), 4))
```

```
script: scripts/step02.py
exit code: 0   time: 87.25 s
--- stdout ---
baseline  mean acc over 45 folds: 0.8986
majority  mean acc over 45 folds: 0.3435
difference: -0.5551

```

## finish 

```
Done.
```

## Summary

Built the child-level majority idea on top of the current best (quantile-normalized vote_links, 30 maps of size 8): after vote_links, each test child's 8 assigned groups are replaced by their majority group (ties keep the originals). Measured on the "autocorr" set over 45 folds (5 seeds x 9 folds): baseline 0.8986, majority 0.3435 — a drop of 0.555, more than 100x the 0.005 noise level, so no scorer call was needed to judge it.

Most likely reason (tested): the premise is wrong for this data. Each child's 8 segments are not repetitions of one task — they are 7 different tasks (crawling recorded twice), so a within-child majority vote collapses a child's diverse, task-spanning assignments into a single group and destroys the task signal; only the crawling double (2/8 rows) could ever survive by chance.

Two structural blockers also make the idea unshippable as specified (untested directly, since the accuracy result is already decisive): cluster(Ztr, Zte, seed) never receives child identities and the scorer runs without data files, so load() cannot align test rows to children; and a majority vote over a child's segments makes one test row's group depend on the other test rows, which violates the scorer's per-row independence rule. I did not rescue it with other ideas, per instructions.
