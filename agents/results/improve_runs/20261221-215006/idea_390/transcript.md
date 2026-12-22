# Average task-feature distance profiles

For each training row, compute its median distance to every other training row within each current group using Manhattan distance. Reassign each row once to the group with the smallest ratio of its median within-group distance to the other groups' median distances, then freeze these labels and retain the existing test-placement procedure.

Why: This uses a robust within-group distance profile rather than centroids or local neighbour moves, which were already tested. It targets globally misplaced rows while leaving the successful map ensemble intact.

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

## run_python Test the median-distance reassignment on one feature set, first folds

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, hits, vote_links, dist, name_groups


def best_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)


def profiles(Z, gtr, groups):
    """M[i, g] = median Manhattan distance from row i to the other rows of group g."""
    n = len(Z)
    D = dist(Z, Z)
    M = np.full((n, len(groups)), np.inf)
    for gi in range(len(groups)):
        idx = np.where(gtr == groups[gi])[0]
        pos = {int(r): p for p, r in enumerate(idx)}
        for i in idx:
            M[int(i), gi] = np.median(np.delete(D[int(i), idx], pos[int(i)]))
        others = np.setdiff1d(np.arange(n), idx)
        if len(others):
            M[others, gi] = np.median(D[np.ix_(others, idx)], axis=1)
    return M


def refine(gtr, Z):
    groups = np.unique(gtr)
    M = profiles(Z, gtr, groups)
    base = np.array([np.median(M[gtr == g, gi]) for gi, g in enumerate(groups)])
    fin = np.isfinite(base)
    glob = float(np.median(M[np.isfinite(M)])) if np.isfinite(M).any() else 1.0
    base = np.where(fin, base, glob)
    R = M / base
    return groups[R.argmin(1)], groups, base


X, y, child = load("autocorr")
fl = folds(child, 1, 9)
for fi in (0, 1, 2):
    te = fl[fi]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    t0 = time.time()
    gtr0, gte0 = best_cluster(Ztr, Zte, 1)
    tb = time.time() - t0
    h0 = hits(gtr0, gte0, y[tr], y[te]).mean()
    gtrA, groupsA, baseA = refine(gtr0, Ztr)
    moved = int((gtrA != gtr0).sum())
    n0, nA = name_groups(gtr0, y[tr]), name_groups(gtrA, y[tr])
    sizes = [int((gtrA == g).sum()) for g in groupsA]
    hB = hits(gtrA, gte0, y[tr], y[te]).mean()
    Mt = np.empty((len(Zte), len(groupsA)))
    for gi in range(len(groupsA)):
        idx = np.where(gtrA == groupsA[gi])[0]
        Mt[:, gi] = np.median(dist(Zte, Ztr[idx]), axis=1)
    gteA = groupsA[(Mt / baseA).argmin(1)]
    hA = hits(gtrA, gteA, y[tr], y[te]).mean()
    print(f"fold {fi}: best {tb:.1f}s h={h0:.3f} | moved={moved} namechg={int((n0 != nA).sum())} sizes={sizes} | B h={hB:.3f} | A h={hA:.3f}")
    if tb > 10:
        break

```

```
script: scripts/step01.py
exit code: 0   time: 5.68 s
--- stdout ---
fold 0: best 1.9s h=0.938 | moved=19 namechg=0 sizes=[77, 63, 55, 49, 42, 33, 65] | B h=0.938 | A h=0.875
fold 1: best 1.8s h=0.938 | moved=25 namechg=0 sizes=[54, 48, 42, 69, 33, 72, 66] | B h=0.938 | A h=0.896
fold 2: best 1.8s h=0.958 | moved=24 namechg=0 sizes=[50, 43, 70, 48, 65, 31, 77] | B h=0.958 | A h=0.896

```

## run_python Check whether the median-distance reassignment ever changes group names across the five feature sets

```python
import numpy as np
from movement_lab import load, standardize, folds, hits, vote_links, dist, name_groups


def best_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)


def profiles(Z, gtr, groups):
    n = len(Z)
    D = dist(Z, Z)
    M = np.full((n, len(groups)), np.inf)
    for gi in range(len(groups)):
        idx = np.where(gtr == groups[gi])[0]
        pos = {int(r): p for p, r in enumerate(idx)}
        for i in idx:
            M[int(i), gi] = np.median(np.delete(D[int(i), idx], pos[int(i)]))
        others = np.setdiff1d(np.arange(n), idx)
        if len(others):
            M[others, gi] = np.median(D[np.ix_(others, idx)], axis=1)
    return M


for s in ("rqa", "autocorr", "spectr", "mix", "tsfresh"):
    X, y, child = load(s)
    fl = folds(child, 1, 9)
    mv = ch = mvp = chp = 0
    for fi in range(3):
        te = fl[fi]
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        Ztr = np.clip(Ztr, -3, 3)
        gtr0, gte0 = best_cluster(Ztr, Zte, 1)
        groups = np.unique(gtr0)
        M = profiles(Ztr, gtr0, groups)
        base = np.array([np.median(M[gtr0 == g, gi]) for gi, g in enumerate(groups)])
        fin = np.isfinite(base)
        glob = float(np.median(M[np.isfinite(M)])) if np.isfinite(M).any() else 1.0
        base = np.where(fin, base, glob)
        gA = groups[(M / base).argmin(1)]
        gP = groups[M.argmin(1)]
        n0 = name_groups(gtr0, y[tr])
        mv += int((gA != gtr0).sum())
        ch += int((name_groups(gA, y[tr]) != n0).sum())
        mvp += int((gP != gtr0).sum())
        chp += int((name_groups(gP, y[tr]) != n0).sum())
    print(f"{s}: ratio moved/fold={mv/3:.1f} namechg/fold={ch/3:.2f} | plain moved/fold={mvp/3:.1f} namechg/fold={chp/3:.2f}")

```

```
script: scripts/step02.py
exit code: 0   time: 26.93 s
--- stdout ---
rqa: ratio moved/fold=58.0 namechg/fold=0.33 | plain moved/fold=59.7 namechg/fold=0.00
autocorr: ratio moved/fold=22.7 namechg/fold=0.00 | plain moved/fold=39.3 namechg/fold=0.00
spectr: ratio moved/fold=10.7 namechg/fold=0.00 | plain moved/fold=6.3 namechg/fold=0.00
mix: ratio moved/fold=9.3 namechg/fold=0.00 | plain moved/fold=9.0 namechg/fold=0.00
tsfresh: ratio moved/fold=6.3 namechg/fold=0.00 | plain moved/fold=8.0 namechg/fold=0.00

```

## score Median-distance ratio reassignment of training rows, vote_links test placement kept

```python
import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    # median Manhattan distance of every training row to the other rows of each group
    groups = np.unique(gtr)
    n = len(Ztr)
    D = dist(Ztr, Ztr)
    M = np.full((n, len(groups)), np.inf)
    for gi in range(len(groups)):
        idx = np.where(gtr == groups[gi])[0]
        pos = {int(r): p for p, r in enumerate(idx)}
        for i in idx:
            M[int(i), gi] = np.median(np.delete(D[int(i), idx], pos[int(i)]))
        others = np.setdiff1d(np.arange(n), idx)
        if len(others):
            M[others, gi] = np.median(D[np.ix_(others, idx)], axis=1)
    # ratio of the within-group median distance to the group's own median distance
    base = np.array([np.median(M[gtr == g, gi]) for gi, g in enumerate(groups)])
    fin = np.isfinite(base)
    glob = float(np.median(M[np.isfinite(M)])) if np.isfinite(M).any() else 1.0
    base = np.where(fin, base, glob)
    gtr = groups[(M / base).argmin(1)]
    return gtr, gte

```

```
mean 0.8944, best so far 0.8944 on the same seeds: +0.0000 (standard error 0.0000; children better / worse: 0 / 0)
  rqa       0.6377  (+0.0000)
  autocorr  0.9062  (+0.0000)
  spectr    0.9815  (+0.0000)
  mix       0.9780  (+0.0000)
  tsfresh   0.9688  (+0.0000)
time 31.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the current best (vote_links, 30 maps, size 8, clipped at 3 sd) plus one extra step — for every training row, the median Manhattan distance to the other rows of each current group, normalized by the group's own median within-group distance, and each row reassigned once to the group with the smallest ratio; vote_links' test placement kept.

Scores: mean 0.8944, exactly the best method (+0.0000 on all five sets, 0/7 children better or worse). Diagnostics: the reassignment moves 6–58 rows per fold (most on the weak rqa set), but changes a group's majority task in only ~0.3 folds on rqa and never on the other four sets — and the scorer's accuracy depends only on group names plus the unchanged test placement, so the result is identical. A second variant that also re-placed test rows by the median-distance ratio was clearly worse (autocorr folds 0.875–0.896 vs 0.938–0.958 for the map ensemble), so it was not pursued.

Most likely reason: the map-ensemble groups are already tightly aligned with the tasks, so a global within-group median-distance profile only confirms the existing assignment for almost every row; it moves rows that are already in the right group and never flips a group's majority. Guess: the ratio normalization makes the rule even more conservative — a plain argmin of the median distance moved a similar number of rows (6–60 per fold) and likewise never changed a name, so the failure is in the signal, not the normalization.
