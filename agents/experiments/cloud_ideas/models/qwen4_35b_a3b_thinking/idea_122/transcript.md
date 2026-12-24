# Trim map-specific outliers

Keep np.clip and the vote_links loop with maps=20, size=7, passes=200. Copy the body, but instead of S+=Q[np.ix_(a,a)]/maps and T+=Q[np.ix_(b,a)]/maps, append A_i=Q[np.ix_(a,a)] and B_i=Q[np.ix_(b,a)] for each map. After the loop, stack A=np.stack(A_i) and B=np.stack(B_i); for each entry, sort the 20 map values along axis 0, drop the 3 smallest and 3 largest, and store the mean of the remaining 14 values as S and T. Then use these S and T in the existing top_vectors(S,7), kmeans, and V projection.

Why: Weak rqa maps disagree about crawling and about the cone/bench boundary. A trimmed consensus keeps the shared co-membership signal and cuts map-specific loud partitions, rather than averaging them into the final story.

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

## run_python Check trimmed consensus runs and compare to baseline on rqa seed 1 fold 0

```python
import numpy as np, time
from movement_lab import load, standardize, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, hits, folds

def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200, drop=3):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    A_i, B_i = [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        A_i.append(Q[np.ix_(a, a)])
        B_i.append(Q[np.ix_(b, a)])
    def trim(M):
        Ms = np.sort(np.stack(M), axis=0)
        return Ms[drop:len(Ms)-drop].mean(0)
    S, T = trim(A_i), trim(B_i)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("rqa")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time()-t0, "groups", len(set(gtr)|set(gte)))
print("acc", hits(gtr, gte, y[tr], y[te]))

# baseline comparison
from movement_lab import vote_links
t0 = time.time()
gtr2, gte2 = vote_links(Ztr, Zte, 1, maps=20, size=7, passes=200)
print("baseline time", time.time()-t0, "acc", hits(gtr2, gte2, y[tr], y[te]))
```

```
script: scripts/step01.py
exit code: 0   time: 0.65 s
--- stdout ---
time 0.32522010803222656 groups 7
acc [ True  True False  True  True  True False  True  True  True False  True
  True  True False  True  True  True  True  True  True  True False  True
  True  True  True  True  True  True False False  True  True  True  True
  True  True False  True  True  True  True  True  True  True False  True]
baseline time 0.2454230785369873 acc [False  True False  True  True  True False  True  True  True False  True
  True  True False  True  True  True  True  True  True False False  True
  True  True  True  True  True  True False False  True  True  True  True
  True  True False  True  True  True  True  True  True  True False  True]

```

## run_python Compare trimmed vs baseline on rqa and autocorr across 2 seeds x folds

```python
import numpy as np
from movement_lab import load, standardize, hits, folds
exec(open('scripts/step01.py').read().split('# baseline')[0]) if False else None

def cluster_trim(Ztr, Zte, seed, maps=20, size=7, passes=200, drop=3):
    from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    A_i, B_i = [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        A_i.append(Q[np.ix_(a, a)]); B_i.append(Q[np.ix_(b, a)])
    def trim(M):
        Ms = np.sort(np.stack(M), axis=0)
        return Ms[drop:len(Ms)-drop].mean(0)
    S, T = trim(A_i), trim(B_i)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

from movement_lab import vote_links
for s in ("rqa","autocorr"):
    X, y, child = load(s)
    acc_t, acc_b = [], []
    for seed in (1,2):
        for te in folds(child, seed, 9):
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            acc_t.append(hits(*cluster_trim(Ztr, Zte, seed), y[tr], y[te]).mean())
            acc_b.append(hits(*vote_links(np.clip(Ztr,-2,2), np.clip(Zte,-2,2), seed, maps=20, size=7, passes=200), y[tr], y[te]).mean())
    print(s, "trim", np.mean(acc_t), "base", np.mean(acc_b))
```

```
script: scripts/step02.py
exit code: 0   time: 18.4 s
--- stdout ---
rqa trim 0.7997685185185186 base 0.8032407407407408
autocorr trim 0.9641203703703702 base 0.9652777777777776

```

## score Trimmed consensus: per-entry sort over 20 maps, drop 3 lowest/highest, mean of remaining 14, instead of plain average in vote_links

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200, drop=3):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    A_i, B_i = [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        A_i.append(Q[np.ix_(a, a)])
        B_i.append(Q[np.ix_(b, a)])

    def trim(M):
        Ms = np.sort(np.stack(M), axis=0)
        return Ms[drop:len(Ms) - drop].mean(0)

    S, T = trim(A_i), trim(B_i)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8880, best so far 0.8872 on the same seeds: +0.0009 (standard error 0.0010; children better / worse: 5 / 2)
  rqa       0.8131  (+0.0023)
  autocorr  0.9630  (-0.0006)
time 2.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the trimmed-consensus version of vote_links: instead of averaging the 20 map co-membership matrices S and T entrywise, I stacked all 20 per-map Q matrices and, for each entry, sorted across maps, dropped the 3 smallest and 3 largest, and averaged the remaining 14 (keeping the clip to ±2, maps=20, size=7, passes=200, top_vectors/kmeans/V-projection unchanged). Runs fast and gives 7 groups. The fixed scorer says mean 0.8880 vs best 0.8872 (+0.0009, standard error 0.0010): rqa +0.0023, autocorr -0.0006 — a difference below the 0.005 threshold, so no meaningful gain. Most likely reason (guess): the link matrices are already normalized and heavily shared across maps, so extreme values are few and mild; trimming removes almost as much genuine shared signal as map-specific noise, leaving the consensus essentially unchanged. The idea is neutral, not a win; not rescued further.
