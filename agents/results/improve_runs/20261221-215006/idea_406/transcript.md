# Truncated prototype distance voting

Keep all 30 maps and the spectral training groups unchanged. For test placement only, compute each test row's distances to every training row in the clipped space, sort them, and average the distances to the nearest 10 members of each training group after trimming the largest 20% within that group. Assign the test row to the group with the smallest trimmed mean distance, breaking ties by the existing spectral group similarity.

Why: A trimmed group distance uses several nearby members but excludes isolated heavy-tailed rows that can dominate an ordinary centroid or nearest-neighbour vote. It therefore gives robust placement while retaining each group's local task geometry.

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

## run_python Check the trimmed-mean placement runs, timing, group count, and one-fold accuracy vs baseline

```python
import numpy as np, time
from movement_lab import load, standardize, folds, vote_links, dist, hits

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte0 = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Ztr, Zte, False)                      # test x train, Euclidean, clipped space
    groups = sorted(set(gtr.tolist()))
    out = np.zeros(len(Zte), int)
    for j in range(len(Zte)):
        d = D[j]
        best = []
        for g in groups:
            idx = np.where(gtr == g)[0]
            if len(idx) == 0:
                continue
            take = min(10, len(idx))
            near = np.sort(d[idx])[:take]
            trim = max(1, int(round(0.2 * take))) if take > 1 else 0
            keep = near[:take - trim]
            best.append((keep.mean(), g))
        best.sort()
        m = best[0][0]
        tied = [g for s, g in best if s == m]
        out[j] = gte0[j] if gte0[j] in tied else min(tied)
    return gtr, out

X, y, ch = load("autocorr")
for seed in (1, 2):
    f = folds(ch, seed, 9)
    te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
    t0 = time.time()
    gtr, gte = cluster(*standardize(X[tr], X[te]), seed)
    print("time", round(time.time()-t0,1), "groups", len(set(gtr)|set(gte)),
          "acc", hits(gtr, gte, y[tr], y[te]).mean())

# baseline for comparison on the same fold
from movement_lab import score
X, y, ch = load("autocorr")
f = folds(ch, 1, 9)
te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
gtr, gte = vote_links(*standardize(X[tr], X[te]), 1, maps=30, size=8, passes=100)
print("baseline acc", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 1   time: 1.98 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_406/scripts/step01.py", line 33, in <module>
    gtr, gte = cluster(*standardize(X[tr], X[te]), seed)
               ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_406/scripts/step01.py", line 18, in cluster
    near = np.sort(d[idx])[:take]
                   ~^^^^^
IndexError: index 49 is out of bounds for axis 0 with size 48

```

## run_python Recheck with fixed orientation: timing, group count, accuracy vs baseline on one fold

```python
import numpy as np, time
from movement_lab import load, standardize, folds, vote_links, dist, hits

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte0 = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr, False)                      # test x train, Euclidean, clipped space
    groups = sorted(set(gtr.tolist()))
    out = np.zeros(len(Zte), int)
    for j in range(len(Zte)):
        d = D[j]
        best = []
        for g in groups:
            idx = np.where(gtr == g)[0]
            if len(idx) == 0:
                continue
            take = min(10, len(idx))
            near = np.sort(d[idx])[:take]
            trim = max(1, int(round(0.2 * take))) if take > 1 else 0
            keep = near[:take - trim]
            best.append((keep.mean(), g))
        best.sort()
        m = best[0][0]
        tied = [g for s, g in best if s == m]
        out[j] = gte0[j] if gte0[j] in tied else min(tied)
    return gtr, out

X, y, ch = load("autocorr")
for seed in (1, 2):
    f = folds(ch, seed, 9)
    te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
    t0 = time.time()
    gtr, gte = cluster(*standardize(X[tr], X[te]), seed)
    print("time", round(time.time()-t0,1), "groups", len(set(gtr)|set(gte)),
          "acc", hits(gtr, gte, y[tr], y[te]).mean())

f = folds(ch, 1, 9)
te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
gtr, gte = vote_links(*standardize(X[tr], X[te]), 1, maps=30, size=8, passes=100)
print("baseline acc", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step02.py
exit code: 0   time: 5.68 s
--- stdout ---
time 1.9 groups 7 acc 0.9375
time 1.9 groups 7 acc 0.9583333333333334
baseline acc 0.9375

```

## run_python Compare trimmed-mean placement vs baseline over 9 folds on autocorr and tsfresh

```python
import numpy as np, time
from movement_lab import load, standardize, folds, vote_links, dist, hits

def trimmed(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte0 = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr, False)
    groups = sorted(set(gtr.tolist()))
    out = np.zeros(len(Zte), int)
    for j in range(len(Zte)):
        d = D[j]
        best = []
        for g in groups:
            idx = np.where(gtr == g)[0]
            if len(idx) == 0:
                continue
            take = min(10, len(idx))
            near = np.sort(d[idx])[:take]
            trim = max(1, int(round(0.2 * take))) if take > 1 else 0
            best.append((near[:take - trim].mean(), g))
        best.sort()
        m = best[0][0]
        tied = [g for s, g in best if s == m]
        out[j] = gte0[j] if gte0[j] in tied else min(tied)
    return gtr, out

def baseline(Ztr, Zte, seed):
    return vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

for s in ("autocorr", "tsfresh"):
    X, y, ch = load(s)
    a_t = a_b = 0.0; n = 0
    for seed in (1,2,3):
        for fi in (0,1,2):
            f = folds(ch, seed, 9)
            te = f[fi]; tr = np.setdiff1d(np.arange(len(y)), te)
            gtr, gte = trimmed(*standardize(X[tr], X[te]), seed)
            a_t += hits(gtr, gte, y[tr], y[te]).sum()
            gtr, gte = baseline(*standardize(X[tr], X[te]), seed)
            a_b += hits(gtr, gte, y[tr], y[te]).sum()
            n += len(te)
    print(s, "trimmed", round(a_t/n,4), "baseline", round(a_b/n,4), "n", n)
```

```
script: scripts/step03.py
exit code: 0   time: 67.91 s
--- stdout ---
autocorr trimmed 0.9005 baseline 0.9144 n 432
tsfresh trimmed 0.9699 baseline 0.9583 n 432

```

## score Truncated prototype distance voting: test rows placed by trimmed mean distance to nearest 10 members of each spectral training group (top 20% trimmed), ties broken by the vote_links group

```python
import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte0 = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr, False)                      # test x train, Euclidean, clipped space
    groups = sorted(set(gtr.tolist()))
    out = np.zeros(len(Zte), int)
    for j in range(len(Zte)):
        d = D[j]
        best = []
        for g in groups:
            idx = np.where(gtr == g)[0]
            if len(idx) == 0:
                continue
            take = min(10, len(idx))
            near = np.sort(d[idx])[:take]
            trim = max(1, int(round(0.2 * take))) if take > 1 else 0
            best.append((near[:take - trim].mean(), g))
        best.sort()
        m = best[0][0]
        tied = [g for s, g in best if s == m]
        out[j] = gte0[j] if gte0[j] in tied else min(tied)
    return gtr, out
```

```
mean 0.8926, best so far 0.8944 on the same seeds: -0.0019 (standard error 0.0026; children better / worse: 12 / 20)
  rqa       0.6481  (+0.0104)
  autocorr  0.8935  (-0.0127)
  spectr    0.9803  (-0.0012)
  mix       0.9688  (-0.0093)
  tsfresh   0.9722  (+0.0035)
time 43.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built "truncated prototype distance voting": kept the current best method's 30-map vote_links spectral training groups untouched, and replaced only the test placement. Each test row's Euclidean distances (in the -3..3 clipped space) to all training rows were computed; per training group the nearest 10 members were taken, the largest 20% trimmed away, and the group with the smallest trimmed mean won, with ties broken by the existing vote_links group. Ran ~2 s per fold, always 7 groups. Local check on autocorr+tsfresh was mixed (autocorr -0.014, tsfresh +0.012); the scorer confirmed: mean 0.8926 vs best 0.8944, difference -0.0019 with se 0.0026 (12 children better, 20 worse) — a wash, slightly negative. Likely reason: the vote_links spectral embedding already places test rows robustly, and averaging over several nearby members of a whole group blurs the boundaries between adjacent movement tasks rather than removing harmful outliers (the clipping at 3 sd already handles the heavy tails). Not rescued further, per the one-idea rule.
