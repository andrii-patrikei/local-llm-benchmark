# Wider neighbourhood kNN for test placement

After vote_links returns training and test groups, for each test row compute Manhattan distances to all 432 training rows. Take the 25 nearest neighbours (instead of the typical 10–15 used in prior attempts) and assign the test row to the majority training group among these 25. Use distance-weighted majority: weight each neighbour's vote by 1/(distance+0.01) so closer neighbours count more.

Why: The previous kNN attempts used k=15 and got small gains. Widening to k=25 captures more of the local neighbourhood structure, which matters when the spectral embedding places some test rows near a boundary — more neighbours give a more stable majority estimate, and distance-weighting prevents far-away noisy neighbours from swaying the vote.

## run_python List working folder files

```python
import os
print(os.listdir('.'))
```

```
script: scripts/step01.py
exit code: 0   time: 0.05 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']

```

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

## run_python Check timing and kNN variant on mix, seed 1

```python
import numpy as np, time
from movement_lab import load, standardize, folds, dist, score
from best import cluster

# quick run on one set, one seed
X, y, child = load("mix")
f = folds(child, 1, k=9)
te = f[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time()-t0, "groups", sorted(set(gtr)), sorted(set(gte)))

# variant: kNN k=25 distance-weighted
from movement_lab import vote_links
Atr, Ate = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)

def knn_variant(Ztr, Zte, seed, k=25):
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), manhattan=True)
    idx = np.argsort(D, axis=1)[:, :k]
    w = 1.0 / (np.take_along_axis(D, idx, 1) + 0.01)
    votes = np.zeros((len(Zte), gtr.max()+1))
    np.add.at(votes, (np.repeat(np.arange(len(Zte)), k), gtr[idx].T.ravel()), np.tile(w, (1,1)).T.ravel())
    out = votes.argmax(1)
    return gtr, out

t0 = time.time()
gtr2, gte2 = knn_variant(Ztr, Zte, 1, 25)
print("knn time", time.time()-t0, "groups", sorted(set(gte2)))
from movement_lab import hits
print("base hits", hits(gtr, gte, y[tr], y[te]).mean())
print("knn25 hits", hits(gtr2, gte2, y[tr], y[te]).mean())
```

```
script: scripts/step02.py
exit code: 1   time: 4.28 s
--- stdout ---
time 2.0618414878845215 groups [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)] [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)]

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_326/scripts/step02.py", line 30, in <module>
    gtr2, gte2 = knn_variant(Ztr, Zte, 1, 25)
                 ~~~~~~~~~~~^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_326/scripts/step02.py", line 25, in knn_variant
    np.add.at(votes, (np.repeat(np.arange(len(Zte)), k), gtr[idx].T.ravel()), np.tile(w, (1,1)).T.ravel())
    ~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
IndexError: shape mismatch: indexing arrays could not be broadcast together with shapes (1200,) (9600,) 

```

## run_python Fixed kNN variant test

```python
import numpy as np, time
from movement_lab import load, standardize, folds, dist, vote_links, hits

X, y, child = load("mix")
f = folds(child, 1, k=9)
te = f[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
Atr, Ate = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)

def knn_variant(Ztr, Zte, seed, k=25, weighted=True):
    gtr, gte = vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)
    D = dist(Atr, Ate, manhattan=True)
    idx = np.argsort(D, axis=1)[:, :k]
    w = 1.0 / (np.take_along_axis(D, idx, 1) + 0.01) if weighted else np.ones_like(D.take_along_axis(idx,1))
    votes = np.zeros((len(Zte), int(gtr.max())+1))
    np.add.at(votes, (np.repeat(np.arange(len(Zte)), k), gtr[idx].ravel()), w.ravel())
    return gtr, votes.argmax(1)

gtr2, gte2 = knn_variant(Ztr, Zte, 1, 25)
print("knn25 hits", hits(gtr2, gte2, y[tr], y[te]).mean(), "groups", sorted(set(gte2)))
gtr3, gte3 = knn_variant(Ztr, Zte, 1, 25, weighted=False)
print("knn25 unweighted hits", hits(gtr3, gte3, y[tr], y[te]).mean())
```

```
script: scripts/step03.py
exit code: 1   time: 1.93 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_326/scripts/step03.py", line 20, in <module>
    gtr2, gte2 = knn_variant(Ztr, Zte, 1, 25)
                 ~~~~~~~~~~~^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_326/scripts/step03.py", line 17, in knn_variant
    np.add.at(votes, (np.repeat(np.arange(len(Zte)), k), gtr[idx].ravel()), w.ravel())
    ~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
IndexError: shape mismatch: indexing arrays could not be broadcast together with shapes (1200,) (9600,) 

```

## run_python kNN variant with correct orientation

```python
import numpy as np
from movement_lab import load, standardize, folds, dist, vote_links, hits

X, y, child = load("mix")
te = folds(child, 1, k=9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
Atr, Ate = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)

def knn_variant(seed, k=25, weighted=True):
    gtr, gte = vote_links(Atr, Ate, seed, maps=30, size=8, passes=100)
    D = dist(Ate, Atr, manhattan=True)   # test x train
    idx = np.argsort(D, axis=1)[:, :k]
    dd = np.take_along_axis(D, idx, 1)
    w = 1.0/(dd+0.01) if weighted else np.ones_like(dd)
    votes = np.zeros((len(Zte), int(gtr.max())+1))
    np.add.at(votes, (np.repeat(np.arange(len(Zte)), k), gtr[idx].ravel()), w.ravel())
    return gtr, votes.argmax(1)

gtr2, gte2 = knn_variant(1, 25, True)
print("weighted25", hits(gtr2, gte2, y[tr], y[te]).mean())
gtr3, gte3 = knn_variant(1, 25, False)
print("unweighted25", hits(gtr3, gte3, y[tr], y[te]).mean())
gtr4, gte4 = knn_variant(1, 15, True)
print("weighted15", hits(gtr4, gte4, y[tr], y[te]).mean())
```

```
script: scripts/step04.py
exit code: 0   time: 7.57 s
--- stdout ---
weighted25 1.0
unweighted25 1.0
weighted15 1.0

```

## run_python Local compare base vs kNN25 variant on mix+tsfresh

```python
import numpy as np, time
from movement_lab import score
import best

def variant(Ztr, Zte, seed, k=25):
    Atr, Ate = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
    gtr, gte = best.cluster(Ztr, Zte, seed)
    from movement_lab import dist
    D = dist(Ate, Atr, manhattan=True)
    idx = np.argsort(D, axis=1)[:, :k]
    dd = np.take_along_axis(D, idx, 1)
    w = 1.0/(dd+0.01)
    votes = np.zeros((len(Zte), int(gtr.max())+1))
    np.add.at(votes, (np.repeat(np.arange(len(Zte)), k), gtr[idx].ravel()), w.ravel())
    return gtr, votes.argmax(1)

t0=time.time()
r1 = score(variant, sets=("mix","tsfresh"), seeds=range(2))
print("variant", r1, time.time()-t0)
t0=time.time()
r0 = score(best.cluster, sets=("mix","tsfresh"), seeds=range(2))
print("base   ", r0, time.time()-t0)
```

```
script: scripts/step05.py
exit code: 0   time: 84.86 s
--- stdout ---
variant {'mix': 0.9803240740740741, 'tsfresh': 0.9629629629629629, 'mean': 0.9716435185185185} 49.59738254547119
base    {'mix': 0.9768518518518519, 'tsfresh': 0.9710648148148148, 'mean': 0.9739583333333333} 35.113869428634644

```

## score vote_links plus distance-weighted k=25 Manhattan kNN majority for test rows

```python
import numpy as np
from movement_lab import dist, vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr, manhattan=True)
    k = 25
    idx = np.argsort(D, axis=1)[:, :k]
    dd = np.take_along_axis(D, idx, 1)
    w = 1.0 / (dd + 0.01)
    votes = np.zeros((len(Zte), int(gtr.max()) + 1))
    np.add.at(votes, (np.repeat(np.arange(len(Zte)), k), gtr[idx].ravel()), w.ravel())
    return gtr, votes.argmax(1)
```

```
mean 0.8947, best so far 0.8944 on the same seeds: +0.0002 (standard error 0.0021; children better / worse: 15 / 13)
  rqa       0.6400  (+0.0023)
  autocorr  0.9028  (-0.0035)
  spectr    0.9850  (+0.0035)
  mix       0.9803  (+0.0023)
  tsfresh   0.9653  (-0.0035)
time 32.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed idea: after vote_links(maps=30, size=8), each test row is reassigned by a distance-weighted majority (weights 1/(d+0.01), Manhattan on clipped features) of its k=25 nearest training rows, overriding the spectral-centroid assignment. The fixed scorer gives mean 0.8947 vs best 0.8944 — +0.0002 with standard error 0.0021, i.e. no real difference; per-set changes are mixed (rqa/spectr/mix up ~0.002-0.004, autocorr/tsfresh down ~0.003), a classic noise pattern. A local check on mix+tsfresh over seeds 0-1 also showed the variant at or slightly below base. Most likely reason (guess, not fully tested): vote_links' spectral embedding already places test rows well, so a 25-neighbour local vote adds little; widening k to 25 pulls in neighbours from neighbouring task regions (tasks are locally contiguous in feature space), and distance-weighting only mildly suppresses them, so the majority can flip boundary rows the wrong way — cancelling the stability benefit and explaining the regressions on autocorr/tsfresh. Not worth keeping.
