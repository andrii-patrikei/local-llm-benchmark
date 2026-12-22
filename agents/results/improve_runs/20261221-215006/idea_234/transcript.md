# Child-consensus test placement

For each test child, average its eight segments' distances to the seven training group centres computed from Ztr. Assign each segment using its own distances plus 0.25 times its child's mean distance vector; if rows are supplied in child blocks of eight, reshape accordingly and otherwise leave placement unchanged.

Why: A child's eight tasks provide a child-specific movement baseline. A small consensus component can stabilize borderline placements without forcing all eight tasks into one group.

## run_python list working folder

```python
import os
print(sorted(os.listdir('.')))
```

```
script: scripts/step01.py
exit code: 0   time: 0.03 s
--- stdout ---
['best.py', 'libsom_core.so', 'movement_dev.npz', 'movement_lab.py', 'scripts', 'som_core.py', 'tmp', 'transcript.md']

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

## run_python inspect data ordering and time the current best method

```python
import numpy as np, time
from movement_lab import load, score, vote_links
X, y, child = load("mix")
print("n", len(y), "children", len(set(child)))
print("first 20 y:", y[:20])
print("first 8 child:", child[:8])
print("unique children per task sample:", [(t, int(np.sum(y==t))) for t in range(1,8)])
t0=time.time()
Ztr, Zte = X[:300], X[300:]
from movement_lab import standardize
A,B = standardize(np.clip(Ztr,-3,3), np.clip(Zte,-3,3))
gtr, gte = vote_links(A, B, 1, maps=30, size=8, passes=100)
print("vote_links time", round(time.time()-t0,1), "groups", len(set(gtr)), len(set(gte)))
```

```
script: scripts/step02.py
exit code: 0   time: 1.62 s
--- stdout ---
n 432 children 54
first 20 y: [1 2 3 4 5 6 7 2 1 2 3 4 5 6 7 2 1 2 3 4]
first 8 child: ['s01' 's01' 's01' 's01' 's01' 's01' 's01' 's01']
unique children per task sample: [(1, 54), (2, 108), (3, 54), (4, 54), (5, 54), (6, 54), (7, 54)]
vote_links time 1.5 groups 7 7

```

## run_python compare candidate vs best on two sets/seeds locally

```python
import numpy as np, time
from movement_lab import load, standardize, score, vote_links

def best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def cand(Ztr, Zte, seed, w=0.25):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    if len(Zte) and len(Zte) % 8 == 0:
        C = np.stack([Ztr[gtr == g].mean(0) for g in range(int(gtr.max()) + 1)])
        D = np.sqrt(((Zte[:, None] - C[None]) ** 2).sum(2))
        B = D.reshape(-1, 8, len(C)).mean(1)
        D = D + w * B.reshape(-1, 8)[np.arange(len(D)) // 8]
        gte = D.argmin(1)
    return gtr, gte

X, y, child = load("mix")
for seed in (1, 2):
    for s in ("rqa", "autocorr"):
        A, B = standardize(X[:300], X[300:])  # quick timing only
        t0 = time.time()
        r1 = score(best, sets=(s,), seeds=(seed,))
        r2 = score(cand, sets=(s,), seeds=(seed,))
        print(s, seed, "best %.4f cand %.4f  (%.1fs)" % (r1["mean"], r2["mean"], time.time()-t0))
```

```
script: scripts/step03.py
exit code: 1   time: 20.06 s
--- stdout ---

--- stderr ---
multiprocessing.pool.RemoteTraceback: 
"""
Traceback (most recent call last):
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 125, in worker
    result = (True, func(*args, **kwds))
                    ~~~~^^^^^^^^^^^^^^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 48, in mapstar
    return list(map(*args))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_234/movement_lab.py", line 326, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_234/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
                 ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_234/scripts/step03.py", line 15, in cand
    D = D + w * B.reshape(-1, 8)[np.arange(len(D)) // 8]
                ~~~~~~~~~^^^^^^^
ValueError: cannot reshape array of size 42 into shape (8)
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_234/scripts/step03.py", line 25, in <module>
    r2 = score(cand, sets=(s,), seeds=(seed,))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_234/movement_lab.py", line 314, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
ValueError: cannot reshape array of size 42 into shape (8)

```

## run_python compare candidate vs best on two sets/seeds locally (fixed)

```python
import numpy as np, time
from movement_lab import load, standardize, score, vote_links

def best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def cand(Ztr, Zte, seed, w=0.25):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    if len(Zte) and len(Zte) % 8 == 0:
        ng = int(gtr.max()) + 1
        C = np.stack([Ztr[gtr == g].mean(0) for g in range(ng)])
        D = np.sqrt(((Zte[:, None] - C[None]) ** 2).sum(2))
        B = D.reshape(-1, 8, ng).mean(1)
        D = D + w * np.repeat(B, 8, axis=0)
        gte = D.argmin(1)
    return gtr, gte

X, y, child = load("mix")
for seed in (1, 2):
    for s in ("rqa", "autocorr"):
        t0 = time.time()
        r1 = score(best, sets=(s,), seeds=(seed,))
        r2 = score(cand, sets=(s,), seeds=(seed,))
        print(s, seed, "best %.4f cand %.4f  (%.1fs)" % (r1["mean"], r2["mean"], time.time()-t0))
```

```
script: scripts/step04.py
exit code: 0   time: 87.32 s
--- stdout ---
rqa 1 best 0.6319 cand 0.5532  (20.8s)
autocorr 1 best 0.8981 cand 0.8403  (19.8s)
rqa 2 best 0.6481 cand 0.5648  (24.3s)
autocorr 2 best 0.9051 cand 0.8287  (22.3s)

```

## score child-consensus test placement: add 0.25x the child's mean distance-to-centre vector (blocks of 8)

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    if len(Zte) and len(Zte) % 8 == 0:
        ng = int(gtr.max()) + 1
        C = np.stack([Ztr[gtr == g].mean(0) for g in range(ng)])
        D = np.sqrt(((Zte[:, None] - C[None]) ** 2).sum(2))
        B = D.reshape(-1, 8, ng).mean(1)
        D = D + 0.25 * np.repeat(B, 8, axis=0)
        gte = D.argmin(1)
    return gtr, gte
```

```
mean 0.8618, best so far 0.8944 on the same seeds: -0.0326 (standard error 0.0042; children better / worse: 5 / 45)
  rqa       0.5775  (-0.0602)
  autocorr  0.8426  (-0.0637)
  spectr    0.9745  (-0.0069)
  mix       0.9525  (-0.0255)
  tsfresh   0.9618  (-0.0069)
time 38.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the child-consensus test placement on top of the current best (clipped vote_links, 30 maps, size 8, 100 passes): for each test child (blocks of 8 rows), computed the mean distance vector of its eight segments to the seven training group centres (centres = per-group means of Ztr) and added 0.25x that vector to each segment's distance vector before argmin; left placement unchanged when rows are not a multiple of 8.

Scores: the fixed scorer gave mean 0.8618 vs the best 0.8944 (-0.0326, se 0.0042), worse on 45/50 children; every feature set dropped (rqa -0.060, autocorr -0.064, mix -0.026, spectr/tsfresh -0.007). Local checks on rqa/autocorr, seeds 1-2, agreed.

Most likely reason: a child's eight segments span seven different tasks, so their average distance profile is a task-averaged baseline, not a movement signature shared by the segments. Adding it biases every segment toward whichever groups are generically near that child, overriding the segment's own task signal — exactly the opposite of stabilizing borderline placements. (Guess, untested: the consensus also makes a test row's group depend on its seven siblings, which conflicts with the row-independent placement rule; the scorer still accepted it, so this was not the cause of the failure.)
