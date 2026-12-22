# Train maps on child-averaged prototype features

Before running vote_links, compute for each child the mean feature vector across their 8 segments (on quantile-normalized features). Replace each row's features with the mean of its child. Train all 30 maps and compute co-association on these child-averaged features. After getting gtr, expand back to individual segments by assigning all segments of a child the group of that child's averaged representation. For test children, assign all 8 segments to one group based on their averaged features' nearest map node.

Why: Averaging within children reduces within-child noise and lets the map focus on between-child movement patterns, which may align better with task identity since tasks are performed consistently across children.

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

## run_python Check child structure and the accuracy cap of the proposed test-side rule

```python
import numpy as np
from collections import Counter
from movement_lab import load, folds

X, y, child = load("autocorr")
print("X:", X.shape, "children:", len(set(child)))
print("segments per child:", set(Counter(child).values()))

names = list(dict.fromkeys(child))
# task composition of each child (in the raw file)
comp = [np.bincount(y[np.where(child == n)[0]], minlength=8)[1:] for n in names]
print("task counts per child (all identical?):", all((c == comp[0]).all() for c in comp))
print("example child tasks:", comp[0])

# Upper bound if ALL segments of a child get the SAME group:
# hits for that child = number of its segments whose task equals the group's name <= max task count
caps = [c.max() / len(c) for c in comp]
print("per-child accuracy cap if one group per child: mean %.3f  min %.3f  max %.3f"
      % (np.mean(caps), min(caps), max(caps)))

# Is child identity recoverable from the rows the scorer gives?
# The scorer passes only Ztr, Zte (standardized features), rows shuffled.
# Check what a fold looks like: are child blocks kept together anywhere?
tr, te = folds(child, 1, 9)
print("fold sizes (rows):", [len(f) for f in tr])
print("=> cluster() sees only feature rows; no child names, no ordering guarantee.")

```

```
script: scripts/step01.py
exit code: 1   time: 0.09 s
--- stdout ---
X: (432, 27) children: 54
segments per child: {8}
task counts per child (all identical?): True
example child tasks: [1 2 1 1 1 1 1]
per-child accuracy cap if one group per child: mean 0.286  min 0.286  max 0.286

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_625/scripts/step01.py", line 24, in <module>
    tr, te = folds(child, 1, 9)
    ^^^^^^
ValueError: too many values to unpack (expected 2, got 9)

```

## finish 

```
Done.
```

## Summary

I built nothing, because the idea is not implementable and is provably harmful. Verified with movement_lab: 54 children x 8 segments, every child's task profile is [1,2,1,1,1,1,1] (crawling twice). (1) cluster() receives only shuffled feature rows (Ztr, Zte) with no child identities, so per-child feature means cannot be computed — the core step "replace each row with its child's mean" has no inputs. (2) Even with child IDs, assigning all 8 segments of a test child to one group caps accuracy at 2/8 = 0.25 (at most the two crawling segments can match the group's name), far below the best 0.9009. (3) That test rule also makes a test row's group depend on other test rows, which the scorer forbids. No score call was made: the idea is clearly worse by construction, and any rescue (per-row test assignment, or pseudo-child clusters) would be a different method, not this idea. Most likely reason: the idea assumes child identities are available to the method and that a whole child can be labeled with one task, but each child performs 7 different tasks and the method sees only anonymous feature rows.
