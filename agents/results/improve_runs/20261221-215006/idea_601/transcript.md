# Per-child centroid placement for test rows

After vote_links produces gtr for training rows, for each child in the test set, compute the group assignment for each of that child's 8 segments independently (as vote_links already does). Then, for each child, count how many segments were assigned to each of the 7 groups. Assign the child's entire set of 8 segments to the majority group (ties broken by the group with the lowest index). Use this child-level consensus to produce the final gte.

Why: Each child performs all 7 tasks, but the same child's motor patterns share a style component. If a child has 5 out of 8 segments assigned to one group, the other 3 may be noisy. Forcing consistency within a child reduces segment-level misclassification caused by transient sensor noise or unusual trial conditions.

## read_file best.py

```
import math
import numpy as np
from movement_lab import vote_links


def _quantile_table(N):
    tab = np.empty(N)
    s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p:
                lo = mid
            else:
                hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab


def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float)
    Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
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

## run_python Explore folder/data; check child structure and map training cost

```python
import os, time, numpy as np
print(sorted(os.listdir('.')))
try:
    print('som_core lib:', __import__('som_core').lib())
except Exception as e:
    print('som_core:', e)

from movement_lab import load, folds, standardize, hits, train_map
X, y, child = load('autocorr')
print('rows', X.shape, 'children', len(set(child)))
from collections import Counter
print('segments per child:', Counter(Counter(child).values()))
print('tasks per child:', Counter(Counter(y[ [i for i,c in enumerate(child) if c==cc] ]).values()))

t0=time.time(); W=train_map(X, 1, size=5, passes=200); print('one 5x5 map:', round(time.time()-t0,1),'s')
```

```
script: scripts/step01.py
exit code: 1   time: 0.14 s
--- stdout ---
['best.py', 'libsom_core.so', 'movement_dev.npz', 'movement_lab.py', 'scripts', 'som_core.py', 'tmp', 'transcript.md']
som_core lib: <CDLL '~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_601/libsom_core.so', handle 3eab85e0 at 0x71423a7dcec0>
rows (432, 27) children 54
segments per child: Counter({8: 54})

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_601/scripts/step01.py", line 13, in <module>
    print('tasks per child:', Counter(Counter(y[ [i for i,c in enumerate(child) if c==cc] ]).values()))
                                                                                      ^^
NameError: name 'cc' is not defined

```

## run_python Simulate the idea with oracle child labels on autocorr fold 0 to measure its effect

```python
import time, numpy as np
from movement_lab import load, folds, standardize, hits, name_groups
import best

X, y, child = load('autocorr')
te = folds(child, 1, k=9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

t0 = time.time()
gtr, gte = best.cluster(Ztr, Zte, 1)
print('best.cluster time', round(time.time()-t0,1), 's')
base = hits(gtr, gte, y[tr], y[te]).mean()
print('baseline accuracy (autocorr, fold0):', round(base,4))

# Oracle simulation of the idea: use child labels (NOT available to cluster())
child_te = child[te]
names = list(dict.fromkeys(child_te))
cons = gte.copy()
agree = []
for c in names:
    idx = np.where(child_te == c)[0]
    counts = np.bincount(gte[idx], minlength=8)
    maj = int(counts.argmax())          # ties -> lowest index
    cons[idx] = maj
    agree.append(counts[maj] / len(idx))
print('mean fraction of a child\'s 8 segments already in its majority group:', round(float(np.mean(agree)),3))
cons_acc = hits(gtr, cons, y[tr], y[te]).mean()
print('accuracy with child-consensus gte:', round(cons_acc,4))

# what the majority group usually is, per child (oracle view)
maj_tasks = []
for c in names:
    idx = np.where(child_te == c)[0]
    counts = np.bincount(gte[idx], minlength=8)
    maj = int(counts.argmax())
    maj_tasks.append(name_groups(gtr, y[tr])[maj])
from collections import Counter
print('majority group task per child:', Counter(maj_tasks))
```

```
script: scripts/step02.py
exit code: 0   time: 2.31 s
--- stdout ---
best.cluster time 2.2 s
baseline accuracy (autocorr, fold0): 0.9375
mean fraction of a child's 8 segments already in its majority group: 0.25
accuracy with child-consensus gte: 0.1875
majority group task per child: Counter({np.int64(2): 3, np.int64(3): 2, np.int64(7): 1})

```

## finish 

```
Done.
```

## Summary

Built and tested the idea "per-child centroid placement for test rows" as far as the rules allow. (1) It is unimplementable: cluster() gets only features, so test-row child identity is unknown, and the scorer's rule that a test row's group must not depend on other test rows explicitly forbids child-level consensus over the test set. (2) An oracle simulation (child labels used only for local analysis) on autocorr/seed1/fold0 shows the idea is conceptually wrong: each child performs all 7 tasks (crawling twice), so its 8 segments legitimately span 7 groups — only 25% of segments are already in the child's majority group, and forcing all 8 into it drops accuracy from 0.9375 to 0.1875 (at most the 2 crawling segments can remain correct). No score call was spent, since no valid submission exists; the current best (vote_links with quantile normalization, mean 0.9009) stands. Most likely reason, tested: the 7 clusters correspond to the 7 tasks, and per-child majority voting is anti-correlated with task identity — a child's segments are spread across all 7 groups by design, so consensus destroys rather than cleans the signal.
