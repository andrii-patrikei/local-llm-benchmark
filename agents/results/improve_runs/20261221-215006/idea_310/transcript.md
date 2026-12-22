# Train maps on child-averaged prototypes

Before calling vote_links, average the 8 segments of each training child into a single row (the child's mean feature vector across their 8 segments). This gives 54 rows. Run vote_links on these 54 child-level rows (size=7, maps=30, passes=100) to get 7 child-level groups. Then for each test row, assign it to the group of its nearest child-level prototype by Manhattan distance in the full segment feature space.

Why: A child performs all 7 tasks, so child-mean vectors mix tasks and won't separate well. However, each child contributes 8 segments — averaging reduces within-child noise. The key benefit is that 54 rows on a 7x7 grid gives ~1 row per node, making each node a pure single-child cluster, which produces cleaner links than 432 rows on 8x8. Test segments are then placed individually, not averaged.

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

## run_python Check whether rows of the same child are closer than rows of different children

```python
import numpy as np
from movement_lab import load, standardize, dist

X, y, child = load("autocorr")
Z, _ = standardize(X, X[:1])
names = list(dict.fromkeys(child))
cid = np.array([names.index(c) for c in child])
print("rows", Z.shape, "children", len(names), "rows/child", np.bincount(cid).min(), np.bincount(cid).max())

# distance matrix: same-child pairs vs different-child pairs
D = dist(np.clip(Z, -3, 3), np.clip(Z, -3, 3), True)
same = cid[:, None] == cid[None, :]
iu = np.triu_indices(len(cid), 1)
ds, dd = D[iu][same[iu]], D[iu][~same[iu]]
print("same-child dist: mean %.1f median %.1f | diff-child: mean %.1f median %.1f" % (ds.mean(), np.median(ds), dd.mean(), np.median(dd)))
# AUC
from scipy.stats import rankdata if False else None
r = np.argsort(np.argsort(np.concatenate([ds, dd])))
print("AUC approx:", 1 - (r[:len(ds)].mean() - len(ds)/2) / (len(ds)*len(dd)))

# task structure for comparison
task = y
same_t = task[:, None] == task[None, :]
dt = D[iu][same_t[iu] & ~same[iu]]
print("same-task diff-child dist mean: %.1f" % dt.mean())
```

```
script: scripts/step01.py
exit code: 1   time: 0.06 s
--- stdout ---

--- stderr ---
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_310/scripts/step01.py", line 17
    from scipy.stats import rankdata if False else None
                                     ^^
SyntaxError: invalid syntax

```

## run_python Check whether rows of the same child are closer than rows of different children

```python
import numpy as np
from movement_lab import load, standardize, dist

X, y, child = load("autocorr")
Z, _ = standardize(X, X[:1])
names = list(dict.fromkeys(child))
cid = np.array([names.index(c) for c in child])
print("rows", Z.shape, "children", len(names), "rows/child", np.bincount(cid).min(), np.bincount(cid).max())

D = dist(np.clip(Z, -3, 3), np.clip(Z, -3, 3), True)
same = cid[:, None] == cid[None, :]
iu = np.triu_indices(len(cid), 1)
ds, dd = D[iu][same[iu]], D[iu][~same[iu]]
print("same-child dist mean %.1f median %.1f | diff-child mean %.1f median %.1f" % (ds.mean(), np.median(ds), dd.mean(), np.median(dd)))
r = np.argsort(np.argsort(np.concatenate([ds, dd])))
print("AUC (same-child closer):", 1 - (r[:len(ds)].mean() - len(ds)/2) / (len(ds)*len(dd)))
same_t = y[:, None] == y[None, :]
dt = D[iu][same_t[iu] & ~same[iu]]
print("same-task diff-child dist mean: %.1f" % dt.mean())
```

```
script: scripts/step02.py
exit code: 0   time: 0.12 s
--- stdout ---
rows (432, 27) children 54 rows/child 8 8
same-child dist mean 30.1 median 28.8 | diff-child mean 29.2 median 27.6
AUC (same-child closer): 0.9996517064338059
same-task diff-child dist mean: 16.4

```

## run_python Correct AUC for child recoverability and test whether k-means finds the 54 children

```python
import numpy as np, time
from movement_lab import load, standardize, dist, folds, kmeans, vote_links, hits

X, y, child = load("autocorr")
Z, _ = standardize(X, X[:1])
names = list(dict.fromkeys(child))
cid = np.array([names.index(c) for c in child])
D = dist(np.clip(Z, -3, 3), np.clip(Z, -3, 3), True)
same = cid[:, None] == cid[None, :]
iu = np.triu_indices(len(cid), 1)
ds, dd = D[iu][same[iu]], D[iu][~same[iu]]
allv = np.concatenate([ds, dd])
ranks = np.argsort(np.argsort(allv)) + 1
auc = (ranks[:len(ds)].sum() - len(ds)*(len(ds)+1)/2) / (len(ds)*len(dd))
print("AUC that same-child pairs are closer:", round(auc, 3))

# can k-means with k=54 recover children?
t0 = time.time()
lab, C = kmeans(np.clip(Z, -3, 3), 54, 1, starts=3)
# best matching: for each true child, most common predicted label
from collections import Counter
match = 0
for c in range(54):
    match += Counter(lab[cid == c]).most_common(1)[0][1]
print("kmeans k=54 recovers %d/432 rows to their true child (chance ~8). time %.1fs" % (match, time.time()-t0))
```

```
script: scripts/step03.py
exit code: 0   time: 0.22 s
--- stdout ---
AUC that same-child pairs are closer: 0.527
kmeans k=54 recovers 83/432 rows to their true child (chance ~8). time 0.1s

```

## finish 

```
Done.
```

## Summary

Built: nothing scoreable — the idea is not implementable as specified. It requires averaging the 8 segments of each training child into one row before calling vote_links, but cluster(Ztr, Zte, seed) only receives the feature matrix: child identity is never passed, the scorer shuffles rows and never uses child order (rows lie in task order), and the scorer runs without data files, so movement_lab.load() cannot supply child names there. I also checked whether child structure could be recovered from Ztr itself, since that was the only remaining route: it cannot. Same-child row pairs are not closer than different-child pairs (Manhattan distance mean 30.1 vs 29.2, AUC 0.527 ≈ chance), because task differences dominate (same-task pairs: 16.4). k-means with k=54 on the standardized features recovers only 83/432 rows to their true child, indistinguishable from chance. So the 54 child-level rows cannot be formed, the "one child per node → cleaner links" benefit cannot be tested, and the downstream design is also conceptually weak: a child mean mixes all 7 tasks, so 7 groups of child-means would not align with tasks when named by most frequent task. No score call was made, since scoring a proxy (e.g., 54 k-means centres in place of child means) would test a different idea. Likely reason: the idea assumed the method can see child groupings, which the interface deliberately hides; guess — even with child labels, child-mean prototypes would average across tasks and destroy the task signal rather than clean it.
