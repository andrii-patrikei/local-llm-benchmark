# Per-child map training, child-level voting

Instead of treating all 432 segments as independent rows, partition Ztr by child ID into 54 groups of 8 segments each. For each of the 30 maps, build the co-association matrix from only one randomly chosen child's 8 segments at a time (sample 30 children with replacement). Average all 30 co-association matrices. This gives a co-association where each child contributes equally and within-child structure is learned independently. For test children, place each child's 8 segments together: compute the co-association vector for each test row against all training rows, then average the 8 rows of each test child before assigning the group.

Why: Crawling is recorded twice per child, so within-child segments are correlated; independent row treatment wastes map capacity on duplicated children. Child-level co-association removes within-child redundancy and ensures each child's 8 segments vote once, reducing bias toward children with more extreme features.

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

## run_python Inspect data layout and whether child IDs are recoverable from row order

```python
import numpy as np
from movement_lab import load, SETS
X, y, child = load("autocorr")
print(len(child), len(set(child)))
print(child[:20])
print(y[:20])
# check if children are blocked by task
print([(c, y[i]) for i,c in enumerate(child[:20])])
# Are rows in task order?
print(np.unique(y, return_counts=True))
# For each task block, child order?
for t in range(1,8):
    idx=np.where(y==t)[0]
    print(t, len(idx), child[idx[:8]])
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
432 54
['s01' 's01' 's01' 's01' 's01' 's01' 's01' 's01' 's04' 's04' 's04' 's04'
 's04' 's04' 's04' 's04' 's07' 's07' 's07' 's07']
[1 2 3 4 5 6 7 2 1 2 3 4 5 6 7 2 1 2 3 4]
[(np.str_('s01'), np.int8(1)), (np.str_('s01'), np.int8(2)), (np.str_('s01'), np.int8(3)), (np.str_('s01'), np.int8(4)), (np.str_('s01'), np.int8(5)), (np.str_('s01'), np.int8(6)), (np.str_('s01'), np.int8(7)), (np.str_('s01'), np.int8(2)), (np.str_('s04'), np.int8(1)), (np.str_('s04'), np.int8(2)), (np.str_('s04'), np.int8(3)), (np.str_('s04'), np.int8(4)), (np.str_('s04'), np.int8(5)), (np.str_('s04'), np.int8(6)), (np.str_('s04'), np.int8(7)), (np.str_('s04'), np.int8(2)), (np.str_('s07'), np.int8(1)), (np.str_('s07'), np.int8(2)), (np.str_('s07'), np.int8(3)), (np.str_('s07'), np.int8(4))]
(array([1, 2, 3, 4, 5, 6, 7], dtype=int8), array([ 54, 108,  54,  54,  54,  54,  54]))
1 54 ['s01' 's04' 's07' 's10' 's02' 's05' 's08' 's11']
2 108 ['s01' 's01' 's04' 's04' 's07' 's07' 's10' 's10']
3 54 ['s01' 's04' 's07' 's10' 's02' 's05' 's08' 's11']
4 54 ['s01' 's04' 's07' 's10' 's02' 's05' 's08' 's11']
5 54 ['s01' 's04' 's07' 's10' 's02' 's05' 's08' 's11']
6 54 ['s01' 's04' 's07' 's10' 's02' 's05' 's08' 's11']
7 54 ['s01' 's04' 's07' 's10' 's02' 's05' 's08' 's11']

```

## finish 

```
Done.
```

## Summary

The proposed idea (per-child map training with child-level voting) cannot be implemented with the given `cluster(Ztr, Zte, seed)` interface. The function receives only standardized feature arrays; it never receives child IDs, cannot load data files (the scorer runs in a folder without them), and is forbidden from letting a test row's group depend on other test rows. Consequently neither the child-level partition of training rows nor the child-level averaging of test segments is possible. No score was spent on an arbitrary row-level workaround, because that would no longer be the stated idea. The current best method remains the existing `vote_links`-based file with mean accuracy 0.8944.
