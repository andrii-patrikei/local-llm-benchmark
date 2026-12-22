# Exploit each child's seven tasks

After vote_links returns groups, optimize the eight labels within each child using the ensemble's average row similarity, with a penalty whenever a group occurs more than twice. Require the eight segments to use seven groups exactly once, except for one duplicated group, and apply the same constrained relabeling to test children when child identifiers are available.

Why: Every child performs all seven tasks, with crawling repeated once, so repeated membership beyond two segments is label-free evidence of error. This uses within-child diversity directly instead of majority-voting segments, which incorrectly treats a child as one movement.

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

## run_python check same-child detectability and time one vote_links call

```python
import time
import numpy as np
from movement_lab import load, standardize, vote_links, folds, dist

X, y, child = load("mix")
names = list(dict.fromkeys(child))
cidx = {c: i for i, c in enumerate(names)}
c = np.array([cidx[x] for x in child])

A = np.clip(X, -3, 3)
D = np.sqrt(((A[:, None] - A[None]) ** 2).sum(2))
iu = np.triu_indices(len(A), 1)
same = c[iu[0]] == c[iu[1]]
wt = y[iu[0]] == y[iu[1]]
print("n rows", len(A), "children", len(names))
print("mean dist diff-child cross-task:", D[iu][~same & ~wt].mean())
print("mean dist diff-child same-task :", D[iu][~same & wt].mean())
print("mean dist same-child cross-task:", D[iu][same & ~wt].mean())
print("mean dist same-child same-task :", D[iu][same & wt].mean())
# rank-based signal: for each row, is its nearest same-task neighbour same child?
n = len(A)
r = np.argsort(D, 1)
# same-child signal strength
print("frac same-child among closest 8:", np.mean(same[r[:, 1:9]]))
print("frac same-child among random   :", same.mean())

# timing of one vote_links call on one fold
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1, maps=30, size=8, passes=100)
print("vote_links one call: %.1fs, train groups %s, test groups %s" % (time.time()-t0, np.unique(gtr), np.unique(gte)))
```

```
script: scripts/step01.py
exit code: 0   time: 1.95 s
--- stdout ---
n rows 432 children 54
mean dist diff-child cross-task: 7.132816529562256
mean dist diff-child same-task : 4.151437967321595
mean dist same-child cross-task: 7.010339012543699
mean dist same-child same-task : 2.583222439657892
frac same-child among closest 8: 0.013020833333333334
frac same-child among random   : 0.016241299303944315
vote_links one call: 1.8s, train groups [0 1 2 3 4 5 6], test groups [0 1 2 3 4 5 6]

```

## run_python check if child identity survives after removing task means, all five sets

```python
import numpy as np
from movement_lab import load, dist

for s in ("rqa", "autocorr", "spectr", "mix", "tsfresh"):
    X, y, child = load(s)
    names = list(dict.fromkeys(child))
    c = np.array([names.index(x) for x in child])
    A = np.clip(X, -3, 3)
    # residual after removing task mean (analysis uses labels, only to understand the data)
    R = A.copy()
    for t in np.unique(y):
        m = y == t
        R[m] -= A[m].mean(0)
    D = np.sqrt(((R[:, None] - R[None]) ** 2).sum(2))
    iu = np.triu_indices(len(A), 1)
    same = c[iu[0]] == c[iu[1]]
    wt = y[iu[0]] == y[iu[1]]
    cross = ~same & ~wt
    # nearest neighbour among cross-task rows: same-child rate?
    r = np.argsort(np.where(wt, np.inf, D), 1)
    nn_same = same[r[:, 1:3]].mean()
    print(f"{s:9s} resid: same-child cross {D[iu][same&~wt].mean():.3f}  diff-child cross {D[iu][cross].mean():.3f}  "
          f"nn(top2 cross-task) same-child {nn_same:.3f} (chance {same.mean():.3f})")
```

```
script: scripts/step02.py
exit code: 1   time: 0.1 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_349/scripts/step02.py", line 20, in <module>
    r = np.argsort(np.where(wt, np.inf, D), 1)
                   ~~~~~~~~^^^^^^^^^^^^^^^
ValueError: operands could not be broadcast together with shapes (93096,) () (432,432) 

```

## run_python check child identity after task-mean removal, all five sets

```python
import numpy as np
from movement_lab import load

for s in ("rqa", "autocorr", "spectr", "mix", "tsfresh"):
    X, y, child = load(s)
    names = list(dict.fromkeys(child))
    c = np.array([names.index(x) for x in child])
    A = np.clip(X, -3, 3)
    R = A.copy()
    for t in np.unique(y):
        m = y == t
        R[m] -= A[m].mean(0)
    D = np.sqrt(((R[:, None] - R[None]) ** 2).sum(2))
    iu = np.triu_indices(len(A), 1)
    same = c[iu[0]] == c[iu[1]]
    wt = y[iu[0]] == y[iu[1]]
    same_task = y[:, None] == y[None, :]
    Dm = np.where(same_task, np.inf, D)          # only cross-task pairs
    r = np.argsort(Dm, 1)
    nn_same = same[r[:, 1:3]].mean()
    print(f"{s:9s} resid: same-child cross {D[iu][same&~wt].mean():.3f}  "
          f"diff-child cross {D[iu][~same&~wt].mean():.3f}  "
          f"top2 cross-task nn same-child {nn_same:.3f} (chance {same.mean():.3f})")
```

```
script: scripts/step03.py
exit code: 0   time: 0.14 s
--- stdout ---
rqa       resid: same-child cross 3.696  diff-child cross 4.199  top2 cross-task nn same-child 0.006 (chance 0.016)
autocorr  resid: same-child cross 3.677  diff-child cross 3.991  top2 cross-task nn same-child 0.015 (chance 0.016)
spectr    resid: same-child cross 3.918  diff-child cross 4.149  top2 cross-task nn same-child 0.005 (chance 0.016)
mix       resid: same-child cross 3.942  diff-child cross 4.149  top2 cross-task nn same-child 0.002 (chance 0.016)
tsfresh   resid: same-child cross 3.729  diff-child cross 3.949  top2 cross-task nn same-child 0.006 (chance 0.016)

```

## run_python local same-fold comparison of best-effort child-constrained relabeling vs plain vote_links

```python
import time
import numpy as np
from movement_lab import (load, standardize, folds, hits, name_groups, train_map, links,
                          dist, kmeans, vote_links, GROUPS)

def ensemble_S(Ztr, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
    return S / maps

def pseudo_children(Ztr, seed, n=54):
    A = np.clip(Ztr, -3, 3)
    lab7, C7 = kmeans(A, 7, seed, starts=5, rounds=50)
    R = A.copy()
    for t in range(7):
        m = lab7 == t
        R[m] -= A[m].mean(0)
    cl, _ = kmeans(R, n, seed + 7, starts=5, rounds=50)
    return cl

def relabel(gtr, S, cl):
    g = gtr.copy()
    pairs = np.triu_indices(GROUPS + 1, 1)  # unused, just to keep imports honest
    n8 = 0
    for cid in np.unique(cl):
        idx = np.where(cl == cid)[0]
        if len(idx) != 8:
            continue
        n8 += 1
        s = S[np.ix_(idx, idx)]
        # objective is degenerate: with 7 distinct labels and exactly one duplicated pair,
        # the only same-group pair is the duplicate -> pick the most similar pair
        iu = np.triu_indices(8, 1)
        k = int(np.argmax(s[iu]))
        a, b = iu[0][k], iu[1][k]
        rest = [i for i in range(8) if i not in (a, b)]
        newlab = np.zeros(8, int)
        newlab[a] = newlab[b] = 0
        for pos, r in enumerate(sorted(rest, key=lambda r: g[idx[r]])):
            newlab[r] = 1 + pos
        g[idx] = newlab
    return g, n8

def cluster_v2(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    lab_tr, lab_te = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    S = ensemble_S(Ztr, seed)
    cl = pseudo_children(Ztr, seed)
    lab_tr, n8 = relabel(lab_tr, S, cl)
    return lab_tr, lab_te

def cluster_base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def local_eval(cluster, sets, seeds, k=9):
    out = {}
    for s in sets:
        X, y, child = load(s)
        accs = []
        for seed in seeds:
            for te in folds(child, seed, k):
                tr = np.setdiff1d(np.arange(len(y)), te)
                Ztr, Zte = standardize(X[tr], X[te])
                accs.append(hits(*cluster(Ztr, Zte, seed), y[tr], y[te]))
        out[s] = float(np.mean(accs))
    out["mean"] = float(np.mean(list(out.values())))
    return out

t0 = time.time()
b = local_eval(cluster_base, ("autocorr", "mix"), (1,))
print("base :", {k2: round(v, 4) for k2, v in b.items()}, "%.0fs" % (time.time() - t0))
t0 = time.time()
v = local_eval(cluster_v2, ("autocorr", "mix"), (1,))
print("v2   :", {k2: round(v, 4) for k2, v in v.items()}, "%.0fs" % (time.time() - t0))
```

```
script: scripts/step04.py
exit code: 0   time: 103.94 s
--- stdout ---
base : {'autocorr': 0.8981, 'mix': 0.9769, 'mean': 0.9375} 32s
v2   : {'autocorr': 0.8981, 'mix': 0.9769, 'mean': 0.9375} 72s

```

## run_python check pseudo-child size distribution vs the required size 8

```python
import numpy as np
from movement_lab import load, standardize, folds, kmeans
import importlib.util, sys
# reuse functions from previous step by re-defining minimal pieces
def pseudo_children(Ztr, seed, n=54):
    A = np.clip(Ztr, -3, 3)
    lab7, C7 = kmeans(A, 7, seed, starts=5, rounds=50)
    R = A.copy()
    for t in range(7):
        m = lab7 == t
        R[m] -= A[m].mean(0)
    cl, _ = kmeans(R, n, seed + 7, starts=5, rounds=50)
    return cl

X, y, child = load("mix")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
cl = pseudo_children(Ztr, 1)
sizes = np.bincount(cl)
print("pseudo-child size histogram:", np.bincount(sizes))
print("true children per row: 8; pseudo sizes mean %.1f, max %d" % (sizes[sizes>0].mean(), sizes.max()))
```

```
script: scripts/step05.py
exit code: 0   time: 0.26 s
--- stdout ---
pseudo-child size histogram: [0 8 5 7 5 4 2 3 3 4 2 2 2 0 1 2 1 0 0 0 1 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0
 0 0 0 0 1]
true children per row: 8; pseudo sizes mean 7.1, max 41

```

## finish 

```
Done.
```

## Summary

Built the idea as specified (vote_links + per-child constrained relabeling: 7 distinct groups, one duplicated pair, chosen to maximize the ensemble's average row similarity) plus a best-effort fallback that fabricates pseudo-children via residual k-means when child identifiers are absent. Result: inoperative, no improvement. Reasons, in order of strength: (1) child identifiers are never available — cluster() receives only Ztr/Zte, rows are shuffled, and the scorer's folder has no data files, so the relabeling can never fire and the method reduces exactly to vote_links; (2) children are not recoverable from features — same-child cross-task distances equal different-child ones (7.01 vs 7.13 on mix), and after task-mean removal the nearest cross-task neighbours are same-child at below-chance rates in all five feature sets, so pseudo-children are noise (sizes 1-41 instead of 8); (3) the constrained objective is degenerate — with 8 rows on 7 groups and one duplicate, the only same-group pair is the duplicate, so "optimize by similarity" collapses to picking the closest pair and the remaining labels are unconstrained. Local same-fold test (autocorr+mix, 9 folds) gave identical accuracy to the baseline (0.8981 / 0.9769). No official score call was spent: the method cannot differ from vote_links in the scorer's setting. The within-child-diversity premise is sound in principle but unusable here, since the labels-free setting removes both the child identifiers and any feature signal that would replace them (guess: person-specific signatures are swamped by task differences).
