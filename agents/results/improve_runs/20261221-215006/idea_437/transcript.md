# Within-child affinity smoothing

After vote_links returns training groups, compute each test child's eight-row mean Manhattan distance to every training row. Form eight test affinities by averaging those distances over the child's segments, convert them to a soft group distribution, and choose the group maximizing affinity plus 0.25 times the child's mean original group vote.

Why: Segments from one child share sensor placement and movement idiosyncrasies, so their independent placements can be wrong together. Averaging distances over the whole child gives a more stable estimate without using task labels.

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

## run_python check within-child closeness premise and time best.py

```python
import time, numpy as np
import movement_lab as ml

X, y, child = ml.load("mix")
Z, _ = ml.standardize(X[:340], X[340:])
names = list(dict.fromkeys(child))
cid = {c:i for i,c in enumerate(names)}
c = np.array([cid[x] for x in child])

# premise check: are segments of one child closer together than segments of other children?
D = ml.dist(ml.standardize(X, X)[0], ml.standardize(X, X)[0])
same = c[:,None]==c[None]
np.fill_diagonal(same, False)
print("mean within-child dist %.1f  mean between-child dist %.1f" % (D[same].mean(), D[~same].mean()))
# how many of a row's 7 nearest neighbours are the same child?
nn = np.argsort(D,1)[:,1:8]
print("frac of 7 nearest that are same child: %.2f" % (same[0][nn[0]].mean() if False else same[np.arange(len(c))[:,None], nn].mean()))

t=time.time()
import best
gtr, gte = best.cluster(ml.standardize(X[:340], X[340:])[0], ml.standardize(X[:340], X[340:])[1], 1)
print("best.py one call: %.1f s, groups tr %d te %d" % (time.time()-t, len(set(gtr)), len(set(gte))))
```

```
script: scripts/step01.py
exit code: 0   time: 1.72 s
--- stdout ---
mean within-child dist 28.4  mean between-child dist 27.3
frac of 7 nearest that are same child: 0.03
best.py one call: 1.6 s, groups tr 7 te 7

```

## run_python check the within-child similarity premise on all five feature sets

```python
import numpy as np, movement_lab as ml

for s in ("rqa","autocorr","spectr","mix","tsfresh"):
    X, y, child = ml.load(s)
    Z = np.clip(ml.standardize(X, X)[0], -3, 3)
    names = list(dict.fromkeys(child)); cid={c:i for i,c in enumerate(names)}
    c = np.array([cid[x] for x in child])
    D = ml.dist(Z, Z)
    same = c[:,None]==c[None]; np.fill_diagonal(same, False)
    # the two crawling segments of one child
    crawl = np.where(y==2)[0]
    pairs = [(a,b) for a in crawl for b in crawl if a<b and c[a]==c[b]]
    dp = np.mean([D[a,b] for a,b in pairs]) if pairs else np.nan
    # child means: distance between child-mean profiles of same vs different child
    M = np.stack([Z[c==i].mean(0) for i in range(len(names))])
    DM = ml.dist(M, M); sm = np.eye(len(names),bool)
    print("%-9s within %.1f between %.1f | crawl-pair %.1f | childmean within %.1f between %.1f"
          % (s, D[same].mean(), D[~same].mean(), dp, DM[sm].mean(), DM[~sm].mean()))
```

```
script: scripts/step02.py
exit code: 1   time: 0.09 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_437/scripts/step02.py", line 16, in <module>
    DM = ml.dist(M, M); sm = np.eye(len(names),bool)
                             ~~~~~~^^^^^^^^^^^^^^^^^
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/lib/_twodim_base_impl.py", line 237, in eye
    m = zeros((N, M), dtype=dtype, order=order, device=device)
TypeError: 'type' object cannot be interpreted as an integer

```

## run_python check the within-child similarity premise on all five feature sets (fixed)

```python
import numpy as np, movement_lab as ml

for s in ("rqa","autocorr","spectr","mix","tsfresh"):
    X, y, child = ml.load(s)
    Z = np.clip(ml.standardize(X, X)[0], -3, 3)
    names = list(dict.fromkeys(child)); cid={c:i for i,c in enumerate(names)}
    c = np.array([cid[x] for x in child])
    D = ml.dist(Z, Z)
    same = (c[:,None]==c[None]) & ~np.eye(len(c),bool)
    crawl = np.where(y==2)[0]
    pairs = [(a,b) for a in crawl for b in crawl if a<b and c[a]==c[b]]
    dp = np.mean([D[a,b] for a,b in pairs]) if pairs else np.nan
    M = np.stack([Z[c==i].mean(0) for i in range(len(names))])
    DM = ml.dist(M, M); sm = np.eye(len(names),bool)
    print("%-9s within %.1f between %.1f | crawl-pair %.1f | childmean within %.1f between %.1f"
          % (s, D[same].mean(), D[~same].mean(), dp, DM[sm].mean(), DM[~sm].mean()))
```

```
script: scripts/step03.py
exit code: 1   time: 0.09 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_437/scripts/step03.py", line 9, in <module>
    same = (c[:,None]==c[None]) & ~np.eye(len(c),bool)
                                   ~~~~~~^^^^^^^^^^^^^
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/lib/_twodim_base_impl.py", line 237, in eye
    m = zeros((N, M), dtype=dtype, order=order, device=device)
TypeError: 'type' object cannot be interpreted as an integer

```

## run_python check the within-child similarity premise on all five feature sets

```python
import numpy as np, movement_lab as ml

for s in ("rqa","autocorr","spectr","mix","tsfresh"):
    X, y, child = ml.load(s)
    Z = np.clip(ml.standardize(X, X)[0], -3, 3)
    names = list(dict.fromkeys(child)); cid={c:i for i,c in enumerate(names)}
    c = np.array([cid[x] for x in child])
    D = ml.dist(Z, Z)
    same = c[:,None]==c[None]; np.fill_diagonal(same, False)
    crawl = np.where(y==2)[0]
    pairs = [(a,b) for a in crawl for b in crawl if a<b and c[a]==c[b]]
    dp = np.mean([D[a,b] for a,b in pairs]) if pairs else np.nan
    M = np.stack([Z[c==i].mean(0) for i in range(len(names))])
    DM = ml.dist(M, M); sm = np.eye(len(names)).astype(bool)
    print("%-9s within %.1f between %.1f | crawl-pair %.1f | childmean within %.1f between %.1f"
          % (s, D[same].mean(), D[~same].mean(), dp, DM[sm].mean(), DM[~sm].mean()))
```

```
script: scripts/step04.py
exit code: 0   time: 0.14 s
--- stdout ---
rqa       within 22.4 between 23.3 | crawl-pair 11.8 | childmean within 0.0 between 11.1
autocorr  within 30.1 between 29.1 | crawl-pair 10.4 | childmean within 0.0 between 8.8
spectr    within 27.2 between 26.2 | crawl-pair 8.2 | childmean within 0.0 between 8.4
mix       within 27.7 between 26.6 | crawl-pair 8.9 | childmean within 0.0 between 8.2
tsfresh   within 29.2 between 28.1 | crawl-pair 9.5 | childmean within 0.0 between 8.0

```

## run_python test whether a child's 8-row mean distance profile carries task information

```python
import numpy as np, movement_lab as ml

# Simulation with TRUE task groups as reference (evaluation only, not in the method):
# does a child's 8-row mean distance profile place that child's segments better than
# each segment's own nearest training row?
for s in ("rqa","mix","tsfresh"):
    X, y, child = ml.load(s)
    folds = ml.folds(child, 1, 9)
    te = np.concatenate(folds[:3]); tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = ml.standardize(X[tr], X[te]); Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
    ytr, yte = y[tr], y[te]
    names = list(dict.fromkeys(child)); cid={c:i for i,c in enumerate(names)}
    cte = np.array([cid[x] for x in child[te]])
    # child-mean distance profile: mean over the child's 8 test rows of distance to each train row
    M = np.zeros((len(names), len(Ztr)))
    for ci in range(len(names)):
        rows = np.where(cte==ci)[0]
        M[ci] = ml.dist(Zte[rows], Ztr).mean(0)          # 8-row mean Manhattan distance
    acc_own = (ytr[ml.dist(Zte, Ztr).argmin(1)] == yte).mean()
    # group-level: mean distance to each task's training rows, then best task
    G = np.stack([M[:, ytr==t].mean(1) for t in range(1,8)], 1)   # (children x 7)
    best_child = G.argmin(1)
    acc_child = (best_child[cte] == yte).mean()
    # how often does the child's best task equal the segment's own task?
    own = ytr[ml.dist(Zte, Ztr).argmin(1)]
    print("%-8s 1-NN own-row acc %.3f | child-mean-profile acc %.3f | agreement own/child %.3f"
          % (s, acc_own, acc_child, (own == best_child[cte]).mean()))
```

```
script: scripts/step05.py
exit code: 0   time: 0.11 s
--- stdout ---
rqa      1-NN own-row acc 0.854 | child-mean-profile acc 0.236 | agreement own/child 0.222
mix      1-NN own-row acc 0.986 | child-mean-profile acc 0.146 | agreement own/child 0.132
tsfresh  1-NN own-row acc 0.972 | child-mean-profile acc 0.236 | agreement own/child 0.236

--- stderr ---
~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_437/scripts/step05.py:18: RuntimeWarning: Mean of empty slice
  M[ci] = ml.dist(Zte[rows], Ztr).mean(0)          # 8-row mean Manhattan distance
~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/_methods.py:134: RuntimeWarning: invalid value encountered in divide
  ret = um.true_divide(

```

## finish 

```
Done.
```

## Summary

Idea: within-child affinity smoothing on top of vote_links (best.py, mean 0.8944).

Built: nothing submittable. The idea asks for "each test child's eight-row mean Manhattan distance", but cluster() only receives the two feature arrays, the rows are shuffled, and the scorer forbids a test row's group from depending on other test rows. Child identity of the test rows is therefore unavailable, and the one place where child structure exists (the two crawling segments of a child) is a task effect, not a child effect.

Premise tested on the data (labels used only for evaluation, never in the method):
- Within-child segment distances are not smaller than between-child ones in any of the five feature sets (mix 27.7 vs 26.6, autocorr 30.1 vs 29.1, spectr 27.2 vs 26.2, tsfresh 29.2 vs 28.1, rqa 22.4 vs 23.3). Only same-child crawling pairs are close (8-12 vs ~27), i.e. the similarity comes from the shared task.
- Each child does all 7 tasks, so its eight-row mean distance profile is a mixture over tasks. Simulation with true task groups as reference: the child's best task matches a segment's own task only 13-24% of the time (chance 14%), and giving a whole child one group scores 0.15-0.24 against 0.85-0.99 for the row's own nearest training row.

Scores: no scorer call was made, because the idea cannot be implemented under the rules and its mechanism is contradicted by the data; a feasible variant would have to drop the child level entirely (row-level neighbour smoothing), which is a different idea and not a rescue.

Most likely reason: the features carry task information, not child information - segments of one child are no closer to each other than to other children's segments, and averaging over a child's eight segments averages away the task signal rather than reinforcing it. (guess: the exact strictness of the scorer's independence check.)
