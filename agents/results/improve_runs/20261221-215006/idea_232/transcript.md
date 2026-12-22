# Joint spectral reading of map votes

Call vote_links 30 times with maps=1 and different seeds, retaining its training and test groups. Form the joint co-association matrix C by averaging equality indicators over all 30 calls and both row sets; embed C with top_vectors(C, 7), apply unit_rows and kmeans_7-style k=7 clustering, and return the resulting training and test groups.

Why: This reads all map evidence jointly instead of averaging separate readings. Joint spectral embedding can exploit consistent links that disappear when each map is read independently.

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

## run_python Test the joint co-association idea on one fold, check time and group counts

```python
import time
import numpy as np
from movement_lab import vote_links, top_vectors, unit_rows, kmeans, GROUPS, load, standardize, hits, folds

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n_tr, n_te = len(Ztr), len(Zte)
    runs = 30
    Ltr = np.empty((runs, n_tr), int)
    Lte = np.empty((runs, n_te), int)
    for j in range(runs):
        a, b = vote_links(Ztr, Zte, seed * 1000 + j, maps=1, size=8, passes=100)
        Ltr[j], Lte[j] = a, b
    eq = (Ltr[:, None, :] == Ltr[None, :, :]).mean(0)
    w, U, d = top_vectors(eq, GROUPS)
    lab = kmeans(unit_rows(U), GROUPS, seed)[0]
    votes = np.empty((runs, n_te), int)
    for j in range(runs):
        M = np.arange(GROUPS)
        for g in range(GROUPS):
            m = Ltr[j] == g
            if m.any():
                M[g] = np.bincount(lab[m], minlength=GROUPS).argmax()
        votes[j] = M[Lte[j]]
    counts = np.stack([(votes == g).sum(0) for g in range(GROUPS)])
    return lab, counts.argmax(0)

X, y, child = load("autocorr")
f = folds(child, 1, k=9)
te = f[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time()-t0, 1), "s")
print("train groups:", sorted(set(gtr.tolist())), "test groups:", sorted(set(gte.tolist())))
print("acc:", hits(gtr, gte, y[tr], y[te]))

```

```
script: scripts/step01.py
exit code: 1   time: 3.22 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_232/scripts/step01.py", line 34, in <module>
    gtr, gte = cluster(Ztr, Zte, 1)
               ~~~~~~~^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_232/scripts/step01.py", line 15, in cluster
    w, U, d = top_vectors(eq, GROUPS)
              ~~~~~~~~~~~^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_232/movement_lab.py", line 193, in top_vectors
    w, v = np.linalg.eigh(A / d[:, None] / d)
                          ~~~~~~~~~~~~~~~^~~
ValueError: operands could not be broadcast together with shapes (30,384) (30,) 

```

## run_python Rerun with fixed broadcasting; check time, groups, accuracy on one fold

```python
import time
import numpy as np
from movement_lab import vote_links, top_vectors, unit_rows, kmeans, GROUPS, load, standardize, hits, folds

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n_tr, n_te = len(Ztr), len(Zte)
    runs = 30
    Ltr = np.empty((runs, n_tr), int)
    Lte = np.empty((runs, n_te), int)
    for j in range(runs):
        a, b = vote_links(Ztr, Zte, seed * 1000 + j, maps=1, size=8, passes=100)
        Ltr[j], Lte[j] = a, b
    eq = (Ltr[:, :, None] == Ltr[:, None, :]).mean(0)
    w, U, d = top_vectors(eq, GROUPS)
    lab = kmeans(unit_rows(U), GROUPS, seed)[0]
    votes = np.empty((runs, n_te), int)
    for j in range(runs):
        M = np.arange(GROUPS)
        for g in range(GROUPS):
            m = Ltr[j] == g
            if m.any():
                M[g] = np.bincount(lab[m], minlength=GROUPS).argmax()
        votes[j] = M[Lte[j]]
    counts = np.stack([(votes == g).sum(0) for g in range(GROUPS)])
    return lab, counts.argmax(0)

X, y, child = load("autocorr")
f = folds(child, 1, k=9)
te = f[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time()-t0, 1), "s")
print("train groups:", sorted(set(gtr.tolist())), "test groups:", sorted(set(gte.tolist())))
print("acc:", hits(gtr, gte, y[tr], y[te]))

```

```
script: scripts/step02.py
exit code: 0   time: 3.2 s
--- stdout ---
time 3.1 s
train groups: [0, 1, 2, 3, 4, 5, 6] test groups: [0, 1, 2, 3, 4, 5, 6]
acc: [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True False  True  True False  True  True  True  True  True  True False]

```

## run_python Local head-to-head on autocorr, seeds 0 and 1 (18 folds each)

```python
import numpy as np
from movement_lab import vote_links, top_vectors, unit_rows, kmeans, GROUPS, score

def joint(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    runs = 30
    Ltr = np.empty((runs, len(Ztr)), int)
    Lte = np.empty((runs, len(Zte)), int)
    for j in range(runs):
        a, b = vote_links(Ztr, Zte, seed * 1000 + j, maps=1, size=8, passes=100)
        Ltr[j], Lte[j] = a, b
    eq = (Ltr[:, :, None] == Ltr[:, None, :]).mean(0)
    w, U, d = top_vectors(eq, GROUPS)
    lab = kmeans(unit_rows(U), GROUPS, seed)[0]
    votes = np.empty((runs, len(Zte)), int)
    for j in range(runs):
        M = np.arange(GROUPS)
        for g in range(GROUPS):
            m = Ltr[j] == g
            if m.any():
                M[g] = np.bincount(lab[m], minlength=GROUPS).argmax()
        votes[j] = M[Lte[j]]
    counts = np.stack([(votes == g).sum(0) for g in range(GROUPS)])
    return lab, counts.argmax(0)

def best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

print("joint :", score(joint, sets=("autocorr",), seeds=(0, 1)))
print("best  :", score(best, sets=("autocorr",), seeds=(0, 1)))

```

```
script: scripts/step03.py
exit code: 0   time: 42.3 s
--- stdout ---
joint : {'autocorr': 0.9108796296296297, 'mean': 0.9108796296296297}
best  : {'autocorr': 0.8993055555555556, 'mean': 0.8993055555555556}

```

## score Joint spectral reading: co-association of 30 single-map vote_links readings, spectral embedding + kmeans; test rows by aligned majority vote

```python
import numpy as np
from movement_lab import vote_links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    runs = 30
    Ltr = np.empty((runs, len(Ztr)), int)
    Lte = np.empty((runs, len(Zte)), int)
    for j in range(runs):
        a, b = vote_links(Ztr, Zte, seed * 1000 + j, maps=1, size=8, passes=100)
        Ltr[j], Lte[j] = a, b
    # joint co-association over the training rows: how often two segments share a group
    eq = (Ltr[:, :, None] == Ltr[:, None, :]).mean(0)
    w, U, d = top_vectors(eq, GROUPS)
    lab = kmeans(unit_rows(U), GROUPS, seed)[0]
    # test rows: align each run's labels to the joint labels, then majority vote per row
    votes = np.empty((runs, len(Zte)), int)
    for j in range(runs):
        M = np.arange(GROUPS)
        for g in range(GROUPS):
            m = Ltr[j] == g
            if m.any():
                M[g] = np.bincount(lab[m], minlength=GROUPS).argmax()
        votes[j] = M[Lte[j]]
    counts = np.stack([(votes == g).sum(0) for g in range(GROUPS)])
    return lab, counts.argmax(0)

```

```
mean 0.8968, best so far 0.8944 on the same seeds: +0.0023 (standard error 0.0024; children better / worse: 20 / 19)
  rqa       0.6470  (+0.0093)
  autocorr  0.9074  (+0.0012)
  spectr    0.9826  (+0.0012)
  mix       0.9757  (-0.0023)
  tsfresh   0.9711  (+0.0023)
time 36.5 s. Score calls left: 2.
```

## run_python Local check: plain vs agreement-weighted vote on rqa, seed 0 (9 folds each)

```python
import numpy as np
from movement_lab import vote_links, top_vectors, unit_rows, kmeans, GROUPS, score

def joint(Ztr, Zte, seed, weighted=False):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    runs = 30
    Ltr = np.empty((runs, len(Ztr)), int)
    Lte = np.empty((runs, len(Zte)), int)
    for j in range(runs):
        a, b = vote_links(Ztr, Zte, seed * 1000 + j, maps=1, size=8, passes=100)
        Ltr[j], Lte[j] = a, b
    eq = (Ltr[:, :, None] == Ltr[:, None, :]).mean(0)
    w, U, d = top_vectors(eq, GROUPS)
    lab = kmeans(unit_rows(U), GROUPS, seed)[0]
    votes = np.empty((runs, len(Zte)), int)
    M = np.empty((runs, GROUPS), int)
    for j in range(runs):
        for g in range(GROUPS):
            m = Ltr[j] == g
            M[j, g] = np.bincount(lab[m], minlength=GROUPS).argmax() if m.any() else g
        votes[j] = M[j][Lte[j]]
    if weighted:
        agree = np.array([np.mean(lab == M[j][Ltr[j]]) for j in range(runs)])
        ww = np.maximum(agree, 1e-3) ** 4
        counts = np.zeros((GROUPS, len(Zte)))
        for g in range(GROUPS):
            counts[g] = (ww[:, None] * (votes == g)).sum(0)
    else:
        counts = np.stack([(votes == g).sum(0) for g in range(GROUPS)])
    return lab, counts.argmax(0)

print("plain    :", score(lambda a, b, s: joint(a, b, s), sets=("rqa",), seeds=(0,)))
print("weighted :", score(lambda a, b, s: joint(a, b, s, True), sets=("rqa",), seeds=(0,)))

```

```
script: scripts/step04.py
exit code: 0   time: 27.23 s
--- stdout ---
plain    : {'rqa': 0.6388888888888888, 'mean': 0.6388888888888888}
weighted : {'rqa': 0.6412037037037037, 'mean': 0.6412037037037037}

```

## finish 

```
Done.
```

## Summary

Built: joint spectral reading of map votes. 30 calls of vote_links(maps=1, size=8, passes=100) with distinct seeds give 30 labelings of all rows. A co-association matrix over the training rows (mean equality indicator across runs) is embedded with top_vectors(C,7) + unit_rows + kmeans k=7 to get the joint training groups; test rows are assigned independently by majority vote after aligning each run's labels to the joint groups (the scorer forbids test groups depending on other test rows, so the embedding uses training rows only — a deviation from the idea's "both row sets"). Score on 5 sets, 5 seeds: mean 0.8968 vs best 0.8944 (+0.0023, SE 0.0024, children 20 better / 19 worse) — within the noise band, though positive on 4/5 sets with the largest gain on rqa (+0.009). A local check of agreement-weighted voting on rqa showed no real gain (1 segment), so I did not spend the last score call. Likely reason: averaging hard equality indicators over 30 maps fuses essentially the same evidence as vote_links' averaging of normalized link matrices — the two readings differ only in discretization, so they land in the same accuracy regime. The rqa gain suggests hard co-association may slightly help on the weak feature set (guess, not tested across seeds).
