# Distance-confidence-weighted map links

In each map, compute D=dist(Ztr,W) and retain its best and second-best nodes. Replace each link count by exp(-(D_second-D_best)) and symmetrize the weighted link matrix; spectrally read each map with the same procedure as read_links, then use the existing 30-map vote. Keep maps=30, size=8, passes=100 and clipping at 3.

Why: A large best/second-best distance margin identifies a confident link, whereas nearly tied nodes produce ambiguous links. Confidence weighting should preserve the useful link reading while reducing noise from heavy-tailed feature values.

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

## run_python check weighted-vote runs, timing, group count, accuracy on one set/seed

```python
import numpy as np, time
from movement_lab import train_map, dist, top_vectors, unit_rows, kmeans, GROUPS, load, standardize, hits, folds

def wvote(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        D = dist(Ztr, W)
        a = D.argmin(1)
        two = np.argsort(D, axis=1)[:, :2]
        D1 = D[np.arange(len(Ztr)), two[:, 0]]
        D2 = D[np.arange(len(Ztr)), two[:, 1]]
        w = np.exp(-(D2 - D1))
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (two[:, 0], two[:, 1]), w)
        C += C.T
        np.add.at(C.diagonal(), a, 2.0 * w)
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        b = dist(Zte, W).argmin(1)
        T += Q[np.ix_(b, a)] / maps
    w2, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w2)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
te = folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
lab, gl = wvote(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1)
print("time", round(time.time()-t0,1), "groups train", len(set(lab)), "groups test", len(set(gl)))
print("acc", hits(lab, gl, y[tr], y[te]))

```

```
script: scripts/step01.py
exit code: 1   time: 0.15 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_208/scripts/step01.py", line 33, in <module>
    lab, gl = wvote(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1)
              ~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_208/scripts/step01.py", line 17, in wvote
    np.add.at(C.diagonal(), a, 2.0 * w)
    ~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^
ValueError: array to perform in place operation on is read-only

```

## run_python fixed diagonal accumulation; compare weighted vs baseline on one fold

```python
import numpy as np, time
from movement_lab import train_map, dist, top_vectors, unit_rows, kmeans, GROUPS, load, standardize, hits, folds

def wvote(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        D = dist(Ztr, W)
        a = D.argmin(1)
        two = np.argsort(D, axis=1)[:, :2]
        D1 = D[np.arange(len(Ztr)), two[:, 0]]
        D2 = D[np.arange(len(Ztr)), two[:, 1]]
        w = np.exp(-(D2 - D1))
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (two[:, 0], two[:, 1]), w)
        C += C.T
        diag = np.zeros(len(W))
        np.add.at(diag, a, 2.0 * w)
        C[np.arange(len(W)), np.arange(len(W))] += diag
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        b = dist(Zte, W).argmin(1)
        T += Q[np.ix_(b, a)] / maps
    w2, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w2)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
te = folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
lab, gl = wvote(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1)
print("time", round(time.time()-t0,1), "groups train", len(set(lab)), "groups test", len(set(gl)))
print("acc", hits(lab, gl, y[tr], y[te]))

# also compare unweighted (count) version of the same pipeline on same fold
def vvote_count(Ztr, Zte, seed, maps=30, size=8, passes=100):
    from movement_lab import vote_links
    return vote_links(Ztr, Zte, seed, maps=maps, size=size, passes=passes)
t0=time.time()
lab2, gl2 = vvote_count(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1)
print("baseline time", round(time.time()-t0,1), "acc", hits(lab2, gl2, y[tr], y[te]))

```

```
script: scripts/step02.py
exit code: 0   time: 4.61 s
--- stdout ---
time 2.3 groups train 7 groups test 7
acc [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False]
baseline time 2.1 acc [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False]

```

## run_python weighted vote on rqa and spectr, two seeds

```python
import numpy as np, time
from movement_lab import score
from movement_lab import vote_links, load, standardize, hits, folds, train_map, dist, top_vectors, unit_rows, kmeans, GROUPS

def wvote(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        D = dist(Ztr, W)
        a = D.argmin(1)
        two = np.argsort(D, axis=1)[:, :2]
        D1 = D[np.arange(len(Ztr)), two[:, 0]]
        D2 = D[np.arange(len(Ztr)), two[:, 1]]
        w = np.exp(-(D2 - D1))
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (two[:, 0], two[:, 1]), w)
        C += C.T
        diag = np.zeros(len(W))
        np.add.at(diag, a, 2.0 * w)
        C[np.arange(len(W)), np.arange(len(W))] += diag
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        b = dist(Zte, W).argmin(1)
        T += Q[np.ix_(b, a)] / maps
    w2, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w2)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0=time.time()
r = score(wvote, sets=("rqa","spectr"), seeds=(1,2), jobs=8)
print("weighted", r, round(time.time()-t0,1))

```

```
script: scripts/step03.py
exit code: 0   time: 16.38 s
--- stdout ---
weighted {'rqa': 0.6273148148148148, 'spectr': 0.9826388888888888, 'mean': 0.8049768518518519} 16.2

```

## run_python baseline vote_links on rqa and spectr, same seeds

```python
import numpy as np, time
from movement_lab import score, vote_links
t0=time.time()
r = score(lambda a,b,s: vote_links(np.clip(a,-3,3), np.clip(b,-3,3), s, maps=30, size=8, passes=100),
          sets=("rqa","spectr"), seeds=(1,2), jobs=8)
print("baseline", r, round(time.time()-t0,1))

```

```
script: scripts/step04.py
exit code: 0   time: 17.16 s
--- stdout ---
baseline {'rqa': 0.6400462962962963, 'spectr': 0.9814814814814815, 'mean': 0.8107638888888888} 17.0

```

## run_python weighted links with count-based diagonal on rqa/spectr, same seeds

```python
import numpy as np, time
from movement_lab import score, train_map, dist, top_vectors, unit_rows, kmeans, GROUPS

def wvote2(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        D = dist(Ztr, W)
        a = D.argmin(1)
        two = np.argsort(D, axis=1)[:, :2]
        D1 = D[np.arange(len(Ztr)), two[:, 0]]
        D2 = D[np.arange(len(Ztr)), two[:, 1]]
        w = np.exp(-(D2 - D1))
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (two[:, 0], two[:, 1]), w)
        C += C.T
        C += np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        b = dist(Zte, W).argmin(1)
        T += Q[np.ix_(b, a)] / maps
    w2, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w2)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0=time.time()
r = score(wvote2, sets=("rqa","spectr"), seeds=(1,2), jobs=8)
print("weighted+count-diag", r, round(time.time()-t0,1))

```

```
script: scripts/step05.py
exit code: 0   time: 12.14 s
--- stdout ---
weighted+count-diag {'rqa': 0.6388888888888888, 'spectr': 0.9826388888888888, 'mean': 0.8107638888888888} 12.1

```

## score confidence-weighted map links (exp margin) inside the 30-map vote

```python
import numpy as np
from movement_lab import train_map, dist, top_vectors, unit_rows, kmeans, GROUPS


def wvote2(Ztr, Zte, seed, maps=30, size=8, passes=100):
    """30-map vote as in vote_links, but each best/second-best link count is replaced
    by the confidence weight exp(-(D_second - D_best))."""
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        D = dist(Ztr, W)
        a = D.argmin(1)
        two = np.argsort(D, axis=1)[:, :2]
        D1 = D[np.arange(len(Ztr)), two[:, 0]]
        D2 = D[np.arange(len(Ztr)), two[:, 1]]
        w = np.exp(-(D2 - D1))
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (two[:, 0], two[:, 1]), w)
        C += C.T
        C += np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        b = dist(Zte, W).argmin(1)
        T += Q[np.ix_(b, a)] / maps
    w2, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w2)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    return wvote2(Ztr, Zte, seed)

```

```
mean 0.8919, best so far 0.8944 on the same seeds: -0.0025 (standard error 0.0025; children better / worse: 17 / 20)
  rqa       0.6424  (+0.0046)
  autocorr  0.9074  (+0.0012)
  spectr    0.9838  (+0.0023)
  mix       0.9711  (-0.0069)
  tsfresh   0.9549  (-0.0139)
time 23.0 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: confidence-weighted map links inside the existing 30-map vote. For each map, D=dist(Ztr,W); each best/second-best co-occurrence count is replaced by exp(-(D_second-D_best)), symmetrized, node self-count diagonal kept count-based, then the identical vote/spectral/k-means pipeline (maps=30, size=8, passes=100, clip 3). Score on five sets, three seeds: mean 0.8919 vs best 0.8944 (-0.0025, within noise). Slightly better on rqa (+0.005), autocorr (+0.001), spectr (+0.002), slightly worse on mix (-0.007) and tsfresh (-0.014). Verdict: the idea does not improve the method. Most likely reason (guess, not tested): the exp-margin weights are nearly uniform across links, so the similarity matrix barely differs from the raw count version and mostly just rescales row sums; on the heavy-tailed sets (tsfresh, mix) the margin distribution is skewed enough that the mild reweighting slightly hurts the spectral embedding. The idea is discarded.
