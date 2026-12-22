# Cosine distance for test placement

After vote_links returns gtr (training groups), place test rows by cosine distance instead of Manhattan. Compute cosine distances between each test row and all 432 training rows in the clipped feature space (subtract column means before computing cosine similarity, so vectors point away from the centroid). Assign each test row to the majority group among its 10 nearest training rows by cosine distance, with weights 1/distance.

Why: Manhattan distances on 27 heavy-tailed features are sensitive to magnitude differences between children; cosine distance captures the direction (movement pattern shape) which is more likely to carry task identity, so boundary test rows get assigned by pattern rather than by absolute feature scale.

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

## run_python Test cosine-kNN test placement vs baseline vote_links on autocorr, seed 1

```python
import numpy as np, time
from movement_lab import load, standardize, folds, hits, vote_links

def base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def new(Ztr, Zte, seed, k=10):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = base(Ztr, Zte, seed)
    mu = Ztr.mean(0)
    A = Ztr - mu
    B = Zte - mu
    A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    S = B @ A.T
    out = np.empty(len(B), int)
    for i in range(len(B)):
        idx = np.argsort(-S[i], kind='stable')[:k]
        w = 1.0 / np.maximum(1.0 - S[i, idx], 1e-9)
        sc = np.bincount(gtr[idx], weights=w, minlength=7)
        out[i] = sc.argmax()
    return gtr, out

X, y, child = load("autocorr")
names = list(dict.fromkeys(child))
res_b, res_n = [], []
t0 = time.time()
for seed in (1,):
    for te in folds(child, seed, k=9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        hb = hits(*base(Ztr, Zte, seed), y[tr], y[te])
        hn = hits(*new(Ztr, Zte, seed), y[tr], y[te])
        res_b.append(hb.mean()); res_n.append(hn.mean())
print("base mean %.4f  new mean %.4f  time %.1fs" % (np.mean(res_b), np.mean(res_n), time.time()-t0))
print("folds base:", np.round(res_b,3))
print("folds new :", np.round(res_n,3))
```

```
script: scripts/step01.py
exit code: 0   time: 34.36 s
--- stdout ---
base mean 0.8981  new mean 0.8889  time 34.3s
folds base: [0.938 0.938 0.958 0.958 0.854 0.938 0.833 0.854 0.812]
folds new : [0.896 0.917 0.958 0.958 0.938 0.917 0.812 0.792 0.812]

```

## run_python Check cosine-kNN direction on rqa and tsfresh, seed 1

```python
import numpy as np, time
from movement_lab import load, standardize, folds, hits, vote_links

def base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def new(Ztr, Zte, seed, k=10):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = base(Ztr, Zte, seed)
    mu = Ztr.mean(0)
    A = Ztr - mu; B = Zte - mu
    A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    S = B @ A.T
    out = np.empty(len(B), int)
    for i in range(len(B)):
        idx = np.argsort(-S[i], kind='stable')[:k]
        w = 1.0 / np.maximum(1.0 - S[i, idx], 1e-9)
        out[i] = np.bincount(gtr[idx], weights=w, minlength=7).argmax()
    return gtr, out

t0 = time.time()
for s in ("rqa", "tsfresh"):
    X, y, child = load(s)
    rb, rn = [], []
    for te in folds(child, 1, k=9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        rb.append(hits(*base(Ztr, Zte, 1), y[tr], y[te]).mean())
        rn.append(hits(*new(Ztr, Zte, 1), y[tr], y[te]).mean())
    print("%s: base %.4f  new %.4f" % (s, np.mean(rb), np.mean(rn)), np.round(rn - rb, 3))
print("time %.1fs" % (time.time()-t0))
```

```
script: scripts/step02.py
exit code: 1   time: 30.29 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_461/scripts/step02.py", line 32, in <module>
    print("%s: base %.4f  new %.4f" % (s, np.mean(rb), np.mean(rn)), np.round(rn - rb, 3))
                                                                              ~~~^~~~
TypeError: unsupported operand type(s) for -: 'list' and 'list'

```

## run_python Check cosine-kNN direction on rqa and tsfresh, seed 1 (fixed)

```python
import numpy as np, time
from movement_lab import load, standardize, folds, hits, vote_links

def base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def new(Ztr, Zte, seed, k=10):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = base(Ztr, Zte, seed)
    mu = Ztr.mean(0)
    A = Ztr - mu; B = Zte - mu
    A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    S = B @ A.T
    out = np.empty(len(B), int)
    for i in range(len(B)):
        idx = np.argsort(-S[i], kind='stable')[:k]
        w = 1.0 / np.maximum(1.0 - S[i, idx], 1e-9)
        out[i] = np.bincount(gtr[idx], weights=w, minlength=7).argmax()
    return gtr, out

t0 = time.time()
for s in ("rqa", "tsfresh"):
    X, y, child = load(s)
    rb, rn = [], []
    for te in folds(child, 1, k=9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        rb.append(hits(*base(Ztr, Zte, 1), y[tr], y[te]).mean())
        rn.append(hits(*new(Ztr, Zte, 1), y[tr], y[te]).mean())
    rb, rn = np.array(rb), np.array(rn)
    print("%s: base %.4f  new %.4f  diff %s" % (s, rb.mean(), rn.mean(), np.round(rn-rb,3)))
print("time %.1fs" % (time.time()-t0))
```

```
script: scripts/step03.py
exit code: 0   time: 63.53 s
--- stdout ---
rqa: base 0.6319  new 0.6389  diff [ 0.062  0.042  0.021  0.     0.    -0.042 -0.021 -0.021  0.021]
tsfresh: base 0.9699  new 0.9606  diff [-0.021  0.021  0.021 -0.021  0.021 -0.021  0.021 -0.042 -0.062]
time 63.5s

```

## score vote_links training groups, test rows placed by 10-NN cosine kNN (weights 1/d) instead of the spectral projection

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    mu = Ztr.mean(0)
    A = Ztr - mu
    B = Zte - mu
    A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    S = B @ A.T
    out = np.empty(len(B), int)
    for i in range(len(B)):
        idx = np.argsort(-S[i], kind='stable')[:10]
        w = 1.0 / np.maximum(1.0 - S[i, idx], 1e-9)
        out[i] = np.bincount(gtr[idx], weights=w, minlength=7).argmax()
    return gtr, out
```

```
mean 0.8850, best so far 0.8944 on the same seeds: -0.0095 (standard error 0.0050; children better / worse: 13 / 26)
  rqa       0.6435  (+0.0058)
  autocorr  0.8924  (-0.0139)
  spectr    0.9722  (-0.0093)
  mix       0.9560  (-0.0220)
  tsfresh   0.9606  (-0.0081)
time 23.7 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the idea exactly as specified: keep vote_links (maps=30, size=8, passes=100, features clipped to ±3 sd) for the training groups, but place test rows by cosine distance instead of the spectral projection — center both parts by the training column means, unit-normalize, and assign each test row to the weighted majority (weights 1/(1−cosine similarity)) among its 10 nearest training rows. Local checks on autocorr/rqa/tsfresh (seed 1) gave −0.009/+0.007/−0.009 per set, and the full scorer gave mean 0.8850 vs best 0.8944 (−0.0095, se 0.005; worse on 4 of 5 sets, 13 children better / 26 worse). The change is worse, so I did not rescue it. Most likely reason: vote_links' spectral embedding already encodes task identity in a clean low-dimensional space where Euclidean placement works well, while cosine kNN on the raw 27 clipped features is noisy near group boundaries and the 1/d weights amplify a couple of close neighbours; also, clipping at 3 sd already removes most of the heavy-tail magnitude sensitivity that motivated the cosine idea (guess: the direction of the 27 features carries less task information than the map's learned embedding).
