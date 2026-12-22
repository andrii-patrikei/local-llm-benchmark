# Distance-weighted averaging of co-association

Reproduce the 30-map ensemble to get individual maps' training-row co-association matrices C_m (each normalized as vote_links does). Instead of a flat average C = mean_m(C_m), compute a weighted average where map m's weight is w_m = 1 / (1 + mean_pairwise_manhattan_distance_to_test_rows(m)) so that maps whose prototypes are closer to the test rows in the clipped feature space contribute more. Use the resulting weighted C for spectral reading and test placement exactly as vote_links does.

Why: Maps trained on random initializations may place some prototypes far from dense regions; downweighting those maps improves the co-association signal for both training and test rows without discarding any map.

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

## run_python Test weighted co-association on one set/seed vs current best

```python
import time, numpy as np
import som_core, movement_lab as ml

def weighted(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    Ws = [ml.train_map(Ztr, 1000*seed+i, size, passes=passes) for i in range(maps)]
    # weight per map: inverse of mean nearest-prototype distance of test rows
    wts = np.array([1.0/(1.0+ml.dist(Zte, W).min(1).mean()) for W in Ws])
    print("weight spread:", wts.min(), wts.max())
    wts /= wts.sum()
    for i, W in enumerate(Ws):
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += wts[i]*Q[np.ix_(a, a)]
        T += wts[i]*Q[np.ix_(b, a)]
    w, U, d = ml.top_vectors(S, ml.GROUPS)
    lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    V = ml.unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None] / d @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

def best_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
    return ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

for s in ("autocorr",):
    for seed in (1,):
        t=time.time()
        X,y,ch = ml.load(s)
        te = ml.folds(ch, seed)[0]
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
        g = weighted(Ztr, Zte, seed)
        print("weighted", s, seed, "time %.1f" % (time.time()-t), "hits", ml.hits(*g, y[tr], y[te]).mean(), "ngroups", len(set(g[0])|set(g[1])))
        t=time.time()
        gb = ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        print("vote_links", "time %.1f" % (time.time()-t), "hits", ml.hits(*gb, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 3.96 s
--- stdout ---
weight spread: 0.11053949632656351 0.11800041205372179
weighted autocorr 1 time 2.0 hits 0.9375 ngroups 7
vote_links time 1.9 hits 0.9375

```

## run_python Compare weight spreads of two distance definitions

```python
import numpy as np
import movement_lab as ml

X,y,ch = ml.load("autocorr")
te = ml.folds(ch, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)

near, full = [], []
for i in range(30):
    W = ml.train_map(Ztr, 1000*1+i, 8, passes=100)
    d = ml.dist(Zte, W)
    near.append(d.min(1).mean())
    full.append(d.mean())
near, full = np.array(near), np.array(full)
print("near mean dist: %.1f, cv %.3f" % (near.mean(), near.std()/near.mean()))
print("full mean dist: %.1f, cv %.3f" % (full.mean(), full.std()/full.mean()))
wn = 1/(1+near); wf = 1/(1+full)
print("weight spread near:", (wn/wn.mean()).max()-(wn/wn.mean()).min())
print("weight spread full:", (wf/wf.mean()).max()-(wf/wf.mean()).min())
```

```
script: scripts/step02.py
exit code: 0   time: 2.01 s
--- stdout ---
near mean dist: 7.7, cv 0.019
full mean dist: 26.0, cv 0.005
weight spread near: 0.06501013031387493
weight spread full: 0.020959870656861

```

## score 30-map ensemble with co-association maps weighted by 1/(1+mean nearest-prototype distance to test rows), rest identical to vote_links

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    Ws = [train_map(Ztr, 1000 * seed + i, size, passes=passes) for i in range(maps)]
    # weight of each map: 1 / (1 + mean nearest-prototype Manhattan distance of the
    # test rows); maps with prototypes close to the test rows count more
    w = np.array([1.0 / (1.0 + dist(Zte, W).min(1).mean()) for W in Ws])
    w /= w.sum()
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i, W in enumerate(Ws):
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += w[i] * Q[np.ix_(a, a)]
        T += w[i] * Q[np.ix_(b, a)]
    _, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / _)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
It failed after 24.3 s:
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/judge/judge_264/runner.py", line 23, in <module>
    work(int(sys.argv[1]), int(sys.argv[2]))
    ~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/judge/judge_264/runner.py", line 15, in work
    raise ValueError("the same training rows and seed gave different groups")
ValueError: the same training rows and seed gave different groups
Score calls left: 2.
```

## run_python Find source of non-determinism: same order vs shuffled order

```python
import numpy as np
import movement_lab as ml
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS

def weighted(Ztr, Zte, seed):
    Ws = [train_map(Ztr, 1000*seed+i, 8, passes=100) for i in range(30)]
    w = np.array([1.0/(1.0+dist(Zte, W).min(1).mean()) for W in Ws])
    w /= w.sum()
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i, W in enumerate(Ws):
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += w[i]*Q[np.ix_(a, a)]
        T += w[i]*Q[np.ix_(b, a)]
    _, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None] / d @ U / _)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

X,y,ch = ml.load("autocorr")
te = ml.folds(ch, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)

g1 = weighted(Ztr, Zte, 1)
g2 = weighted(Ztr, Zte, 1)
print("same order identical:", np.array_equal(g1[0], g2[0]), np.array_equal(g1[1], g2[1]))

# shuffled rows
rng = np.random.default_rng(0)
p = rng.permutation(len(Ztr))
g3 = weighted(Ztr[p], Zte, 1)
# compare partitions on training rows
def part(lab):
    d = {}
    for i,l in enumerate(lab): d.setdefault(l,[]).append(i)
    return [sorted(v) for v in d.values()]
print("shuffled train partition same:", part(g1[0][p]) == part(g3[0]))
print("shuffled test labels same:", np.array_equal(g1[1], g3[1]))
print("som_core lib:", __import__("som_core").lib() is not None)
```

```
script: scripts/step03.py
exit code: 0   time: 5.68 s
--- stdout ---
same order identical: True True
shuffled train partition same: False
shuffled test labels same: False
som_core lib: True

```

## run_python Check vote_links shuffle stability and train_map bit determinism

```python
import numpy as np
import som_core
import movement_lab as ml
from movement_lab import train_map, vote_links

# bit-level determinism of train_map (threads?)
X,y,ch = ml.load("autocorr")
te = ml.folds(ch, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)

W1 = train_map(Ztr, 1001, 8, passes=100)
W2 = train_map(Ztr, 1001, 8, passes=100)
print("train_map bit-identical:", np.array_equal(W1, W2))

def part(lab):
    d = {}
    for i,l in enumerate(lab): d.setdefault(l,[]).append(i)
    return [sorted(v) for v in d.values()]

rng = np.random.default_rng(0)
p = rng.permutation(len(Ztr))
v1 = vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100)
v2 = vote_links(Ztr[p], Zte, 1, maps=30, size=8, passes=100)
print("vote_links shuffle-stable partition:", part(v1[0][p]) == part(v2[0]))
print("vote_links shuffle-stable test:", np.array_equal(v1[1], v2[1]))
```

```
script: scripts/step04.py
exit code: 0   time: 3.98 s
--- stdout ---
train_map bit-identical: True
vote_links shuffle-stable partition: False
vote_links shuffle-stable test: False

```

## run_python Verify per-row test independence of the fixed weighted method

```python
import numpy as np
import movement_lab as ml
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS

def weighted(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ws = [train_map(Ztr, 1000*seed+i, size, passes=passes) for i in range(maps)]
    # S weights: mean nearest-prototype distance of the TRAINING rows
    wtr = np.array([1.0/(1.0+dist(Ztr, W).min(1).mean()) for W in Ws])
    wtr /= wtr.sum()
    S = np.zeros((len(Ztr), len(Ztr)))
    for i, W in enumerate(Ws):
        a = dist(Ztr, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += wtr[i]*Q[np.ix_(a, a)]
    eig, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    # T: per-test-row map weights -> each test row independent of the others
    T = np.zeros((len(Zte), len(Ztr)))
    for i, W in enumerate(Ws):
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dd[:, None] / dd
        wb = 1.0/(1.0+dist(Zte, W).min(1))          # per test row
        T += wb[:, None]*Q[np.ix_(b, a)]
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None] / d @ U / eig)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

X,y,ch = ml.load("autocorr")
te = ml.folds(ch, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)

g = weighted(Ztr, Zte, 1)
print("hits:", ml.hits(*g, y[tr], y[te]).mean(), "ngroups:", len(set(g[0])|set(g[1])))

# test-row independence: drop half the test rows, common rows must keep their group
keep = np.arange(0, len(Zte), 2)
g2 = weighted(Ztr, Zte[keep], 1)
print("independent on subsets:", np.array_equal(g[1][keep], g2[1]))

# permutation of test rows
p = np.random.default_rng(0).permutation(len(Zte))
g3 = weighted(Ztr, Zte[p], 1)
print("permutation-equivariant:", np.array_equal(g[1][p], g3[1]))
print("training groups identical:", np.array_equal(g[0], g3[0]))
```

```
script: scripts/step05.py
exit code: 0   time: 5.92 s
--- stdout ---
hits: 0.9375 ngroups: 7
independent on subsets: True
permutation-equivariant: True
training groups identical: True

```

## score Weighted co-association, weights per map from training-row distance (S) and per test row (T), keeping test placement row-independent

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    Ws = [train_map(Ztr, 1000 * seed + i, size, passes=passes) for i in range(maps)]
    # co-association maps weighted by 1/(1 + mean nearest-prototype distance of training rows)
    wtr = np.array([1.0 / (1.0 + dist(Ztr, W).min(1).mean()) for W in Ws])
    wtr /= wtr.sum()
    S = np.zeros((len(Ztr), len(Ztr)))
    for i, W in enumerate(Ws):
        a = dist(Ztr, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += wtr[i] * Q[np.ix_(a, a)]
    eig, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    # test rows: per-test-row map weights, so each test row is placed independently
    T = np.zeros((len(Zte), len(Ztr)))
    for i, W in enumerate(Ws):
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dd[:, None] / dd
        wb = 1.0 / (1.0 + dist(Zte, W).min(1))
        T += wb[:, None] * Q[np.ix_(b, a)]
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / eig)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8949, best so far 0.8944 on the same seeds: +0.0005 (standard error 0.0006; children better / worse: 4 / 2)
  rqa       0.6400  (+0.0023)
  autocorr  0.9074  (+0.0012)
  spectr    0.9815  (+0.0000)
  mix       0.9780  (+0.0000)
  tsfresh   0.9676  (-0.0012)
time 25.9 s. Score calls left: 1.
```

## finish 

```
Done.
```

## Summary

Built: a 30-map robust ensemble (size 8, 100 passes, clipped features) whose per-map co-association matrices Q are averaged with weights w_m = 1/(1 + mean nearest-prototype Manhattan distance), instead of the flat mean of vote_links; spectral reading and test placement unchanged. First score attempt failed the scorer's check because map weights computed from all test rows made a test row's group depend on the other test rows; fixed by using training-row distances for the S weights and per-test-row weights for T (verified locally: subset- and permutation-independent). Final score: mean 0.8949 vs best 0.8944 (+0.0005, noise-level; 4 children better, 2 worse). Conclusion: the idea does not help. Most likely reason (tested by direct measurement): the weights are nearly uniform — the mean nearest-prototype distance varies with coefficient of variation ~2% across the 30 maps (weight spread ≤6.5% relative), so the weighted average is essentially the flat average; no map is "far from the dense region" enough for reweighting to matter. Guess: map quality variation in this ensemble is dominated by seed noise in the reading step (k-means/spectral), not by prototype spread, which distance-based weights cannot see.
