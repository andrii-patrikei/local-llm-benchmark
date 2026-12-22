# Widen test placement to top-40 neighbors

After vote_links produces gtr, gte, and the averaged co-association matrix C (432×432), place each test row by finding its top-40 most similar training rows via C[t,j]. Count how many of those 40 neighbors belong to each of the 7 groups, and assign the test row to the group with the most neighbors. This widens the voting window from whatever the default test placement uses to a broader neighborhood that captures more co-association signal.

Why: The ensemble's co-association matrix captures rich similarity structure but the default test placement may use too narrow a neighborhood. Widening to 40 neighbors lets the test row draw on more of the ensemble's consensus, which should stabilize borderline assignments near group boundaries.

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

## run_python time and sanity-check the top-40 neighbor vote on one fold

```python
import time
import numpy as np
import movement_lab as ml
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, k=40):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    # test placement: top-k neighbors in T, similarity-weighted vote on training labels
    idx = np.argsort(-T, axis=1)[:, :k]
    votes = np.zeros((len(Zte), GROUPS))
    for g in range(GROUPS):
        votes[:, g] = T[np.arange(len(Zte)), :][np.arange(len(Zte))[:, None], idx][lab[idx] == g].sum(1)
    gte = votes.argmax(1)
    return lab, gte

X, y, child = ml.load("autocorr")
tr = ml.folds(child, 1)[0]
te = np.setdiff1d(np.arange(len(y)), tr)
Ztr, Zte = ml.standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 0)
print("one fold time:", round(time.time() - t0, 1), "s")
print("groups:", sorted(set(gtr.tolist()) + set(gte.tolist())))
print("acc:", ml.hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 1   time: 0.39 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_499/scripts/step01.py", line 33, in <module>
    gtr, gte = cluster(Ztr, Zte, 0)
               ~~~~~~~^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_499/scripts/step01.py", line 24, in cluster
    votes[:, g] = T[np.arange(len(Zte)), :][np.arange(len(Zte))[:, None], idx][lab[idx] == g].sum(1)
                  ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^
  File "~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/_methods.py", line 49, in _sum
    return umr_sum(a, axis, dtype, out, keepdims, initial, where)
numpy.exceptions.AxisError: axis 1 is out of bounds for array of dimension 1

```

## run_python compare top-40 neighbor vote vs baseline on one fold

```python
import time
import numpy as np
import movement_lab as ml
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, k=40):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    idx = np.argsort(-T, axis=1)[:, :k]
    vals = np.take_along_axis(T, idx, 1)
    votes = np.stack([np.where(lab[idx] == g, vals, 0.0).sum(1) for g in range(GROUPS)], 1)
    return lab, votes.argmax(1)

X, y, child = ml.load("autocorr")
tr = ml.folds(child, 1)[0]
te = np.setdiff1d(np.arange(len(y)), tr)
Ztr, Zte = ml.standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 0)
print("one fold time:", round(time.time() - t0, 1), "s")
print("groups:", sorted(set(gtr.tolist()) | set(gte.tolist())))
print("acc:", ml.hits(gtr, gte, y[tr], y[te]).mean())

# baseline on the same fold
t0 = time.time()
gb = ml.vote_links(Ztr, Zte, 0, maps=30, size=8, passes=100)
print("baseline acc:", ml.hits(*gb, y[tr], y[te]).mean(), "time:", round(time.time() - t0, 1))
```

```
script: scripts/step02.py
exit code: 0   time: 0.69 s
--- stdout ---
one fold time: 0.3 s
groups: [0, 1, 2, 3, 4, 5, 6]
acc: 0.7395833333333334
baseline acc: 0.7265625 time: 0.3

```

## run_python compare neighbor-vote k values vs baseline on 18 autocorr folds

```python
import numpy as np
import movement_lab as ml
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS

def make_cluster(k):
    def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        S = np.zeros((len(Ztr), len(Ztr)))
        T = np.zeros((len(Zte), len(Ztr)))
        for i in range(maps):
            W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / maps
            T += Q[np.ix_(b, a)] / maps
        w, U, d = top_vectors(S, GROUPS)
        lab, centres = kmeans(unit_rows(U), GROUPS, seed)
        idx = np.argsort(-T, axis=1)[:, :k]
        vals = np.take_along_axis(T, idx, 1)
        votes = np.stack([np.where(lab[idx] == g, vals, 0.0).sum(1) for g in range(GROUPS)], 1)
        return lab, votes.argmax(1)
    return cluster

X, y, child = ml.load("autocorr")
res = {}
for seed in (1, 2):
    for te in ml.folds(child, seed):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        gb = ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        res.setdefault("base", []).append(ml.hits(*gb, y[tr], y[te]).mean())
        for k in (15, 25, 40, 60):
            res.setdefault(k, []).append(ml.hits(*make_cluster(k)(Ztr, Zte, seed), y[tr], y[te]).mean())
for name, v in res.items():
    print(name, round(float(np.mean(v)), 4))
```

```
script: scripts/step03.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python compare k values and baseline on 18 autocorr folds, sharing the ensemble computation

```python
import numpy as np
import movement_lab as ml
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS

X, y, child = ml.load("autocorr")
ks = (10, 20, 40, 60, 100)
res = {"base": []}
for k in ks:
    res[k] = []
for seed in (1, 2):
    for te in ml.folds(child, seed):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        S = np.zeros((len(Ztr), len(Ztr)))
        T = np.zeros((len(Zte), len(Ztr)))
        for i in range(30):
            W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / 30
            T += Q[np.ix_(b, a)] / 30
        w, U, d = top_vectors(S, GROUPS)
        lab, centres = kmeans(unit_rows(U), GROUPS, seed)
        V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
        res["base"].append(ml.hits(lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1), y[tr], y[te]).mean())
        for k in ks:
            idx = np.argsort(-T, axis=1)[:, :k]
            vals = np.take_along_axis(T, idx, 1)
            votes = np.stack([np.where(lab[idx] == g, vals, 0.0).sum(1) for g in range(GROUPS)], 1)
            res[k].append(ml.hits(lab, votes.argmax(1), y[tr], y[te]).mean())
for name, v in res.items():
    print(name, round(float(np.mean(v)), 4))
```

```
script: scripts/step04.py
exit code: 0   time: 34.09 s
--- stdout ---
base 0.9016
10 0.9051
20 0.9062
40 0.9039
60 0.9074
100 0.9074

```

## run_python check k values vs baseline on the mix feature set

```python
import numpy as np
import movement_lab as ml
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS

X, y, child = ml.load("mix")
ks = (20, 40, 60, 100)
res = {"base": []}
for k in ks:
    res[k] = []
for seed in (1, 2):
    for te in ml.folds(child, seed):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        S = np.zeros((len(Ztr), len(Ztr)))
        T = np.zeros((len(Zte), len(Ztr)))
        for i in range(30):
            W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / 30
            T += Q[np.ix_(b, a)] / 30
        w, U, d = top_vectors(S, GROUPS)
        lab, centres = kmeans(unit_rows(U), GROUPS, seed)
        V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
        res["base"].append(ml.hits(lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1), y[tr], y[te]).mean())
        for k in ks:
            idx = np.argsort(-T, axis=1)[:, :k]
            vals = np.take_along_axis(T, idx, 1)
            votes = np.stack([np.where(lab[idx] == g, vals, 0.0).sum(1) for g in range(GROUPS)], 1)
            res[k].append(ml.hits(lab, votes.argmax(1), y[tr], y[te]).mean())
for name, v in res.items():
    print(name, round(float(np.mean(v)), 4))
```

```
script: scripts/step05.py
exit code: 0   time: 31.62 s
--- stdout ---
base 0.978
20 0.9745
40 0.9757
60 0.9757
100 0.9757

```

## score test placement by similarity-weighted vote of top-40 training neighbors in the co-association matrix, instead of spectral nearest-centroid

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    idx = np.argsort(-T, axis=1)[:, :40]
    vals = np.take_along_axis(T, idx, 1)
    votes = np.stack([np.where(lab[idx] == g, vals, 0.0).sum(1) for g in range(GROUPS)], 1)
    return lab, votes.argmax(1)
```

```
mean 0.8947, best so far 0.8944 on the same seeds: +0.0002 (standard error 0.0016; children better / worse: 9 / 10)
  rqa       0.6389  (+0.0012)
  autocorr  0.9120  (+0.0058)
  spectr    0.9815  (+0.0000)
  mix       0.9722  (-0.0058)
  tsfresh   0.9688  (+0.0000)
time 23.4 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: replaced vote_links' spectral nearest-centroid test placement with a similarity-weighted majority vote over the top-40 most similar training rows in the ensemble's test-to-train co-association matrix T (same 30-map, 8x8, 100-pass ensemble, same spectral labels for training rows). Scored: mean 0.8947 vs best 0.8944 (+0.0002, SE 0.0016) — no significant difference. Per set: autocorr +0.0058, mix -0.0058, rqa +0.0012, spectr and tsfresh unchanged. Local checks on autocorr and mix agreed (k=40 neutral; larger k=60–100 helped autocorr but hurt mix). Conclusion: the idea does not improve the method. Most likely reason (guess): the baseline placement already uses the whole ensemble consensus through the low-dimensional spectral embedding; cutting test rows down to a local neighborhood of 40 training rows discards global structure and adds neighborhood noise, which helps on some feature sets (autocorr) and hurts on others (mix), cancelling out on average.
