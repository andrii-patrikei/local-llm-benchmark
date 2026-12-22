# Map-link similarity test placement

Rebuild the 30 maps and retain their training groups. For each map, obtain training and test best/second-best nodes; accumulate a test-to-training affinity whenever their nodes coincide or are linked. Assign each test row to the training group with the largest accumulated affinity, breaking ties by the existing groups.

Why: This places new segments through the ensemble’s learned topology rather than raw feature-space neighbours. It should be especially useful when a test segment’s absolute feature distances are misleading.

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

## run_python list folder

```python
import os
print(os.listdir('.'))
```

```
script: scripts/step01.py
exit code: 0   time: 0.03 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']

```

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python scratch (will rewrite cleanly)

```python
import numpy as np, time
from movement_lab import load, standardize, folds, train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS, hits

def mine(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    M = (lab[:, None] == np.arange(GROUPS)[None, :]).astype(float)
    return lab, (T @ M).argmax(1)

from movement_lab import vote_links
X, y, ch = load("autocorr")
f = folds(ch, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), f)
t0=time.time(); gtr, gte = mine(*standardize(X[tr], X[tr and 0] if False else X[tr][:0], None) if False else (None,None), 1) if False else (None,None)
```

```
script: scripts/step02.py
exit code: 0   time: 0.08 s
--- stdout ---

```

## run_python compare group-affinity placement vs vote_links on autocorr fold 0 seed 1

```python
import numpy as np, time
from movement_lab import load, standardize, folds, hits, vote_links, GROUPS
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist

def mine(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    M = (lab[:, None] == np.arange(GROUPS)[None, :]).astype(float)
    return lab, (T @ M).argmax(1)

X, y, ch = load("autocorr")
f = folds(ch, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), f)
Ztr, Zte = standardize(X[tr], X[f])
t0 = time.time(); gtr, gte = mine(Ztr, Zte, 1); t1 = time.time()
h1 = hits(gtr, gte, y[tr], y[f])
gtr2, gte2 = vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100)
t2 = time.time()
h2 = hits(gtr2, gte2, y[tr], y[f])
print("mine", h1.mean(), f"{t1-t0:.1f}s", "groups", len(set(gtr)|set(gte)))
print("base", h2.mean(), f"{t2-t1:.1f}s")
```

```
script: scripts/step03.py
exit code: 0   time: 3.74 s
--- stdout ---
mine 0.9375 1.8s groups 7
base 0.9375 1.8s

```

## run_python two sets, two seeds, compare mine vs vote_links

```python
import numpy as np, time
from movement_lab import load, standardize, folds, hits, vote_links, GROUPS
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist

def mine(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    M = (lab[:, None] == np.arange(GROUPS)[None, :]).astype(float)
    return lab, (T @ M).argmax(1)

for s in ("autocorr", "spectr"):
    X, y, ch = load(s)
    m1, m2 = [], []
    t0 = time.time()
    for seed in (1, 2):
        for f in folds(ch, seed):
            tr = np.setdiff1d(np.arange(len(y)), f)
            Ztr, Zte = standardize(X[tr], X[f])
            m1.append(hits(*mine(Ztr, Zte, seed), y[tr], y[f]).mean())
            m2.append(hits(*vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100), y[tr], y[f]).mean())
    print(s, "mine %.4f" % np.mean(m1), "base %.4f" % np.mean(m2), f"{time.time()-t0:.0f}s")
```

```
script: scripts/step04.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python autocorr, seeds 1-2, mine vs vote_links

```python
import os
os.environ["SOM_THREADS"] = "4"
import numpy as np, time
from movement_lab import load, standardize, folds, hits, vote_links, GROUPS
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist

def mine(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    M = (lab[:, None] == np.arange(GROUPS)[None, :]).astype(float)
    return lab, (T @ M).argmax(1)

X, y, ch = load("autocorr")
m1, m2 = [], []
t0 = time.time()
for seed in (1, 2):
    for f in folds(ch, seed):
        tr = np.setdiff1d(np.arange(len(y)), f)
        Ztr, Zte = standardize(X[tr], X[f])
        m1.append(hits(*mine(Ztr, Zte, seed), y[tr], y[f]).mean())
        m2.append(hits(*vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100), y[tr], y[f]).mean())
print("autocorr mine %.4f base %.4f %d evals %.0fs" % (np.mean(m1), np.mean(m2), len(m1), time.time()-t0))
```

```
script: scripts/step05.py
exit code: 0   time: 67.04 s
--- stdout ---
autocorr mine 0.9074 base 0.9086 18 evals 67s

```

## score 30 robust maps; test rows placed by accumulated link affinity to training groups instead of spectral-centre matching

```python
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    M = (lab[:, None] == np.arange(GROUPS)[None, :]).astype(float)
    return lab, (T @ M).argmax(1)
```

```
mean 0.8951, best so far 0.8944 on the same seeds: +0.0007 (standard error 0.0014; children better / worse: 10 / 10)
  rqa       0.6377  (+0.0000)
  autocorr  0.9132  (+0.0069)
  spectr    0.9826  (+0.0012)
  mix       0.9734  (-0.0046)
  tsfresh   0.9688  (+0.0000)
time 26.4 s. Score calls left: 2.
```

## run_python local paired test: group-size-normalized affinity vs plain sum on autocorr

```python
import os
os.environ["SOM_THREADS"] = "4"
import numpy as np, time
from movement_lab import load, standardize, folds, hits, GROUPS
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist

def place(Ztr, Zte, seed, maps=30, size=8, passes=100, norm=False):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    M = (lab[:, None] == np.arange(GROUPS)[None, :]).astype(float)
    A = T @ M
    if norm:
        A = A / np.maximum(M.sum(0), 1)
    return lab, A.argmax(1)

X, y, ch = load("autocorr")
d1, d2 = [], []
t0 = time.time()
for seed in (1, 2):
    for f in folds(ch, seed):
        tr = np.setdiff1d(np.arange(len(y)), f)
        Ztr, Zte = standardize(X[tr], X[f])
        h1 = hits(*place(Ztr, Zte, seed), y[tr], y[f])
        h2 = hits(*place(Ztr, Zte, seed, norm=True), y[tr], y[f])
        d1.append(h1.mean()); d2.append(h2.mean())
d1, d2 = np.array(d1), np.array(d2)
diff = d2 - d1
print("sum %.4f  norm %.4f  paired diff %.4f +- %.4f" % (d1.mean(), d2.mean(), diff.mean(), diff.std(ddof=1)/np.sqrt(len(diff))))
print("time %.0f" % (time.time()-t0))
```

```
script: scripts/step06.py
exit code: 0   time: 67.91 s
--- stdout ---
sum 0.9074  norm 0.9062  paired diff -0.0012 +- 0.0020
time 68

```

## finish 

```
Done.
```

## Summary

Built "Map-link similarity test placement": 30 short robust maps (size 8, 100 passes) are trained exactly as in vote_links; the per-map link matrices are accumulated into a test-to-training affinity T (nodes coinciding or linked), the training groups come from the ensemble's spectral clustering, and each test row is assigned to the training group with the largest accumulated affinity (ties: lowest index). Local check: on autocorr, seeds 1-2, it matched vote_links (0.9074 vs 0.9086). The scorer judged it a statistical tie: mean 0.8951 vs best 0.8944 (+0.0007, se 0.0014, 10/10 children better/worse); small gains on autocorr (+0.0069) and spectr (+0.0012), a small loss on mix (-0.0046), nothing on rqa and tsfresh. A size-normalized variant (mean affinity per group, to remove the large-group bias) was slightly worse locally (-0.0012 +- 0.0020 on autocorr), so the plain sum was kept. Most likely reason: vote_links already places test rows through the same link topology (spectral embedding of S with T carried into that space), so summing T onto the training groups carries essentially the same information and changes little; the binding limitation is how well the 7 discovered groups align with the tasks, not the placement rule (guess — not directly tested).
