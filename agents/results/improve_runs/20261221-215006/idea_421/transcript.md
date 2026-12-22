# Downweight isolated rows in co-association

Rebuild vote_links' averaged training similarity C. Compute each row's median Manhattan distance to all other clipped training rows; set w=min(1, median_of_those_medians/row_distance), then replace C by diag(sqrt(w)) C diag(sqrt(w)) before the unchanged seven-group spectral reading and test placement.

Why: Extreme segments can supply links between otherwise separate communities. Reducing only their influence should make the reading less sensitive to heavy tails without discarding any rows or links.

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

## run_python time the current best method on one fold

```python
import time
import numpy as np
from movement_lab import load, standardize, hits

X, y, child = load("autocorr")
folds = __import__("movement_lab").folds(child, 1, k=9)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)

import best
t0 = time.time()
gtr, gte = best.cluster(Ztr, Zte, 1)
print("best runtime", round(time.time() - t0, 1), "s; groups:", len(set(gtr.tolist()) | set(gte.tolist())),
      "acc", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 1.99 s
--- stdout ---
best runtime 1.9 s; groups: 7 acc 0.9375

```

## run_python run the downweighting variant on one fold and compare with best

```python
import time
import numpy as np
from movement_lab import load, standardize, hits, folds, train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS

X, y, child = load("autocorr")
te = folds(child, 1, k=9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr0, Zte0 = standardize(X[tr], X[te])
Ztr, Zte = np.clip(Ztr0, -3, 3), np.clip(Zte0, -3, 3)

def mine(Ztr, Zte, seed):
    maps, size, passes = 30, 8, 100
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    D = dist(Ztr, Ztr)
    med = np.median(D, axis=1)
    w = np.minimum(1.0, np.median(med) / np.maximum(med, 1e-12))
    sw = np.sqrt(w)
    S = S * sw[:, None] * sw[None, :]
    w_ev, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w_ev)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

print("weights: min %.3f med %.3f max %.3f" % (w.min(), np.median(w), w.max()))
t0 = time.time()
gtr, gte = mine(Ztr, Zte, 1)
print("mine runtime", round(time.time() - t0, 1), "s; groups:", len(set(gtr.tolist()) | set(gte.tolist())),
      "acc", hits(gtr, gte, y[tr], y[te]).mean())

import best
gtr2, gte2 = best.cluster(Ztr0, Zte0, 1)
print("best acc same fold", hits(gtr2, gte2, y[tr], y[te]).mean())
```

```
script: scripts/step02.py
exit code: 1   time: 0.09 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_421/scripts/step02.py", line 32, in <module>
    print("weights: min %.3f med %.3f max %.3f" % (w.min(), np.median(w), w.max()))
                                                   ^
NameError: name 'w' is not defined

```

## run_python run downweighting variant on one fold, compare with best

```python
import time
import numpy as np
from movement_lab import load, standardize, hits, folds, train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS

X, y, child = load("autocorr")
te = folds(child, 1, k=9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr0, Zte0 = standardize(X[tr], X[te])
Ztr, Zte = np.clip(Ztr0, -3, 3), np.clip(Zte0, -3, 3)

def weights(Ztr):
    D = dist(Ztr, Ztr)
    med = np.median(D, axis=1)
    return np.minimum(1.0, np.median(med) / np.maximum(med, 1e-12))

def mine(Ztr, Zte, seed):
    maps, size, passes = 30, 8, 100
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w = weights(Ztr)
    sw = np.sqrt(w)
    S = S * sw[:, None] * sw[None, :]
    w_ev, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w_ev)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1), w

gtr, gte, w = mine(Ztr, Zte, 1)
print("weights: min %.3f med %.3f max %.3f" % (w.min(), np.median(w), w.max()))
print("mine acc", hits(gtr, gte, y[tr], y[te]).mean(), "groups", len(set(gtr.tolist()) | set(gte.tolist())))

import best
gtr2, gte2 = best.cluster(Ztr0, Zte0, 1)
print("best acc same fold", hits(gtr2, gte2, y[tr], y[te]).mean())
```

```
script: scripts/step03.py
exit code: 0   time: 3.72 s
--- stdout ---
weights: min 0.587 med 1.000 max 1.000
mine acc 0.9375 groups 7
best acc same fold 0.9375

```

## run_python compare mine vs best on two sets, three seeds

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, score

def mine(Ztr, Zte, seed):
    maps, size, passes = 30, 8, 100
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    D = dist(Ztr, Ztr)
    med = np.median(D, axis=1)
    w = np.minimum(1.0, np.median(med) / np.maximum(med, 1e-12))
    sw = np.sqrt(w)
    S = S * sw[:, None] * sw[None, :]
    w_ev, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w_ev)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

import best
print("mine:", score(mine, sets=("autocorr", "mix"), seeds=range(3), jobs=4))
print("best:", score(best.cluster, sets=("autocorr", "mix"), seeds=range(3), jobs=4))
```

```
script: scripts/step04.py
exit code: 0   time: 51.48 s
--- stdout ---
mine: {'autocorr': 0.9058641975308642, 'mix': 0.9783950617283951, 'mean': 0.9421296296296297}
best: {'autocorr': 0.9012345679012346, 'mix': 0.9776234567901234, 'mean': 0.939429012345679}

```

## score vote_links with isolated rows downweighted in the averaged co-association S

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # downweight isolated rows in the averaged training similarity
    D = dist(Ztr, Ztr)
    med = np.median(D, axis=1)
    w = np.minimum(1.0, np.median(med) / np.maximum(med, 1e-12))
    sw = np.sqrt(w)
    S = S * sw[:, None] * sw[None, :]
    w_ev, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w_ev)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8917, best so far 0.8944 on the same seeds: -0.0028 (standard error 0.0014; children better / worse: 7 / 16)
  rqa       0.6227  (-0.0150)
  autocorr  0.9074  (+0.0012)
  spectr    0.9815  (+0.0000)
  mix       0.9780  (+0.0000)
  tsfresh   0.9688  (+0.0000)
time 22.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: vote_links (30 maps, size 8, 100 passes, features clipped to ±3) with the averaged training co-association S replaced by diag(sqrt(w)) S diag(sqrt(w)), where w = min(1, median-of-row-median-Manhattan-distances / row's median distance), computed on the clipped training rows; spectral reading (top 7 vectors, k-means) and test placement (projection of T through d and U) left unchanged. Weights ranged 0.59–1.0, i.e. the more isolated half of rows was downweighted. Scores: mean 0.8917 vs best 0.8944 (−0.0028, SE 0.0014); per set rqa −0.0150, autocorr +0.0012, spectr/mix/tsfresh ±0.0000. Conclusion: the idea is neutral-to-slightly-worse. Most likely reason: because the reference is the median of the medians, exactly half of all rows get downweighted, including rows that carry genuine between-task links; in the weak rqa feature set this blurs the communities and the reading splits/merges groups badly. (Guess: the scale mismatch between the weighted S — which changes d and U — and the unweighted T in the test projection may add noise, but I did not test that.)
