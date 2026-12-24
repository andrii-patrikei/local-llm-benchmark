# Fine groups merged by vote

Clip as now and obtain S and T exactly as vote_links does with maps=20, size=7, passes=200. Replace the seven-dimensional split by a ten-dimensional one: w,U,d=top_vectors(S,10); unit=unit_rows(U); lab10,_=kmeans(unit,10,seed). Compute M[i,j]=mean(S[np.ix_(lab10==i, lab10==j)]) for nonempty pairs, then merge the pair with the largest M until seven groups remain; relabel lab10 accordingly. Compute V = unit_rows(T / np.sqrt(T.sum(1))[:,None] / d @ U / w), and assign test rows to the nearest merged-group centre, the mean of unit rows of that group.

Why: Ten groups give the method time to hear crawling in two dialects before committing. Merging by the vote similarity reunites only groups that agree in the map translations, leaving cone shuffle and bench jumping separate when their translations differ.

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

... [10432 characters cut] ...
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
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

```

## run_python check the idea runs, timing, number of groups on rqa seed 1

```python
import time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, score, load, standardize, folds

GROUPS = 7

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dd[:, None] / dd
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, 10)
    unit = unit_rows(U)
    lab10, _ = kmeans(unit, 10, seed)
    lab = lab10.copy()
    while len(np.unique(lab)) > GROUPS:
        M = np.full((10, 10), -np.inf)
        for i in range(10):
            for j in range(i + 1, 10):
                ri, rj = lab == i, lab == j
                if ri.any() and rj.any():
                    M[i, j] = M[j, i] = S[np.ix_(ri, rj)].mean()
        if not np.isfinite(M).any():
            break
        i, j = np.unravel_index(np.argmax(np.triu(M, 1)), M.shape)
        lab[lab == j] = i
    uniq = np.unique(lab)
    remap = {u: k for k, u in enumerate(uniq)}
    lab = np.array([remap[u] for u in lab])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    centres = np.stack([unit[lab == g].mean(0) for g in range(len(uniq))])
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte

X, y, child = load("rqa")
f = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), f)
t0 = time.time()
gtr, gte = cluster(*standardize(X[tr], X[tr // 2 * 0 + np.arange(len(y))[tr]] if False else X[tr], X[f]), 1)
print("time", time.time() - t0)
print("groups", len(set(gtr)), len(set(gte)))
from movement_lab import hits
print("acc", hits(gtr, gte, y[tr], y[f]))
```

```
script: scripts/step01.py
exit code: 1   time: 0.08 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/idea_race/qwen4_35b_a3b_thinking/idea_112/scripts/step01.py", line 47, in <module>
    gtr, gte = cluster(*standardize(X[tr], X[tr // 2 * 0 + np.arange(len(y))[tr]] if False else X[tr], X[f]), 1)
                        ~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
TypeError: standardize() takes 2 positional arguments but 3 were given

```

## run_python run the idea on rqa seed 1, fold 0

```python
import time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, load, standardize, folds, hits

GROUPS = 7

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dd[:, None] / dd
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, 10)
    unit = unit_rows(U)
    lab10, _ = kmeans(unit, 10, seed)
    lab = lab10.copy()
    while len(np.unique(lab)) > GROUPS:
        M = np.full((10, 10), -np.inf)
        for i in range(10):
            for j in range(i + 1, 10):
                ri, rj = lab == i, lab == j
                if ri.any() and rj.any():
                    M[i, j] = M[j, i] = S[np.ix_(ri, rj)].mean()
        if not np.isfinite(M).any():
            break
        i, j = np.unravel_index(np.argmax(np.triu(M, 1)), M.shape)
        lab[lab == j] = i
    uniq = np.unique(lab)
    remap = {u: k for k, u in enumerate(uniq)}
    lab = np.array([remap[u] for u in lab])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    centres = np.stack([unit[lab == g].mean(0) for g in range(len(uniq))])
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte

X, y, child = load("rqa")
f = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), f)
A, B = standardize(X[tr], X[f])
t0 = time.time()
gtr, gte = cluster(A, B, 1)
print("time", round(time.time() - t0, 2))
print("groups", len(set(gtr)), len(set(gte)))
print("acc", hits(gtr, gte, y[tr], y[f]))
```

```
script: scripts/step02.py
exit code: 0   time: 0.39 s
--- stdout ---
time 0.32
groups 7 7
acc [ True  True False  True  True  True False  True  True  True False  True
  True  True False  True  True  True  True  True  True  True False  True
  True  True  True  True  True  True False False  True  True  True  True
  True False False  True  True  True  True  True  True  True False  True]

```

## run_python compare idea vs current best on rqa and autocorr, seed 1

```python
import numpy as np
from movement_lab import score, vote_links

GROUPS = 7
def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = __import__("movement_lab").train_map(Ztr, 1000 * seed + i, size, passes=passes)
        from movement_lab import links, dist, top_vectors, unit_rows, kmeans
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dd[:, None] / dd
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, 10)
    unit = unit_rows(U)
    lab10, _ = kmeans(unit, 10, seed)
    lab = lab10.copy()
    while len(np.unique(lab)) > GROUPS:
        M = np.full((10, 10), -np.inf)
        for i in range(10):
            for j in range(i + 1, 10):
                ri, rj = lab == i, lab == j
                if ri.any() and rj.any():
                    M[i, j] = M[j, i] = S[np.ix_(ri, rj)].mean()
        if not np.isfinite(M).any():
            break
        i, j = np.unravel_index(np.argmax(np.triu(M, 1)), M.shape)
        lab[lab == j] = i
    uniq = np.unique(lab)
    remap = {u: k for k, u in enumerate(uniq)}
    lab = np.array([remap[u] for u in lab])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    centres = np.stack([unit[lab == g].mean(0) for g in range(len(uniq))])
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte

def best(Ztr, Zte, seed):
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

print("idea    ", score(cluster, sets=("rqa", "autocorr"), seeds=(1,), jobs=2))
print("current ", score(best, sets=("rqa", "autocorr"), seeds=(1,), jobs=2))
```

```
script: scripts/step03.py
exit code: 0   time: 4.79 s
--- stdout ---
idea     {'rqa': 0.8009259259259259, 'autocorr': 0.9652777777777778, 'mean': 0.8831018518518519}
current  {'rqa': 0.7939814814814815, 'autocorr': 0.9606481481481481, 'mean': 0.8773148148148149}

```

## run_python check the idea on seeds 2 and 3 vs the current best

```python
import numpy as np
from movement_lab import score, vote_links, train_map, links, dist, top_vectors, unit_rows, kmeans

GROUPS = 7
def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dd[:, None] / dd
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, 10)
    unit = unit_rows(U)
    lab10, _ = kmeans(unit, 10, seed)
    lab = lab10.copy()
    while len(np.unique(lab)) > GROUPS:
        M = np.full((10, 10), -np.inf)
        for i in range(10):
            for j in range(i + 1, 10):
                ri, rj = lab == i, lab == j
                if ri.any() and rj.any():
                    M[i, j] = M[j, i] = S[np.ix_(ri, rj)].mean()
        if not np.isfinite(M).any():
            break
        i, j = np.unravel_index(np.argmax(np.triu(M, 1)), M.shape)
        lab[lab == j] = i
    uniq = np.unique(lab)
    remap = {u: k for k, u in enumerate(uniq)}
    lab = np.array([remap[u] for u in lab])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    centres = np.stack([unit[lab == g].mean(0) for g in range(len(uniq))])
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte

def best(Ztr, Zte, seed):
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

print("idea    ", score(cluster, sets=("rqa", "autocorr"), seeds=(2, 3), jobs=2))
print("current ", score(best, sets=("rqa", "autocorr"), seeds=(2, 3), jobs=2))
```

```
script: scripts/step04.py
exit code: 0   time: 9.34 s
--- stdout ---
idea     {'rqa': 0.7870370370370371, 'autocorr': 0.9629629629629629, 'mean': 0.875}
current  {'rqa': 0.8078703703703703, 'autocorr': 0.9618055555555556, 'mean': 0.884837962962963}

```

## score vote_links S/T with k=10 spectral groups merged by largest mean vote similarity down to 7; test rows to merged-group centres

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans

GROUPS = 7


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dd[:, None] / dd
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, 10)
    unit = unit_rows(U)
    lab10, _ = kmeans(unit, 10, seed)
    lab = lab10.copy()
    while len(np.unique(lab)) > GROUPS:
        M = np.full((10, 10), -np.inf)
        for i in range(10):
            for j in range(i + 1, 10):
                ri, rj = lab == i, lab == j
                if ri.any() and rj.any():
                    M[i, j] = M[j, i] = S[np.ix_(ri, rj)].mean()
        if not np.isfinite(M).any():
            break
        i, j = np.unravel_index(np.argmax(np.triu(M, 1)), M.shape)
        lab[lab == j] = i
    uniq = np.unique(lab)
    remap = {u: k for k, u in enumerate(uniq)}
    lab = np.array([remap[u] for u in lab])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    centres = np.stack([unit[lab == g].mean(0) for g in range(len(uniq))])
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte
```

```
mean 0.8822, best so far 0.8872 on the same seeds: -0.0049 (standard error 0.0028; children better / worse: 13 / 20)
  rqa       0.8038  (-0.0069)
  autocorr  0.9606  (-0.0029)
time 2.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: exactly vote_links (maps=20, size=7, passes=200, clip ±2) to get S and T, then top_vectors(S,10) + unit_rows + kmeans into 10 groups; iteratively merged the pair with the largest mean vote similarity M[i,j]=mean(S[ix_(i,j)]) until 7 groups remained, relabelled; test rows assigned to the nearest merged-group centre (mean of unit rows), using the same V projection as vote_links. Result: mean 0.8822 vs 0.8872 best, rqa 0.8038 (-0.0069), autocorr 0.9606 (-0.0029); 13 children better / 20 worse. Local checks on seeds 1-3 agreed: the idea was only ahead on seed 1 (rqa +0.007) and clearly behind on seed 2 (rqa -0.021), i.e. within seed noise and net negative. Verdict: not a win; no rescue attempted. Most likely reason: averaging S over whole 10-group blocks dilutes the per-pair translation signal that the 7-group spectral reading already exploits, so the three extra splits plus merges mostly add k-means noise rather than reliably capturing crawling's two dialects (guess — I did not inspect which pairs got merged or which tasks the merged groups contain).
