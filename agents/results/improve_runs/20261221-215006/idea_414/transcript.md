# Two-step similarity propagation

After averaging the 30 map similarities into C, replace the reading matrix with C2=C@C, row-normalize C2, and apply the same seven-group spectral reading. Leave map training and test placement unchanged apart from using the new reading.

Why: Matrix multiplication measures whether rows share neighbours, rather than merely whether their direct links are strong. Shared-neighbour evidence can connect fragmented task blocks while suppressing isolated noisy links.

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

## run_python test two-step propagation locally on mix, 3 seeds

```python
import numpy as np, time
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS, load, standardize, folds, hits

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr, 1000*seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/30
        T += Q[np.ix_(b,a)]/30
    C2 = S @ S
    S2 = C2/np.maximum(C2.sum(1, keepdims=True), 1e-12)
    w, U, d2 = top_vectors(S2, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d2 @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

X, y, child = load("mix")
seeds = (0,1,2)
res = []
t0 = time.time()
for seed in seeds:
    for te in folds(child, seed):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        gtr, gte = cluster(Ztr, Zte, seed)
        res.append(hits(gtr, gte, y[tr], y[te]).mean())
print("two-step mix:", np.mean(res), "time", round(time.time()-t0,1))
```

```
script: scripts/step01.py
exit code: 0   time: 48.9 s
--- stdout ---
two-step mix: 0.9768518518518519 time 48.8

```

## run_python compare baseline vs C2 read vs C2+T@S on mix, 3 seeds

```python
import numpy as np, time
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS, load, standardize, folds, hits, vote_links

def build(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps
        T += Q[np.ix_(b,a)]/maps
    return S, T

def read(S, T, seed, prop=False, propT=False):
    M = S @ S if prop else S
    M = M/np.maximum(M.sum(1, keepdims=True), 1e-12)
    TT = T @ S if propT else T
    w, U, d2 = top_vectors(M, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(TT/np.sqrt(np.maximum(TT.sum(1),1e-12))[:,None]/d2 @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

X, y, child = load("mix")
t0=time.time()
base, p2, p2t = [], [], []
for seed in (0,1,2):
    for te in folds(child, seed):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        base.append(hits(gtr,gte,y[tr],y[te]).mean())
        S, T = build(Ztr, Zte, seed)
        gtr, gte = read(S, T, seed, prop=True)
        p2.append(hits(gtr,gte,y[tr],y[te]).mean())
        gtr, gte = read(S, T, seed, prop=True, propT=True)
        p2t.append(hits(gtr,gte,y[tr],y[te]).mean())
print("base:", round(np.mean(base),4), "C2 only:", round(np.mean(p2),4), "C2+T@S:", round(np.mean(p2t),4), "time", round(time.time()-t0,1))
```

```
script: scripts/step02.py
exit code: 0   time: 93.29 s
--- stdout ---
base: 0.9784 C2 only: 0.9769 C2+T@S: 0.9761 time 93.2

```

## run_python compare baseline vs C2 read on rqa, 3 seeds

```python
import numpy as np, time
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS, load, standardize, folds, hits, vote_links

def build(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps
        T += Q[np.ix_(b,a)]/maps
    return S, T

def read(S, T, seed):
    M = S @ S
    M = M/np.maximum(M.sum(1, keepdims=True), 1e-12)
    w, U, d2 = top_vectors(M, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d2 @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

X, y, child = load("rqa")
t0=time.time()
base, p2 = [], []
for seed in (0,1,2):
    for te in folds(child, seed):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
        base.append(hits(gtr,gte,y[tr],y[te]).mean())
        S, T = build(Ztr, Zte, seed)
        gtr, gte = read(S, T, seed)
        p2.append(hits(gtr,gte,y[tr],y[te]).mean())
print("rqa base:", round(np.mean(base),4), "C2:", round(np.mean(p2),4), "time", round(time.time()-t0,1))
```

```
script: scripts/step03.py
exit code: 0   time: 90.06 s
--- stdout ---
rqa base: 0.6427 C2: 0.635 time 90.0

```

## score vote of 30 maps, then read C2=C@C (row-normalized) instead of C

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS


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
    C2 = S @ S
    S2 = C2 / np.maximum(C2.sum(1, keepdims=True), 1e-12)
    w, U, d2 = top_vectors(S2, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d2 @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8938, best so far 0.8944 on the same seeds: -0.0007 (standard error 0.0015; children better / worse: 11 / 12)
  rqa       0.6319  (-0.0058)
  autocorr  0.9074  (+0.0012)
  spectr    0.9826  (+0.0012)
  mix       0.9769  (-0.0012)
  tsfresh   0.9699  (+0.0012)
time 25.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the two-step similarity propagation: averaged 30 map link matrices into C exactly as vote_links, replaced the reading matrix with the row-normalized C2 = C@C, and kept the same seven-group spectral reading and unchanged test placement (T projected with the new eigenvectors). Local checks on the two extreme feature sets agreed with the scorer: rqa 0.635 vs 0.643 baseline, mix 0.9769 vs 0.9784. Official score: mean 0.8938 vs best 0.8944, difference -0.0007 (SE 0.0015, 11/12 children better/worse) — a wash, slightly negative, below the 0.005 noise level. Per the rules I did not rescue it with other ideas.

Most likely reason (guess): after averaging 30 maps, C is already dense — every pair of segments shares nodes through the node-size diagonal term — so C@C mostly amplifies the dominant common-neighbourhood component (the global scale/size signal) rather than adding discriminative structure, and the subsequent row normalization washes out the node-size evidence that made the direct reading informative. In short, shared-neighbour evidence is largely redundant with the direct links once maps are voted, so the second multiplication adds noise, not signal.
