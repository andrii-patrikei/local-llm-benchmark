# Majority-vote test assignment from 3 nearest map groups

Instead of vote_links returning a single gte from one consensus reading, modify the ensemble step: for each of the 30 maps independently, read its groups via read_links on that map's own link matrix, then for each test row find which group it belongs to in that map. Take a majority vote across the 30 maps' group assignments for each test row (aligning group labels across maps by majority overlap with training assignments). Return the majority-voted gte and gtr.

Why: The previous 'per-map spectral reading' failed because individual maps were noisy; but this idea differs by using the maps only for test-row placement (where diversity matters most) and keeping the consensus gtr for training, which is already stable. Test placement is the error bottleneck.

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
import math
import numpy as np
from movement_lab import vote_links


def _quantile_table(N):
    tab = np.empty(N)
    s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p:
                lo = mid
            else:
                hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab


def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float)
    Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

## run_python time and sanity-check the majority-vote test assignment on one fold

```python
import time, numpy as np, math
import movement_lab as ml

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster_mv(Ztr, Zte, seed, maps=30, size=8, passes=100, G=7):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, _ = ml.vote_links(Ztr, Zte, seed, maps=maps, size=size, passes=passes)
    votes = np.zeros((len(Zte), G))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        lab = ml.read_links(Ztr, W, seed)
        a = lab[ml.dist(Ztr, W).argmin(1)]
        b = lab[ml.dist(Zte, W).argmin(1)]
        ov = np.zeros((G, G), int)
        np.add.at(ov, (gtr, a), 1)
        mapg = np.full(G, -1, int)
        order = np.argsort(-ov, axis=None)
        tc = set()
        for idx in order:
            c, g = divmod(int(idx), G)
            if ov[c, g] == 0: break
            if c in tc: continue
            mapg[g] = c; tc.add(c)
        for g in range(G):
            if mapg[g] < 0: mapg[g] = int(ov[:, g].argmax())
        votes[np.arange(len(Zte)), mapg[b]] += 1
    return gtr, votes.argmax(1)

X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1, 9)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])

t0 = time.time()
gtr, gte = cluster_mv(Ztr, Zte, 1)
t1 = time.time()
print("mv time %.1fs, groups gtr=%d gte=%d" % (t1 - t0, len(set(gtr.tolist())), len(set(gte.tolist()))))
print("mv hit %.3f" % ml.hits(gtr, gte, y[tr], y[te]).mean())

import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)
t0 = time.time()
gtr2, gte2 = best.cluster(Ztr, Zte, 1)
t1 = time.time()
print("best time %.1fs" % (t1 - t0))
print("best hit %.3f" % ml.hits(gtr2, gte2, y[tr], y[te]).mean())
print("agree gtr:", (np.sort(gtr)==np.sort(gtr2)).all(), "gte equal frac:", (gte==gte2).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 6.2 s
--- stdout ---
mv time 4.1s, groups gtr=7 gte=7
mv hit 0.938
best time 2.0s
best hit 0.938
agree gtr: True gte equal frac: 1.0

```

## run_python placeholder

```python
import numpy as np, time
import movement_lab as ml
exec(open("scripts/step01.py").read().split("X, y, child")[0].split("import movement_lab")[0].replace("import time, numpy as np, math",""), globals()) if False else None
```

```
script: scripts/step02.py
exit code: 0   time: 0.07 s
--- stdout ---

```

## run_python compare majority vote vs consensus reading across 9 folds of autocorr, seed 7

```python
import time, numpy as np, math
import movement_lab as ml

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster_mv(Ztr, Zte, seed, maps=30, size=8, passes=100, G=7):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, _ = ml.vote_links(Ztr, Zte, seed, maps=maps, size=size, passes=passes)
    votes = np.zeros((len(Zte), G))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        lab = ml.read_links(Ztr, W, seed)
        a = lab[ml.dist(Ztr, W).argmin(1)]
        b = lab[ml.dist(Zte, W).argmin(1)]
        ov = np.zeros((G, G), int)
        np.add.at(ov, (gtr, a), 1)
        mapg = np.full(G, -1, int)
        order = np.argsort(-ov, axis=None)
        tc = set()
        for idx in order:
            c, g = divmod(int(idx), G)
            if ov[c, g] == 0: break
            if c in tc: continue
            mapg[g] = c; tc.add(c)
        for g in range(G):
            if mapg[g] < 0: mapg[g] = int(ov[:, g].argmax())
        votes[np.arange(len(Zte)), mapg[b]] += 1
    return gtr, votes.argmax(1)

import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

X, y, child = ml.load("autocorr")
folds = ml.folds(child, 7, 9)
tot_mv, tot_best, diffs = 0.0, 0.0, 0
for te in folds:
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = ml.standardize(X[tr], X[te])
    g1, h1 = cluster_mv(Ztr, Zte, 7)
    g2, h2 = best.cluster(Ztr, Zte, 7)
    hm = ml.hits(g1[0], g1[1], y[tr], y[te]).mean()
    hb = ml.hits(g2[0], g2[1], y[tr], y[te]).mean()
    tot_mv += hm; tot_best += hb
    d = (np.asarray(g1[1]) != np.asarray(h2[1])).mean()
    diffs += d
    print("fold: mv %.3f best %.3f diff %.2f" % (hm, hb, d))
print("mean mv %.3f best %.3f avgdiff %.3f" % (tot_mv/9, tot_best/9, diffs/9))
```

```
script: scripts/step03.py
exit code: 1   time: 6.17 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_553/scripts/step03.py", line 65, in <module>
    hm = ml.hits(g1[0], g1[1], y[tr], y[te]).mean()
         ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_553/movement_lab.py", line 288, in hits
    if len(gtr) != len(ytr) or len(gte) != len(yte):
       ~~~^^^^^
TypeError: len() of unsized object

```

## run_python compare majority vote vs consensus reading across 9 folds of autocorr, seed 7 (fixed indexing)

```python
import numpy as np
import movement_lab as ml
src = open("scripts/step03.py").read()
head = src.split("import importlib.util")[0]
exec(compile(head, "head", "exec"), globals())
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

X, y, child = ml.load("autocorr")
folds = ml.folds(child, 7, 9)
tot_mv, tot_best, diffs = 0.0, 0.0, 0
for te in folds:
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = ml.standardize(X[tr], X[te])
    mtr, mte = cluster_mv(Ztr, Zte, 7)
    btr, bte = best.cluster(Ztr, Zte, 7)
    hm = ml.hits(mtr, mte, y[tr], y[te]).mean()
    hb = ml.hits(btr, bte, y[tr], y[te]).mean()
    tot_mv += hm; tot_best += hb
    d = (np.asarray(mte) != np.asarray(bte)).mean()
    diffs += d
    print("fold: mv %.3f best %.3f diff %.2f" % (hm, hb, d))
print("mean mv %.3f best %.3f avgdiff %.3f" % (tot_mv/9, tot_best/9, diffs/9))
```

```
script: scripts/step04.py
exit code: 0   time: 56.93 s
--- stdout ---
fold: mv 0.896 best 0.896 diff 0.00
fold: mv 0.917 best 0.917 diff 0.00
fold: mv 0.833 best 0.854 diff 0.02
fold: mv 0.875 best 0.896 diff 0.04
fold: mv 0.958 best 0.958 diff 0.00
fold: mv 0.896 best 0.854 diff 0.04
fold: mv 0.896 best 0.896 diff 0.04
fold: mv 0.958 best 0.979 diff 0.02
fold: mv 0.854 best 0.854 diff 0.04
mean mv 0.898 best 0.900 avgdiff 0.023

```

## score Majority-vote test assignment: 30 per-map read_links readings, labels aligned to consensus gtr by training overlap, vote per test row

```python
import math
import numpy as np
from movement_lab import vote_links, train_map, dist, read_links


def _quantile_table(N):
    tab = np.empty(N)
    s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p:
                lo = mid
            else:
                hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab


def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float)
    Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes, G = 30, 8, 100, 7
    gtr, _ = vote_links(Ztr, Zte, seed, maps=maps, size=size, passes=passes)
    votes = np.zeros((len(Zte), G))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        lab = read_links(Ztr, W, seed)
        a = lab[dist(Ztr, W).argmin(1)]
        b = lab[dist(Zte, W).argmin(1)]
        ov = np.zeros((G, G), int)
        np.add.at(ov, (gtr, a), 1)
        mapg = np.full(G, -1, int)
        order = np.argsort(-ov, axis=None)
        taken = set()
        for idx in order:
            c, g = divmod(int(idx), G)
            if ov[c, g] == 0:
                break
            if c in taken:
                continue
            mapg[g] = c
            taken.add(c)
        for g in range(G):
            if mapg[g] < 0:
                mapg[g] = int(ov[:, g].argmax())
        votes[np.arange(len(Zte)), mapg[b]] += 1
    return gtr, votes.argmax(1)
```

```
mean 0.8949, best so far 0.9009 on the same seeds: -0.0060 (standard error 0.0018; children better / worse: 5 / 23)
  rqa       0.6389  (-0.0150)
  autocorr  0.8866  (-0.0127)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9722  (-0.0012)
time 57.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the idea: kept the stable consensus gtr from vote_links (30 maps, size 8, 100 passes, on rank/quantile-normalized features clipped at 2.5), but replaced the single consensus gte with a majority vote across the 30 maps' independent read_links readings. Each map's group labels were aligned to the consensus groups by greedy majority overlap on the training rows, and each test row got the consensus group with the most votes (ties to the lowest label). Result: mean 0.8949 vs best 0.9009 (−0.0060, se 0.0018), worse on 23 of 28 children; losses mostly in rqa (−0.015) and autocorr (−0.013), neutral on mix. Local check on 9 autocorr folds showed the vote changes only ~2% of test rows and is slightly worse there too. Most likely reason: the 30 per-map spectral readings largely reproduce the consensus reading, so the vote only flips the rows where an individual noisy map disagrees with the consensus — and those flips are more often errors than corrections. The useful diversity of the ensemble lies in the link-similarity averaging inside vote_links, which is destroyed by cutting each map into hard groups independently and voting. (Why the flips are wrong more often than right: guess — individual read_links readings are noisier exactly on ambiguous segments, which is where the flips concentrate.)
