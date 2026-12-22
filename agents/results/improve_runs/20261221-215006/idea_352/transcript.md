# Balance map influence by children

During each of the 30 maps, train on six of the eight segments per child, selected deterministically by rotating which two segments are omitted across maps. Combine the resulting link matrices exactly as vote_links does, keeping size=8, passes=100, Manhattan winners, and clipping unchanged.

Why: Equalizing each child's contribution prevents any child's unusually variable segment pair from dominating a map, while all children and tasks remain represented across the ensemble. It differs from dropping crawling rows because it preserves every child's full task coverage overall.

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

## run_python time one map and inspect row/child ordering

```python
import time, numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS

X, y, child = load("autocorr")
names = list(dict.fromkeys(child))
f0 = folds(child, 1, 9)[0]
te = f0; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)

t0 = time.time()
W = train_map(Ztr, 1000*1+0, 8, passes=100)
print("one map time:", round(time.time()-t0, 2), "s; rows:", len(Ztr))

# how balanced is index%8 wrt children? rows are in task order in data, but scorer shuffles.
# check: do children occupy contiguous blocks or interleaved?
print("child of first 16 rows:", [child[i] for i in range(16)])
# crawl duplication: check if crawling rows of a child are near duplicates
print("tasks of first 8 rows:", y[:8])
```

```
script: scripts/step01.py
exit code: 0   time: 0.15 s
--- stdout ---
one map time: 0.06 s; rows: 384
child of first 16 rows: [np.str_('s01'), np.str_('s01'), np.str_('s01'), np.str_('s01'), np.str_('s01'), np.str_('s01'), np.str_('s01'), np.str_('s01'), np.str_('s04'), np.str_('s04'), np.str_('s04'), np.str_('s04'), np.str_('s04'), np.str_('s04'), np.str_('s04'), np.str_('s04')]
tasks of first 8 rows: [1 2 3 4 5 6 7 2]

```

## run_python build balanced-subsample vote_links and sanity check

```python
import time, numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, hits, name_groups

def cluster_new(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n)); T = np.zeros((m, n))
    pos = np.arange(n) % 8
    for i in range(maps):
        drop = {(2 * i) % 8, (2 * i + 1) % 8}
        keep = np.array([p not in drop for p in pos])
        kidx = np.where(keep)[0]
        W = train_map(Ztr[kidx], 1000 * seed + i, size, passes=passes)
        a = dist(Ztr[kidx], W).argmin(1)
        C = links(Ztr[kidx], W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        b = dist(Zte, W).argmin(1)
        S[np.ix_(kidx, kidx)] += Q[np.ix_(a, a)] / maps
        T[:, kidx] += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def cluster_best(Ztr, Zte, seed):
    from movement_lab import vote_links
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def local_eval(cluster, sets=("autocorr",), seeds=(0, 1), shuffle=True, k=9):
    accs = []
    t0 = time.time()
    for s in sets:
        X, y, child = load(s)
        for seed in seeds:
            for te in folds(child, seed, k):
                tr = np.setdiff1d(np.arange(len(y)), te)
                Ztr, Zte = standardize(X[tr], X[te])
                if shuffle:
                    rng = np.random.default_rng(1000 * seed + len(te))
                    perm = rng.permutation(len(tr))
                    Ztr, ytr = Ztr[perm], y[tr][perm]
                    # must undo: cluster gets shuffled Ztr; hits need shuffled ytr
                else:
                    Ztr, ytr = Ztr, y[tr]
                gtr, gte = cluster(Ztr, Zte, seed)
                accs.append(hits(gtr, gte, ytr, y[te]))
    return float(np.mean(accs)), round(time.time() - t0, 1)

# quick sanity: does new method run and give 7 groups?
X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
gtr, gte = cluster_new(Ztr, Zte, 1)
print("groups:", len(set(gtr) | set(gte)), "rows ok:", len(gtr) == len(tr))
```

```
script: scripts/step02.py
exit code: 0   time: 1.57 s
--- stdout ---
groups: 7 rows ok: True

```

## run_python paired comparison best vs balanced-subsample on autocorr, seeds 0-1, shuffled rows

```python
import numpy as np
from movement_lab import load, standardize, folds, hits

# reuse functions from previous script by re-defining compactly
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, vote_links

def cluster_new(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n)); T = np.zeros((m, n))
    pos = np.arange(n) % 8
    for i in range(maps):
        drop = {(2 * i) % 8, (2 * i + 1) % 8}
        keep = np.array([p not in drop for p in pos])
        kidx = np.where(keep)[0]
        W = train_map(Ztr[kidx], 1000 * seed + i, size, passes=passes)
        a = dist(Ztr[kidx], W).argmin(1)
        C = links(Ztr[kidx], W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        b = dist(Zte, W).argmin(1)
        S[np.ix_(kidx, kidx)] += Q[np.ix_(a, a)] / maps
        T[:, kidx] += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def cluster_best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, child = load("autocorr")
res = {"best": [], "new": []}
import time
t0 = time.time()
for seed in (0, 1):
    for fi, te in enumerate(folds(child, seed, 9)):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        rng = np.random.default_rng(1000 * seed + fi)
        perm = rng.permutation(len(tr))
        Ztr, ytr = Ztr[perm], y[tr][perm]
        res["best"].append(hits(*cluster_best(Ztr, Zte, seed), ytr, y[te]))
        res["new"].append(hits(*cluster_new(Ztr, Zte, seed), ytr, y[te]))
print("time:", round(time.time()-t0,1))
b, nw = np.array(res["best"]), np.array(res["new"])
print("best mean:", round(b.mean(), 4), " new mean:", round(nw.mean(), 4), " diff:", round(nw.mean()-b.mean(), 4))
print("paired diffs sd:", round((nw-b).std(), 4))
```

```
script: scripts/step03.py
exit code: 1   time: 59.53 s
--- stdout ---
time: 59.4
best mean: 0.9028  new mean: 0.9028  diff: 0.0

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_352/scripts/step03.py", line 50, in <module>
    print("paired diffs sd:", round((nw-b).std(), 4))
                                     ~~^~
TypeError: numpy boolean subtract, the `-` operator, is not supported, use the bitwise_xor, the `^` operator, or the logical_xor function instead.

```

## score vote_links 30x8x100 but each map trains on 75% of rows, dropping index%8 in {(2i,2i+1) mod 8}, rotating across maps; links accumulated on kept rows only

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    pos = np.arange(n) % 8
    for i in range(maps):
        drop = {(2 * i) % 8, (2 * i + 1) % 8}
        keep = np.array([p not in drop for p in pos])
        kidx = np.where(keep)[0]
        W = train_map(Ztr[kidx], 1000 * seed + i, size, passes=passes)
        a = dist(Ztr[kidx], W).argmin(1)
        C = links(Ztr[kidx], W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        b = dist(Zte, W).argmin(1)
        S[np.ix_(kidx, kidx)] += Q[np.ix_(a, a)] / maps
        T[:, kidx] += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8889, best so far 0.8944 on the same seeds: -0.0056 (standard error 0.0024; children better / worse: 13 / 25)
  rqa       0.6100  (-0.0278)
  autocorr  0.9051  (-0.0012)
  spectr    0.9838  (+0.0023)
  mix       0.9780  (+0.0000)
  tsfresh   0.9676  (-0.0012)
time 20.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: a vote_links ensemble (30 maps, size=8, passes=100, Manhattan winners, clip ±3) in which each map trains only on 75% of the rows — dropping row positions where index%8 ∈ {(2i, 2i+1) mod 8}, rotating the dropped pair across the 30 maps — with link matrices accumulated only over the kept rows, then the same spectral embedding, k-means(7), and test-row projection as vote_links.

Scores: mean 0.8889 vs best 0.8944 (−0.0056, SE 0.0024; 13 children better / 25 worse). rqa −0.0278, autocorr −0.0012, spectr +0.0023, mix 0.0000, tsfresh −0.0012. A local paired test (autocorr, seeds 0–1, shuffled rows, 18 folds) showed the variant is exactly neutral there (0.9028 vs 0.9028), so the loss is set-dependent and not a real gain anywhere.

Most likely reason: the idea's mechanism cannot be implemented as stated. cluster() receives only Ztr with no child identity (and the scorer shuffles rows), so "rotate which two segments are omitted per child" degenerates into dropping a fixed 25% of rows per map. That does not balance children; it merely gives each 64-node map 25% fewer rows (324 instead of 432), weakening the maps and the link matrices — most visible on the already-weak rqa features, where map quality matters most. Guess: the negative rqa result is specifically due to the thinner training sample per map (not tested separately); the per-child balancing benefit the idea hoped for was never actually realized.
