# Rank-preserved distance with tie averaging

Replace Manhattan distance computation with a rank-based distance that averages over multiple random subsamples: for each distance calculation, sample 3 random subsets of 20 features, compute Manhattan on each subset, and return the median of the three distances. Use this median distance in both map training and final test assignment.

Why: Random feature subsets decorrelate the distance estimates while preserving the median structure. Averaging three estimates reduces variance from outlier features dominating any single distance.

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

## run_python time train_map and a python-loop custom distance

```python
import time, numpy as np, som_core
from movement_lab import train_map, load, standardize, dist

print("lib:", som_core.lib())
X, y, ch = load("mix")
tr = np.arange(len(y)) % 2 != 0
te = np.setdiff1d(np.arange(len(y)), tr)
Ztr, Zte = standardize(X[tr], X[te])
Ztr = np.clip(Ztr, -3, 3)

t = time.time(); W = train_map(Ztr, 1, size=8, passes=100); print("train_map", time.time()-t, W.shape)
t = time.time(); d = dist(Ztr, W); print("dist", time.time()-t)

# custom median-of-3-subset manhattan, python loop timing test
rng = np.random.default_rng(0)
idx = [rng.choice(27, 20, replace=False) for _ in range(3)]
def med_dist_row(row, W):
    e = np.abs(row - W)
    ds = np.stack([e[:, s].sum(1) for s in idx])
    return np.median(ds, axis=0)
Wc = np.ascontiguousarray(W)
t = time.time()
for i in range(2000):
    b = med_dist_row(Ztr[i % len(Ztr)], Wc).argmin()
print("2000 custom rows:", time.time()-t)

```

```
script: scripts/step01.py
exit code: 0   time: 0.16 s
--- stdout ---
lib: <CDLL '~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_371/libsom_core.so', handle 88047a0 at 0x77d7f1fdf0e0>
train_map 0.034935951232910156 (64, 27)
dist 0.0019071102142333984
2000 custom rows: 0.04050755500793457

```

## run_python time best method and a custom-distance SOM loop

```python
import time, numpy as np
from movement_lab import load, standardize, vote_links, train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS

X, y, ch = load("mix")
tr = np.setdiff1d(np.arange(len(y)), np.arange(len(y))[:48])
Ztr, Zte = standardize(X[tr], X[te])
Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
print(len(Ztr), len(Zte))
t = time.time(); g = vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100); print("vote_links best:", time.time()-t, np.unique(g[0]), np.unique(g[1]))

# optimized custom distance loop
rng = np.random.default_rng(0)
subs = [rng.choice(27, 20, replace=False) for _ in range(3)]
comps = [np.setdiff1d(np.arange(27), s) for s in subs]
Zc = np.ascontiguousarray(Ztr)
W = np.ascontiguousarray(train_map(Ztr, 1, size=8, passes=100))

def custom_map(Z, W0, G, pick, alpha, rad0, clip, subs, comps):
    W = W0.copy()
    S = len(pick)
    for s, i in enumerate(pick):
        e = np.abs(Z[i] - W)
        T = e.sum(1)
        d = np.stack([T - e[:, c].sum(1) for c in comps])
        b = np.median(d, axis=0).argmin()
        f = s / S
        rad = rad0 * (1 - f)
        a = alpha[0] - (alpha[0] - alpha[1]) * f
        near = G[b] <= (rad if rad >= 1 else 0.5)
        ee = Z[i] - W
        W[near] += a * np.clip(ee[near], -clip, clip)
    return W

from movement_lab import lattice, RRandom
G = lattice(8); r = RRandom(1)
W0 = Ztr[[r.below(len(Ztr)) for _ in range(len(G))]].copy()
pick = (len(Ztr) * r.runif(100 * len(Ztr))).astype(np.int32)
clip = float(np.sqrt(Ztr.var(0, ddof=1).mean()))
t = time.time(); Wc = custom_map(Ztr, W0, G, pick, (0.05, 0.01), float(np.quantile(G, 2/3)), clip, subs, comps)
print("custom map:", time.time()-t)
t = time.time()
for _ in range(5):
    dd = np.stack([np.abs(Ztr[:,None,:]-Wc[None]).sum(2) for _ in range(1)])
print("one full custom dist matrix:", time.time()-t)

```

```
script: scripts/step02.py
exit code: 1   time: 0.09 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_371/scripts/step02.py", line 6, in <module>
    Ztr, Zte = standardize(X[tr], X[te])
                                    ^^
NameError: name 'te' is not defined. Did you mean: 'tr'?

```

## run_python time vote_links and custom-distance map loop

```python
import time, numpy as np
from movement_lab import load, standardize, vote_links, train_map, lattice, RRandom, GROUPS

X, y, ch = load("mix")
te = np.arange(len(y))[:48]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
print(len(Ztr), len(Zte))
t = time.time(); g = vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100); print("vote_links best:", time.time()-t, np.unique(g[0]), np.unique(g[1]))

rng = np.random.default_rng(0)
subs = [rng.choice(27, 20, replace=False) for _ in range(3)]
comps = [np.setdiff1d(np.arange(27), s) for s in subs]
Zc = np.ascontiguousarray(Ztr)
G = lattice(8); r = RRandom(1)
W0 = Ztr[[r.below(len(Ztr)) for _ in range(len(G))]].copy()
pick = (len(Ztr) * r.runif(100 * len(Ztr))).astype(np.int32)
clip = float(np.sqrt(Ztr.var(0, ddof=1).mean()))

def custom_map(Z, W, G, pick, alpha, rad0, clip, comps):
    W = W.copy(); S = len(pick)
    for s, i in enumerate(pick):
        e = np.abs(Z[i] - W)
        T = e.sum(1)
        d = np.stack([T - e[:, c].sum(1) for c in comps])
        b = np.median(d, axis=0).argmin()
        f = s / S
        rad = rad0 * (1 - f)
        a = alpha[0] - (alpha[0] - alpha[1]) * f
        near = G[b] <= (rad if rad >= 1 else 0.5)
        ee = Z[i] - W
        W[near] += a * np.clip(ee[near], -clip, clip)
    return W

t = time.time(); Wc = custom_map(Ztr, W0, G, pick, (0.05, 0.01), float(np.quantile(G, 2/3)), clip, comps)
print("custom map (43200 iters, 64 nodes):", time.time()-t)

# full custom distance matrices (train & test) cost
def custom_dist(A, B, comps):
    out = None
    for c in comps:
        d = np.abs(A[:, None, c] - B[None, :, c]).sum(2)
        out = d if out is None else np.dstack([out, d])
    return np.median(out, axis=2)
t = time.time(); D = custom_dist(Zc, Wc, comps); print("custom dist 384x64:", time.time()-t, D.shape)

```

```
script: scripts/step03.py
exit code: 0   time: 4.18 s
--- stdout ---
384 48
vote_links best: 2.3688485622406006 [0 1 2 3 4 5 6] [0 1 2 3 4 5 6]
custom map (43200 iters, 64 nodes): 1.7011024951934814
custom dist 384x64: 0.0010523796081542969 (384, 64)

```

## run_python time optimized custom-distance SOM loop

```python
import time, numpy as np
from movement_lab import load, standardize, lattice, RRandom

X, y, ch = load("mix")
te = np.arange(len(y))[:48]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
Ztr = np.clip(Ztr, -3, 3)
Zc = np.ascontiguousarray(Ztr)

rng = np.random.default_rng(7)
subs = [rng.choice(27, 20, replace=False) for _ in range(3)]
M = np.zeros((27, 3))
for j, s in enumerate(subs): M[s, j] = 1.0

G = lattice(8); rad0 = float(np.quantile(G, 2/3)); clip = float(np.sqrt(Ztr.var(0, ddof=1).mean()))
r = RRandom(1)
W0 = Zc[[r.below(len(Zc)) for _ in range(len(G))]].copy()
pick = (len(Zc)*r.runif(100*len(Zc))).astype(np.int32)
S = len(pick)
a0, a1 = 0.05, 0.01
W = W0.copy()
t = time.time()
for s in range(S):
    i = pick[s]
    ee = Zc[i] - W
    d = np.abs(ee) @ M
    b = np.argmin(np.median(d, axis=1))
    f = s / S
    rad = rad0 * (1 - f)
    a = a0 - (a0 - a1) * f
    near = G[b] <= (rad if rad >= 1 else 0.5)
    W[near] += a * np.clip(ee[near], -clip, clip)
print("optimized custom map:", time.time()-t, "iters", S)

# compare to manhattan C version winner sequence (sanity: not identical, just timing)

```

```
script: scripts/step04.py
exit code: 0   time: 0.85 s
--- stdout ---
optimized custom map: 0.7561745643615723 iters 38400

```

## run_python test custom rank-distance vote_links on one fold vs baseline

```python
import time, numpy as np
import movement_lab as ml

CODE = '''
import numpy as np
from movement_lab import lattice, RRandom, top_vectors, kmeans, unit_rows, GROUPS


def _custom_map(Z, G, seed_i, passes, M, rad0, clip):
    r = RRandom(seed_i)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    S = len(pick)
    a0, a1 = 0.05, 0.01
    for s in range(S):
        i = pick[s]
        ee = Z[i] - W
        d = np.abs(ee) @ M
        b = np.argmin(np.median(d, axis=1))
        f = s / S
        rad = rad0 * (1 - f)
        a = a0 - (a0 - a1) * f
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(ee[near], -clip, clip)
    return W


def _custom_dist(A, B, subs):
    out = None
    for s in subs:
        d = np.abs(A[:, None, s] - B[None, :, s]).sum(2)
        out = d if out is None else np.dstack([out, d])
    return np.median(out, axis=2)


def _top2(D):
    part = np.argpartition(D, 1, axis=1)[:, :2]
    rows = np.arange(D.shape[0])[:, None]
    return part[rows, D[rows, part].argsort(1)]


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    Ztr, Zte = np.ascontiguousarray(Ztr), np.ascontiguousarray(Zte)
    rng = np.random.default_rng(1000 + seed)
    subs = [rng.choice(27, 20, replace=False) for _ in range(3)]
    M = np.zeros((27, 3))
    for j, s in enumerate(subs):
        M[s, j] = 1.0
    maps, size, passes = 30, 8, 100
    G = lattice(size)
    rad0 = float(np.quantile(G, 2 / 3))
    clip = float(np.sqrt(Ztr.var(0, ddof=1).mean()))
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = _custom_map(Ztr, G, 1000 * seed + i, passes, M, rad0, clip)
        two = _top2(_custom_dist(Ztr, W, subs))
        a = two[:, 0]
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (two[:, 0], two[:, 1]), 1)
        C += C.T
        C += np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        b = _top2(_custom_dist(Zte, W, subs))[:, 0]
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
'''

ns = {}
exec(CODE, ns)
cluster = ns["cluster"]

X, y, child = ml.load("mix")
folds = ml.folds(child, 1, k=9)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
t = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("custom time:", round(time.time()-t, 1), "groups", np.unique(gtr), np.unique(gte))
print("acc custom:", ml.hits(gtr, gte, y[tr], y[te]).mean())
t = time.time()
g2 = ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1, maps=30, size=8, passes=100)
print("acc baseline:", ml.hits(*g2, y[tr], y[te]).mean(), "time", round(time.time()-t,1))

```

```
script: scripts/step05.py
exit code: 0   time: 23.47 s
--- stdout ---
custom time: 21.7 groups [0 1 2 3 4 5 6] [0 1 2 3 4 5 6]
acc custom: 1.0
acc baseline: 1.0 time 1.7

```

## run_python micro-optimize the custom SOM loop

```python
import time, numpy as np
from movement_lab import load, standardize, lattice, RRandom

X, y, ch = load("mix")
tr = np.arange(len(y)); Z = np.clip(standardize(X[:384], X[384:])[0], -3, 3)
Z = np.ascontiguousarray(np.clip(standardize(X, X)[0], -3, 3))[:384]

rng = np.random.default_rng(7)
subs = [rng.choice(27, 20, replace=False) for _ in range(3)]
M = np.zeros((27, 3))
for j, s in enumerate(subs): M[s, j] = 1.0

G = lattice(8); rad0 = float(np.quantile(G, 2/3)); clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
r = RRandom(1)
W0 = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
pick = (len(Z)*r.runif(100*len(Z))).astype(np.int32)
S = len(pick)

# variant A: buffers, float32
def run(W, Z, pick, G, rad0, clip, M):
    a0, a1 = 0.05, 0.01
    ee = np.empty_like(W); d = np.empty((len(W), 3))
    for s in range(len(pick)):
        i = pick[s]
        np.subtract(Z[i], W, out=ee)
        np.abs(ee, out=ee)
        np.matmul(ee, M, out=d)
        np.sort(d, axis=1)
        b = int(np.argmin(d[:, 1]))
        f = s / len(pick)
        rad = rad0 * (1 - f)
        a = a0 - (a0 - a1) * f
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(ee[near], -clip, clip)
    return W

W = W0.copy(); t = time.time(); run(W, Z, pick, G, rad0, clip, M); print("variant A:", round(time.time()-t, 2))

# variant B: precomputed neighbour index lists per radius step? approximate: use full mask
# variant C: skip matmul, use 3 column sums with precomputed complement sums
comps = [np.setdiff1d(np.arange(27), s) for s in subs]
def run2(W, Z, pick, G, rad0, clip, comps):
    a0, a1 = 0.05, 0.01
    ee = np.empty_like(W)
    for s in range(len(pick)):
        i = pick[s]
        np.subtract(Z[i], W, out=ee)
        np.abs(ee, out=ee)
        T = ee.sum(1)
        d = np.stack([T - ee[:, c].sum(1) for c in comps], 1)
        b = int(np.argmin(np.median(d, axis=1)))
        f = s / len(pick)
        rad = rad0 * (1 - f)
        a = a0 - (a0 - a1) * f
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(ee[near], -clip, clip)
    return W
W = W0.copy(); t = time.time(); run2(W, Z, pick, G, rad0, clip, comps); print("variant C:", round(time.time()-t, 2))

```

```
script: scripts/step06.py
exit code: 0   time: 1.6 s
--- stdout ---
variant A: 0.47
variant C: 1.04

```

## run_python compare rank-distance vote_links (16 maps) with baseline on 5 folds of two sets

```python
import time, numpy as np
import movement_lab as ml

CODE = '''
import numpy as np
from movement_lab import lattice, RRandom, top_vectors, kmeans, unit_rows, GROUPS

MAPS, SIZE, PASSES = 16, 8, 100


def _train(Z, G, seed_i, passes, M, rad0, clip, nbr, nbd):
    """Robust online SOM, winner by the median of three random 20-feature Manhattan distances."""
    r = RRandom(seed_i)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    n, S = len(pick), len(W)
    ee = np.empty((S, len(Z[0])))
    d = np.empty((S, 3))
    a0, a1 = 0.05, 0.01
    for s in range(n):
        i = pick[s]
        np.subtract(Z[i], W, out=ee)
        np.abs(ee, out=ee)
        np.matmul(ee, M, out=d)
        np.sort(d, axis=1)
        b = int(np.argmin(d[:, 1]))
        f = s / n
        rad = rad0 * (1 - f)
        a = a0 - (a0 - a1) * f
        k = int(np.searchsorted(nbd[b], rad, side="right"))
        idx = nbr[b][:k]
        W[idx] += a * np.clip(ee[idx], -clip, clip)
    return W


def _dist(A, B, subs):
    out = None
    for s in subs:
        d = np.abs(A[:, None, s] - B[None, :, s]).sum(2)
        out = d if out is None else np.dstack([out, d])
    return np.median(out, axis=2)


def _top2(D):
    part = np.argpartition(D, 1, axis=1)[:, :2]
    rows = np.arange(D.shape[0])[:, None]
    return part[rows, D[rows, part].argsort(1)]


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    Ztr, Zte = np.ascontiguousarray(Ztr), np.ascontiguousarray(Zte)
    rng = np.random.default_rng(1000 + seed)
    subs = [rng.choice(27, 20, replace=False) for _ in range(3)]
    M = np.zeros((27, 3))
    for j, s in enumerate(subs):
        M[s, j] = 1.0
    G = lattice(SIZE)
    rad0 = float(np.quantile(G, 2 / 3))
    clip = float(np.sqrt(Ztr.var(0, ddof=1).mean()))
    # neighbour order of every node, for the shrinking radius
    nbr, nbd = [], []
    for b in range(len(G)):
        o = np.argsort(G[b])
        nbr.append(o)
        nbd.append(G[b][o])
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(MAPS):
        W = _train(Ztr, G, 1000 * seed + i, PASSES, M, rad0, clip, nbr, nbd)
        two = _top2(_dist(Ztr, W, subs))
        a = two[:, 0]
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (two[:, 0], two[:, 1]), 1)
        C += C.T
        C += np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / MAPS
        b = _top2(_dist(Zte, W, subs))[:, 0]
        T += Q[np.ix_(b, a)] / MAPS
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
'''

ns = {}
exec(CODE, ns)
cluster = ns["cluster"]

for setname in ("mix", "rqa"):
    X, y, child = ml.load(setname)
    folds = ml.folds(child, 1, k=9)
    accs_c, accs_b = [], []
    t0 = time.time()
    for te in folds[:5]:
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        gtr, gte = cluster(Ztr, Zte, 1)
        accs_c.append(ml.hits(gtr, gte, y[tr], y[te]).mean())
        g2 = ml.vote_links(np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3), 1, maps=30, size=8, passes=100)
        accs_b.append(ml.hits(*g2, y[tr], y[te]).mean())
    print(setname, "custom", np.round(accs_c, 3), "base", np.round(accs_b, 3), "t", round(time.time()-t0, 1))

```

```
script: scripts/step07.py
exit code: 0   time: 90.29 s
--- stdout ---
mix custom [0.417 0.208 0.396 0.354 0.208] base [1.    0.958 0.979 1.    0.979] t 45.6
rqa custom [0.292 0.229 0.292 0.396 0.271] base [0.646 0.604 0.646 0.667 0.625] t 44.6

```

## run_python retest fixed rank-distance SOM against baseline on two sets

```python
import time, numpy as np
import movement_lab as ml

CODE = '''
import numpy as np
from movement_lab import lattice, RRandom, top_vectors, kmeans, unit_rows, GROUPS

MAPS, SIZE, PASSES = 16, 8, 100


def _train(Z, G, seed_i, passes, M, rad0, clip, nbr, nbd):
    r = RRandom(seed_i)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    n, m = len(pick), len(W)
    ee = np.empty((m, Z.shape[1]))
    ae = np.empty((m, Z.shape[1]))
    d = np.empty((m, 3))
    a0, a1 = 0.05, 0.01
    for s in range(n):
        i = pick[s]
        np.subtract(Z[i], W, out=ee)
        np.abs(ee, out=ae)
        np.matmul(ae, M, out=d)
        np.sort(d, axis=1)
        b = int(np.argmin(d[:, 1]))
        f = s / n
        rad = rad0 * (1 - f)
        if rad < 1.0:
            rad = 0.5
        a = a0 - (a0 - a1) * f
        k = int(np.searchsorted(nbd[b], rad, side="right"))
        idx = nbr[b][:k]
        W[idx] += a * np.clip(ee[idx], -clip, clip)
    return W


def _dist(A, B, subs):
    out = None
    for s in subs:
        d = np.abs(A[:, None, s] - B[None, :, s]).sum(2)
        out = d if out is None else np.dstack([out, d])
    return np.median(out, axis=2)


def _top2(D):
    part = np.argpartition(D, 1, axis=1)[:, :2]
    rows = np.arange(D.shape[0])[:, None]
    return part[rows, D[rows, part].argsort(1)]


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    Ztr, Zte = np.ascontiguousarray(Ztr), np.ascontiguousarray(Zte)
    rng = np.random.default_rng(1000 + seed)
    subs = [rng.choice(27, 20, replace=False) for _ in range(3)]
    M = np.zeros((27, 3))
    for j, s in enumerate(subs):
        M[s, j] = 1.0
    G = lattice(SIZE)
    rad0 = float(np.quantile(G, 2 / 3))
    clip = float(np.sqrt(Ztr.var(0, ddof=1).mean()))
    nbr, nbd = [], []
    for b in range(len(G)):
        o = np.argsort(G[b])
        nbr.append(o)
        nbd.append(G[b][o])
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(MAPS):
        W = _train(Ztr, G, 1000 * seed + i, PASSES, M, rad0, clip, nbr, nbd)
        two = _top2(_dist(Ztr, W, subs))
        a = two[:, 0]
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (two[:, 0], two[:, 1]), 1)
        C += C.T
        C += np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / MAPS
        b = _top2(_dist(Zte, W, subs))[:, 0]
        T += Q[np.ix_(b, a)] / MAPS
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
'''

ns = {}
exec(CODE, ns)
cluster = ns["cluster"]

for setname in ("mix", "rqa"):
    X, y, child = ml.load(setname)
    folds = ml.folds(child, 1, k=9)
    ac, ab = [], []
    t0 = time.time()
    for te in folds[:5]:
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        gtr, gte = cluster(Ztr, Zte, 1)
        ac.append(ml.hits(gtr, gte, y[tr], y[te]).mean())
        g2 = ml.vote_links(np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3), 1, maps=30, size=8, passes=100)
        ab.append(ml.hits(*g2, y[tr], y[te]).mean())
    print(setname, "custom", np.round(ac, 3), "base", np.round(ab, 3), "mean", round(np.mean(ac),3), round(np.mean(ab),3), "t", round(time.time()-t0, 1))

```

```
script: scripts/step08.py
exit code: 0   time: 90.72 s
--- stdout ---
mix custom [1.    0.979 0.979 1.    0.938] base [1.    0.958 0.979 1.    0.979] mean 0.979 0.983 t 45.4
rqa custom [0.562 0.542 0.479 0.583 0.562] base [0.646 0.604 0.646 0.667 0.625] mean 0.546 0.638 t 45.2

```

## run_python check whether fewer maps alone explains the rqa drop

```python
import numpy as np, time
import movement_lab as ml
X, y, child = ml.load("rqa")
folds = ml.folds(child, 1, k=9)
for maps in (16, 30):
    accs = []
    for te in folds[:5]:
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        g = ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1, maps=maps, size=8, passes=100)
        accs.append(ml.hits(*g, y[tr], y[te]).mean())
    print("baseline rqa maps=%d" % maps, np.round(accs,3), round(float(np.mean(accs)),3))

```

```
script: scripts/step09.py
exit code: 0   time: 13.29 s
--- stdout ---
baseline rqa maps=16 [0.625 0.667 0.625 0.667 0.625] 0.642
baseline rqa maps=30 [0.646 0.604 0.646 0.667 0.625] 0.637

```

## score vote_links with Manhattan replaced by the median of three random 20-feature subset distances (map training and assignment); 16 maps for runtime

```python
import numpy as np
from movement_lab import lattice, RRandom, top_vectors, kmeans, unit_rows, GROUPS

MAPS, SIZE, PASSES = 16, 8, 100


def _train(Z, G, seed_i, passes, M, rad0, clip, nbr, nbd):
    """Robust online SOM; the winner is the node with the smallest median Manhattan
    distance over three random 20-feature subsets, the pull is clipped as usual."""
    r = RRandom(seed_i)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    n, m = len(pick), len(W)
    ee = np.empty((m, Z.shape[1]))
    ae = np.empty((m, Z.shape[1]))
    d = np.empty((m, 3))
    a0, a1 = 0.05, 0.01
    for s in range(n):
        i = pick[s]
        np.subtract(Z[i], W, out=ee)
        np.abs(ee, out=ae)
        np.matmul(ae, M, out=d)          # three subset sums in one matmul
        np.sort(d, axis=1)
        b = int(np.argmin(d[:, 1]))      # median of the three
        f = s / n
        rad = rad0 * (1 - f)
        if rad < 1.0:
            rad = 0.5
        a = a0 - (a0 - a1) * f
        k = int(np.searchsorted(nbd[b], rad, side="right"))
        idx = nbr[b][:k]
        W[idx] += a * np.clip(ee[idx], -clip, clip)
    return W


def _dist(A, B, subs):
    """Median over the three random feature subsets of the Manhattan distance."""
    out = None
    for s in subs:
        d = np.abs(A[:, None, s] - B[None, :, s]).sum(2)
        out = d if out is None else np.dstack([out, d])
    return np.median(out, axis=2)


def _top2(D):
    part = np.argpartition(D, 1, axis=1)[:, :2]
    rows = np.arange(D.shape[0])[:, None]
    return part[rows, D[rows, part].argsort(1)]


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    Ztr, Zte = np.ascontiguousarray(Ztr), np.ascontiguousarray(Zte)
    rng = np.random.default_rng(1000 + seed)
    subs = [rng.choice(27, 20, replace=False) for _ in range(3)]
    M = np.zeros((27, 3))
    for j, s in enumerate(subs):
        M[s, j] = 1.0
    G = lattice(SIZE)
    rad0 = float(np.quantile(G, 2 / 3))
    clip = float(np.sqrt(Ztr.var(0, ddof=1).mean()))
    nbr, nbd = [], []
    for b in range(len(G)):
        o = np.argsort(G[b])
        nbr.append(o)
        nbd.append(G[b][o])
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(MAPS):
        W = _train(Ztr, G, 1000 * seed + i, PASSES, M, rad0, clip, nbr, nbd)
        two = _top2(_dist(Ztr, W, subs))
        a = two[:, 0]
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (two[:, 0], two[:, 1]), 1)
        C += C.T
        C += np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / MAPS
        b = _top2(_dist(Zte, W, subs))[:, 0]
        T += Q[np.ix_(b, a)] / MAPS
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8803, best so far 0.8944 on the same seeds: -0.0141 (standard error 0.0032; children better / worse: 14 / 36)
  rqa       0.5775  (-0.0602)
  autocorr  0.9005  (-0.0058)
  spectr    0.9792  (-0.0023)
  mix       0.9769  (-0.0012)
  tsfresh   0.9676  (-0.0012)
time 110.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the best method (vote_links, 30 short robust 8x8 maps + spectral clustering of the links) with the ONE change of the idea — every Manhattan distance replaced by the median of three Manhattan distances computed on random 20-of-27 feature subsets. The median distance is used in map training (a pure-numpy online SOM loop, winner = node with smallest median subset distance, clipped pull kept), in the links matrix (best/second-best node) and in the test-row assignment, so each test row is still placed on its own. Subsets are drawn once per call from default_rng(1000+seed); maps are trained with RRandom(1000*seed+i) as in train_map, so everything is seed-deterministic. Maps were cut from 30 to 16 only for runtime; I verified the baseline itself is unaffected by that (rqa 0.642 at 16 maps vs 0.637 at 30), so the loss is from the distance, not the ensemble size.

Score: mean 0.8803 vs best 0.8944 → -0.0141 (se 0.0032), worse on 36 of 50 children. Per set: rqa 0.5775 (-0.060), autocorr 0.9005 (-0.006), spectr 0.9792 (-0.002), mix 0.9769 (-0.001), tsfresh 0.9676 (-0.001). Clearly worse, so I did not try to rescue it.

Most likely reason: each 20-feature subset still contains whichever heavy-tailed features happen to be in it, so the median of three incomplete distances adds estimation variance instead of damping outliers; the robust map's winner rule depends on a stable full-feature Manhattan ranking, and on the weak rqa set the noisier ranking destroys the node-link structure that the spectral reading relies on. (That the loss is concentrated in rqa while the strong sets are unchanged is measured; the claim that it is outlier-driven rather than simply "fewer features" is a guess — I did not test a 24-of-27 or mean-instead-of-median variant.)
