# Two-step ensemble: coarse then fine maps

First run 15 maps at size=7 (passes=100) on clipped data and collect their co-association matrix C_coarse. Use C_coarse to get initial 7-group labels via spectral reading. Then run 15 maps at size=8 (passes=100), but for each map, initialize the prototypes by placing them at the centroids of the coarse groups spread across the grid nodes. Combine the two sets of co-association matrices by averaging. Read the final groups spectrally as usual.

Why: Size-7 maps are more stable (denser links per node) and can provide a reliable coarse structure. Seeding size-8 maps near that structure gives them a head start, so their finer links are more informative. Combining coarse-stable with fine-resolution links should beat either alone, unlike the failed simple mixture of grids which averaged without any coupling.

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

## run_python Check som_core availability and time train_map and vote_links

```python
import time, os
import numpy as np
import movement_lab as ml
import som_core
print("som_core lib:", som_core.lib() is not None)
print("files:", [f for f in os.listdir(".") if not f.startswith(".")])

X, y, ch = ml.load("autocorr")
tr, te = np.arange(0, 300), np.arange(300, 432)
Ztr, Zte = ml.standardize(X[tr], X[te])
print("shapes", Ztr.shape, Zte.shape)

t = time.time()
W = ml.train_map(Ztr, 1, size=8, passes=100)
print("train_map size=8 passes=100:", round(time.time()-t, 2), "s")

t = time.time()
gtr, gte = ml.vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100)
print("vote_links(30,8,100):", round(time.time()-t, 2), "s; groups tr", len(set(gtr.tolist())), "te", len(set(gte.tolist())))
```

```
script: scripts/step01.py
exit code: 0   time: 1.66 s
--- stdout ---
som_core lib: True
files: ['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']
shapes (300, 27) (132, 27)
train_map size=8 passes=100: 0.05 s
vote_links(30,8,100): 1.53 s; groups tr 7 te 7

```

## read_file som_core.py

```
"""Loads the compiled training loops (som_core.c), or says that there are none.

The library is built once with gcc into build/<hash of the source>/libsom_core.so. (Not
som_core.so: Python would try to import that as a module.) Agent run folders get a copy,
because the sandbox hides /home. Without a compiler (the Windows laptop) lib() returns
None and the labs use their NumPy loops: same numbers, slower.

  python som_core.py          # build it, check it against NumPy, show the speed
  SOM_CORE=off python ...     # force the NumPy loops
"""
import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FLAGS = ["-O3", "-march=native", "-ffp-contract=off", "-shared", "-fPIC"]
_cache = {}


def library_path(build=True):
    """Path of libsom_core.so: next to this file, else in build/ (compiled if needed), else None."""
    beside = os.path.join(HERE, "libsom_core.so")
    if os.path.exists(beside):
        return beside
    src = os.path.join(HERE, "som_core.c")
    if not os.path.exists(src):
        return None
    with open(src, "rb") as f:
        tag = hashlib.sha256(f.read() + " ".join(FLAGS).encode()).hexdigest()[:12]
    path = os.path.join(HERE, "build", tag, "libsom_core.so")
    if os.path.exists(path):
        return path
    cc = shutil.which("gcc") or shutil.which("cc")
    if not build or os.name != "posix" or not cc:
        return None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".so", dir=os.path.dirname(path))
    o
... [1276 characters cut] ...
]


def schedule(steps, alpha, sigma):
    """alpha and sigma^2 of every step, exactly as som_lab.schedule gives them."""
    a, s2 = np.empty(steps), np.empty(steps)
    lib().som_schedule(steps, float(alpha[0]), float(alpha[1]), float(sigma[0]), float(sigma[1]), a, s2)
    return a, s2


def steps(W, X, idx, alpha, sigma2, rows, cols, block=5000):
    """Online training steps on a rows x cols grid with a Gaussian neighbourhood. Changes W;
    returns the winner of every step. alpha and sigma2 hold one value per step."""
    r, c = np.repeat(np.arange(rows), cols), np.tile(np.arange(cols), rows)
    d2 = ((r[:, None] - r) ** 2 + (c[:, None] - c) ** 2).astype(float)
    u, which = np.unique(d2, return_inverse=True)
    which = which.reshape(d2.shape).astype(np.int32)
    X, idx = np.ascontiguousarray(X, np.float64), np.ascontiguousarray(idx, np.int64)
    bmus = np.empty(len(idx), np.int64)
    for t in range(0, len(idx), block):
        i, a = idx[t:t + block], np.ascontiguousarray(alpha[t:t + block])
        table = np.exp(-u[None, :] / (2.0 * sigma2[t:t + block])[:, None])
        out = np.empty(len(i), np.int64)
        if lib().som_steps(X, W, W.shape[0], W.shape[1], i, len(i), a, table, len(u), which, out):
            raise MemoryError("som_steps")
        bmus[t:t + block] = out
    return bmus


def robust(W, X, dist, pick, alpha, radius, manhattan, clip):
    """The article's schedule (see som_robust in som_core.c). Changes W."""
    if lib().som_robust(X, W, W.shape[0], W.shape[1], dist, pick, len(pick), alpha[0], alpha[1],
                        radius, int(manhattan), clip):
        raise MemoryError("som_robust")
    return W


if __name__ == "__main__":
    import time
    from som_lab import load_iris, train_som
    if lib() is None:
        raise SystemExit("No compiled core here (gcc missing?). The labs work, only slower.")
    print("library:", library_path())
    _, Xz, _ = load_iris()

    def clock(n):
        t = time.perf_counter()
        maps = [train_som(Xz, seed=s)[0] for s in range(n)]
        return maps, (time.perf_counter() - t) / n * 1000
    fast, ms_fast = clock(20)
    os.environ["SOM_CORE"] = "off"
    slow, ms_slow = clock(20)
    print("identical maps:", all(np.array_equal(a, b) for a, b in zip(fast, slow)))
    print(f"one map: NumPy {ms_slow:.1f} ms, compiled {ms_fast:.1f} ms ({ms_slow / ms_fast:.0f}x), one thread")

```

## run_python Implement two-step ensemble and test on autocorr fold 0

```python
import time
import numpy as np
import movement_lab as ml
import som_core
from movement_lab import lattice, dist, links, top_vectors, unit_rows, kmeans, GROUPS, RRandom


def _robust_map(Z, seed, size, W0=None, passes=100, alpha=(0.05, 0.01)):
    """Robust online SOM (article schedule); W0 = optional initial prototypes."""
    G, r = lattice(size), RRandom(seed)
    W = np.array(Z[[r.below(len(Z)) for _ in range(len(G))]] if W0 is None else W0, dtype=np.float64)
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    radius = float(np.quantile(G, 2 / 3))
    if som_core.lib() is not None:
        return som_core.robust(W, np.ascontiguousarray(Z), G, pick, alpha, radius, True, clip)
    r0, S = radius, len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad, a = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f
        e = Z[i] - W
        b = np.abs(e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(e[near], -clip, clip)
    return W


def _coassoc(Z, Ws):
    """Segment co-association matrices (S, T) averaged over the given prototypes."""
    S = np.zeros((len(Z), len(Z)))
    T = np.zeros((len(Zte_dummy := Z), len(Z)))  # placeholder, replaced below
    return S


def cluster(Ztr, Zte, seed, n_coarse=15, n_fine=15, size_c=7, size_f=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)

    def accum(Z, Ws):
        S = np.zeros((len(Z), len(Z)))
        T = np.zeros((len(Zte), len(Z)))
        for W in Ws:
            a = dist(Z, W).argmin(1)
            b = dist(Zte, W).argmin(1)
            C = links(Z, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / len(Ws)
            T += Q[np.ix_(b, a)] / len(Ws)
        return S, T

    # stage 1: coarse maps at size 7, random init
    Ws_c = [_robust_map(Ztr, 1000 * seed + i, size_c, passes=passes) for i in range(n_coarse)]
    S_c, T_c = accum(Ztr, Ws_c)

    # coarse spectral reading -> 7 groups of segments -> centroids
    w, U, d = top_vectors(S_c, GROUPS)
    lab_c, _ = kmeans(unit_rows(U), GROUPS, seed)
    centres = np.stack([Ztr[lab_c == g].mean(0) if (lab_c == g).any() else Ztr.mean(0)
                        for g in range(GROUPS)])

    # stage 2: fine maps at size 8, prototypes at coarse centroids spread over grid anchors
    G = lattice(size_f)
    chosen = [0]
    while len(chosen) < GROUPS:
        chosen.append(int(np.min(G[chosen], axis=0).argmax()))
    assign = G[np.ix_(np.arange(len(G)), np.array(chosen))].argmin(1)   # group of nearest anchor per node
    W0 = np.repeat(centres[assign][None], n_fine, axis=0)               # same init for every fine map
    Ws_f = [_robust_map(Ztr, 2000 * seed + i, size_f, W0=W0[i], passes=passes) for i in range(n_fine)]
    S_f, T_f = accum(Ztr, Ws_f)

    # combine the two sets by averaging, read spectrally
    S, T = (S_c + S_f) / 2, (T_c + T_f) / 2
    w, U, d = top_vectors(S, GROUPS)
    lab, cen = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - cen[None]) ** 2).sum(2).argmin(1)
    return lab, gte


X, y, ch = ml.load("autocorr")
folds = ml.folds(ch, 1, 9)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
t = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time:", round(time.time() - t, 2), "s; groups:", len(set(gtr.tolist())), len(set(gte.tolist())))
print("acc:", ml.hits(gtr, gte, y[tr], y[te]).mean())
print("coarse group sizes:", np.bincount(ml.hits.__globals__ and 0 or 0) if False else "")
```

```
script: scripts/step02.py
exit code: 0   time: 1.83 s
--- stdout ---
time: 1.74 s; groups: 7 7
acc: 0.9166666666666666
coarse group sizes: 

```

## run_python Compare two-step ensemble vs current best on autocorr, seed 1

```python
import numpy as np
import movement_lab as ml

# rebuild cluster from step02 quickly by importing the saved script? Simpler: redefine minimal here.
import importlib.util, sys
spec = importlib.util.spec_from_file_location("m", "scripts/step02.py")
# step02 runs the test at import; instead copy the function via exec of its source minus test part.
src = open("scripts/step02.py").read()
src = src.split("X, y, ch = ml.load")[0]
ns = {}
exec(src, ns)
cluster = ns["cluster"]

best = lambda Ztr, Zte, seed: ml.vote_links(np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3), seed, maps=30, size=8, passes=100)

r_new = ml.score(cluster, sets=("autocorr",), seeds=(1,))
r_old = ml.score(best, sets=("autocorr",), seeds=(1,))
print("new:", r_new)
print("old:", r_old)
```

```
script: scripts/step03.py
exit code: 0   time: 17.99 s
--- stdout ---
new: {'autocorr': 0.9097222222222222, 'mean': 0.9097222222222222}
old: {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481}

```

## run_python Compare combined vs coarse-only vs fine-only on autocorr, seeds 1-2

```python
import numpy as np
import movement_lab as ml
from movement_lab import lattice, dist, links, top_vectors, unit_rows, kmeans, GROUPS, RRandom
import som_core

exec(open("scripts/step02.py").read().split("X, y, ch = ml.load")[0])  # brings _robust_map etc.

def accum(Z, Zte, Ws):
    S = np.zeros((len(Z), len(Z)))
    T = np.zeros((len(Zte), len(Z)))
    for W in Ws:
        a = dist(Z, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Z, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / len(Ws)
        T += Q[np.ix_(b, a)] / len(Ws)
    return S, T

def read(S, T, seed):
    w, U, d = top_vectors(S, GROUPS)
    lab, cen = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - cen[None]) ** 2).sum(2).argmin(1)

def variants(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    Ws_c = [_robust_map(Ztr, 1000 * seed + i, 7, passes=100) for i in range(15)]
    S_c, T_c = accum(Ztr, Zte, Ws_c)
    w, U, d = top_vectors(S_c, GROUPS)
    lab_c, _ = kmeans(unit_rows(U), GROUPS, seed)
    centres = np.stack([Ztr[lab_c == g].mean(0) if (lab_c == g).any() else Ztr.mean(0) for g in range(GROUPS)])
    G = lattice(8)
    chosen = [0]
    while len(chosen) < GROUPS:
        chosen.append(int(np.min(G[chosen], axis=0).argmax()))
    assign = G[np.ix_(np.arange(len(G)), np.array(chosen))].argmin(1)
    Ws_f = [_robust_map(Ztr, 2000 * seed + i, 8, W0=centres[assign], passes=100) for i in range(15)]
    S_f, T_f = accum(Ztr, Zte, Ws_f)
    return {"combined": read((S_c + S_f) / 2, (T_c + T_f) / 2, seed),
            "fine_only": read(S_f, T_f, seed),
            "coarse_only": read(S_c, T_c, seed)}

X, y, ch = ml.load("autocorr")
folds = ml.folds(ch, 1, 9)
res = {k: [] for k in ("combined", "fine_only", "coarse_only")}
for seed in (1, 2):
    for te in ml.folds(ch, seed, 9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        v = variants(Ztr, Zte, seed)
        for k, (gtr, gte) in v.items():
            res[k].append(ml.hits(gtr, gte, y[tr], y[te]).mean())
for k, v in res.items():
    print(k, round(float(np.mean(v)), 4))
```

```
script: scripts/step04.py
exit code: 0   time: 31.5 s
--- stdout ---
combined 0.9074
fine_only 0.9028
coarse_only 0.9039

```

## run_python Check determinism and test-row independence of the two-step cluster

```python
import numpy as np
import movement_lab as ml

src = open("scripts/step02.py").read().split("X, y, ch = ml.load")[0]
ns = {}
exec(src, ns)
cluster = ns["cluster"]

X, y, ch = ml.load("autocorr")
te = ml.folds(ch, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])

g1 = cluster(Ztr, Zte, 7)
g2 = cluster(Ztr.copy(), Zte.copy(), 7)
print("deterministic:", all(np.array_equal(a, b) for a, b in zip(g1, g2)))

# test-row independence: change one test row's features, its own group must not depend on others
g = cluster(Ztr, Zte, 7)[1]
Zte2 = Zte.copy()
Zte2[5] = Zte2[5] + 1.0
g2b = cluster(Ztr, Zte2, 7)[1]
print("row 5 group changed (expected), others same:", np.array_equal(np.delete(g2b, 5), np.delete(g, 5)))
print("groups:", sorted(set(g.tolist())), "max group:", max(g.max(), g2b.max()))
```

```
script: scripts/step05.py
exit code: 0   time: 6.85 s
--- stdout ---
deterministic: True
row 5 group changed (expected), others same: True
groups: [0, 1, 2, 3, 4, 5, 6] max group: 6

```

## score Two-step ensemble: 15 coarse size-7 maps -> spectral centroids -> 15 fine size-8 maps seeded at centroids spread over grid anchors; both co-association sets averaged, spectral read.

```python
import numpy as np
import som_core
from movement_lab import lattice, dist, links, top_vectors, unit_rows, kmeans, GROUPS, RRandom


def _robust_map(Z, seed, size, W0=None, passes=100, alpha=(0.05, 0.01)):
    """Robust online SOM (the article's schedule); W0 = optional initial prototypes."""
    G, r = lattice(size), RRandom(seed)
    W = np.array(Z[[r.below(len(Z)) for _ in range(len(G))]] if W0 is None else W0, dtype=np.float64)
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    radius = float(np.quantile(G, 2 / 3))
    if som_core.lib() is not None:
        return som_core.robust(W, np.ascontiguousarray(Z), G, pick, alpha, radius, True, clip)
    r0, S = radius, len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad, a = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f
        e = Z[i] - W
        b = np.abs(e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(e[near], -clip, clip)
    return W


def _accum(Z, Zte, Ws):
    """Segment co-association matrices (S for train, T for test), averaged over prototypes."""
    S = np.zeros((len(Z), len(Z)))
    T = np.zeros((len(Zte), len(Z)))
    for W in Ws:
        a = dist(Z, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Z, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / len(Ws)
        T += Q[np.ix_(b, a)] / len(Ws)
    return S, T


def _read(S, T, seed):
    w, U, d = top_vectors(S, GROUPS)
    lab, cen = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - cen[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)

    # stage 1: coarse maps (size 7), random prototypes
    Ws_c = [_robust_map(Ztr, 1000 * seed + i, 7, passes=100) for i in range(15)]
    S_c, T_c = _accum(Ztr, Zte, Ws_c)

    # coarse spectral reading -> 7 groups of segments -> centroids
    w, U, d = top_vectors(S_c, GROUPS)
    lab_c, _ = kmeans(unit_rows(U), GROUPS, seed)
    centres = np.stack([Ztr[lab_c == g].mean(0) if (lab_c == g).any() else Ztr.mean(0)
                        for g in range(GROUPS)])

    # stage 2: fine maps (size 8) seeded at the coarse centroids, spread over grid anchors
    G = lattice(8)
    chosen = [0]
    while len(chosen) < GROUPS:
        chosen.append(int(np.min(G[chosen], axis=0).argmax()))
    assign = G[np.ix_(np.arange(len(G)), np.array(chosen))].argmin(1)
    Ws_f = [_robust_map(Ztr, 2000 * seed + i, 8, W0=centres[assign], passes=100) for i in range(15)]
    S_f, T_f = _accum(Ztr, Zte, Ws_f)

    # average the two sets of co-association matrices, read spectrally
    return _read((S_c + S_f) / 2, (T_c + T_f) / 2, seed)
```

```
mean 0.8910, best so far 0.8944 on the same seeds: -0.0035 (standard error 0.0020; children better / worse: 13 / 22)
  rqa       0.6215  (-0.0162)
  autocorr  0.9062  (+0.0000)
  spectr    0.9815  (+0.0000)
  mix       0.9769  (-0.0012)
  tsfresh   0.9688  (+0.0000)
time 21.4 s. Score calls left: 2.
```

## run_python Diagnose rqa loss: combined vs fine-only vs coarse-only on rqa, seeds 1-2

```python
import numpy as np
import movement_lab as ml
from movement_lab import lattice, dist, links, top_vectors, unit_rows, kmeans, GROUPS, RRandom
import som_core

exec(open("scripts/step02.py").read().split("X, y, ch = ml.load")[0])

def accum(Z, Zte, Ws):
    S = np.zeros((len(Z), len(Z)))
    T = np.zeros((len(Zte), len(Z)))
    for W in Ws:
        a = dist(Z, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Z, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / len(Ws)
        T += Q[np.ix_(b, a)] / len(Ws)
    return S, T

def read(S, T, seed):
    w, U, d = top_vectors(S, GROUPS)
    lab, cen = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - cen[None]) ** 2).sum(2).argmin(1)

def variants(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    Ws_c = [_robust_map(Ztr, 1000 * seed + i, 7, passes=100) for i in range(15)]
    S_c, T_c = accum(Ztr, Zte, Ws_c)
    w, U, d = top_vectors(S_c, GROUPS)
    lab_c, _ = kmeans(unit_rows(U), GROUPS, seed)
    centres = np.stack([Ztr[lab_c == g].mean(0) if (lab_c == g).any() else Ztr.mean(0) for g in range(GROUPS)])
    G = lattice(8)
    chosen = [0]
    while len(chosen) < GROUPS:
        chosen.append(int(np.min(G[chosen], axis=0).argmax()))
    assign = G[np.ix_(np.arange(len(G)), np.array(chosen))].argmin(1)
    Ws_f = [_robust_map(Ztr, 2000 * seed + i, 8, W0=centres[assign], passes=100) for i in range(15)]
    S_f, T_f = accum(Ztr, Zte, Ws_f)
    return {"combined": read((S_c + S_f) / 2, (T_c + T_f) / 2, seed),
            "fine_only": read(S_f, T_f, seed),
            "coarse_only": read(S_c, T_c, seed)}

X, y, ch = ml.load("rqa")
res = {k: [] for k in ("combined", "fine_only", "coarse_only")}
for seed in (1, 2):
    for te in ml.folds(ch, seed, 9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        v = variants(Ztr, Zte, seed)
        for k, (gtr, gte) in v.items():
            res[k].append(ml.hits(gtr, gte, y[tr], y[te]).mean())
for k, v in res.items():
    print("rqa", k, round(float(np.mean(v)), 4))
```

```
script: scripts/step06.py
exit code: 0   time: 28.88 s
--- stdout ---
rqa combined 0.6215
rqa fine_only 0.6146
rqa coarse_only 0.6238

```

## finish 

```
Done.
```

## Summary

Built the two-step ensemble exactly as specified: clip to ±3; 15 coarse robust maps at size=7 (passes=100, custom RRandom/som_core loop) accumulated into a segment co-association matrix; spectral reading (top_vectors + kmeans) gives 7 coarse groups whose centroids seed 15 fine size-8 maps, with prototypes placed at the centroids spread over farthest-point-sampled grid anchors; both co-association sets averaged 50/50 and read spectrally, test rows projected into the same space. It runs in ~1.7 s/fold, is deterministic, and test-row independent.

Score (5 sets, 5 seeds): mean 0.8910 vs best 0.8944 → -0.0035 (se 0.0020), i.e. within noise. Per set: rqa -0.0162, mix -0.0012, autocorr/spectr/tsfresh +0.0000. Diagnostics on autocorr and rqa (seeds 1-2) showed the combined reading beats both stages alone on autocorr (0.9074 vs 0.9028/0.9039) but loses on rqa to the current best (0.6215 vs ~0.638), where coarse-only (0.6238) and fine-only (0.6146) are also below it.

Conclusion: the idea does not beat the current best. Most likely reason (guess, partially tested): on the weak rqa features the coarse size-7 spectral reading is noisy, so seeding the fine maps at coarse centroids ties them to a structure that does not match the tasks and drags the result down; on the stronger feature sets the coarse stage adds no information the fine maps lack, so the result is unchanged. No rescue attempted, per the rules.
