# Covered prototype start

Keep clipping and all vote_links settings: maps=20, size=7, passes=200. For each map, replace only the random prototype initialization: choose 49 rows by farthest-point sampling from Ztr, starting with the row farthest from the column mean and then repeatedly choosing the row whose smallest Manhattan distance to chosen rows is largest. Set W = Ztr[chosen] + 0.05 * np.random.default_rng(1000 * seed + i).standard_normal((49, 27)), then run the existing robust SOM update loop from train_map with this W.

Why: Random starts can leave the crawling patch unsupported, so many maps fail in the same place. A covered standard start with small tolerance gives every map a load path to the crawling region and makes the vote redundant.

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

## run_python run FPS-init vote_links on rqa seed 1, check timing and group count

```python
import numpy as np, time
import som_core
from movement_lab import lattice, links, top_vectors, unit_rows, kmeans, dist, GROUPS, RRandom, load, standardize, folds, hits, score

def fps_rows(Z, n):
    d = np.abs(Z - Z.mean(0)).sum(1)
    first = int(d.argmax())
    chosen = [first]
    mind = np.abs(Z - Z[first]).sum(1)
    mind[first] = -1.0
    for _ in range(1, n):
        i = int(mind.argmax())
        chosen.append(i)
        mind = np.minimum(mind, np.abs(Z - Z[i]).sum(1))
        mind[i] = -1.0
    return np.array(chosen)

def fps_train_map(Z, seed, size, passes, alpha=(0.05, 0.01)):
    G, r = lattice(size), RRandom(seed)
    n = len(G)
    chosen = fps_rows(Z, n)
    W = Z[chosen] + 0.05 * np.random.default_rng(seed).standard_normal((n, Z.shape[1]))
    for _ in range(n):
        r.below(len(Z))          # keep train_map's pick sequence
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    if som_core.lib() is not None:
        return som_core.robust(np.ascontiguousarray(W), np.ascontiguousarray(Z),
                               np.ascontiguousarray(G), np.ascontiguousarray(pick),
                               alpha, float(np.quantile(G, 2/3)), True, clip)
    r0, S = float(np.quantile(G, 2/3)), len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad, a = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f
        e = Z[i] - W
        b = np.abs(e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(e[near], -clip, clip)
    return W

def vote_fps(Ztr, Zte, seed, maps=20, size=7, passes=200):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = fps_train_map(Ztr, 1000 * seed + i, size, passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_fps(Ztr, Zte, seed)

# quick local check on rqa, seed 1 (9 folds)
X, y, child = load("rqa")
t0 = time.time()
accs = []
for te in folds(child, 1):
    tr = np.setdiff1d(np.arange(len(y)), te)
    gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
    accs.append(hits(gtr, gte, y[tr], y[te]))
    print("groups:", len(set(gtr) | set(gte)))
print("rqa seed1 acc:", np.mean(accs), "time:", round(time.time()-t0, 1), "s")
```

```
script: scripts/step01.py
exit code: 0   time: 2.47 s
--- stdout ---
groups: 7
groups: 7
groups: 7
groups: 7
groups: 7
groups: 7
groups: 7
groups: 7
groups: 7
rqa seed1 acc: 0.8078703703703703 time: 2.4 s

```

## run_python local accuracy of the current best on rqa seed 1 for comparison

```python
import numpy as np, time
from movement_lab import load, standardize, folds, hits, score
from movement_lab import vote_links

def best_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

X, y, child = load("rqa")
t0 = time.time()
accs = []
for te in folds(child, 1):
    tr = np.setdiff1d(np.arange(len(y)), te)
    gtr, gte = best_cluster(*standardize(X[tr], X[te]), 1)
    accs.append(hits(gtr, gte, y[tr], y[te]))
print("BEST rqa seed1 acc:", np.mean(accs), "time:", round(time.time()-t0,1), "s")
```

```
script: scripts/step02.py
exit code: 0   time: 2.34 s
--- stdout ---
BEST rqa seed1 acc: 0.8055555555555556 time: 2.3 s

```

## run_python compare FPS vs best locally on rqa and autocorr, seeds 0-2

```python
import numpy as np, time
from movement_lab import load, standardize, folds, hits
# reuse definitions by importing the previous script is messy; redefine quickly
import som_core
from movement_lab import lattice, links, top_vectors, unit_rows, kmeans, dist, GROUPS, RRandom, vote_links

def fps_rows(Z, n):
    d = np.abs(Z - Z.mean(0)).sum(1)
    chosen = [int(d.argmax())]
    mind = np.abs(Z - Z[chosen[0]]).sum(1); mind[chosen[0]] = -1.0
    for _ in range(1, n):
        i = int(mind.argmax()); chosen.append(i)
        mind = np.minimum(mind, np.abs(Z - Z[i]).sum(1)); mind[i] = -1.0
    return np.array(chosen)

def fps_train_map(Z, seed, size, passes, alpha=(0.05, 0.01)):
    G, r = lattice(size), RRandom(seed)
    n = len(G)
    chosen = fps_rows(Z, n)
    W = Z[chosen] + 0.05 * np.random.default_rng(seed).standard_normal((n, Z.shape[1]))
    for _ in range(n):
        r.below(len(Z))
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    return som_core.robust(np.ascontiguousarray(W), np.ascontiguousarray(Z),
                           np.ascontiguousarray(G), np.ascontiguousarray(pick),
                           alpha, float(np.quantile(G, 2/3)), True, clip)

def vote_fps(Ztr, Zte, seed, maps=20, size=7, passes=200):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = fps_train_map(Ztr, 1000 * seed + i, size, passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps; T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def fps_cluster(Ztr, Zte, seed):
    return vote_fps(np.clip(Ztr,-2,2), np.clip(Zte,-2,2), seed)

def best_cluster(Ztr, Zte, seed):
    from movement_lab import vote_links
    return vote_links(np.clip(Ztr,-2,2), np.clip(Zte,-2,2), seed, maps=20, size=7, passes=200)

for s in ("rqa", "autocorr"):
    X, y, child = load(s)
    for seed in (0, 1, 2):
        fa, ba = [], []
        for te in folds(child, seed):
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            fa.append(hits(*fps_cluster(Ztr, Zte, seed), y[tr], y[te]))
            ba.append(hits(*best_cluster(Ztr, Zte, seed), y[tr], y[te]))
        print(f"{s} seed{seed}: fps {np.mean(fa):.4f}  best {np.mean(ba):.4f}")
```

```
script: scripts/step03.py
exit code: 0   time: 27.17 s
--- stdout ---
rqa seed0: fps 0.8056  best 0.8032
rqa seed1: fps 0.8079  best 0.8056
rqa seed2: fps 0.7940  best 0.8009
autocorr seed0: fps 0.9583  best 0.9606
autocorr seed1: fps 0.9653  best 0.9653
autocorr seed2: fps 0.9606  best 0.9653

```

## score FPS-initialized prototypes (49 rows, small noise) instead of random, rest of vote_links unchanged

```python
import numpy as np
import som_core
from movement_lab import lattice, links, top_vectors, unit_rows, kmeans, dist, GROUPS, RRandom


def fps_rows(Z, n):
    """Farthest-point sampling: farthest row from the column mean, then the rows with the
    largest smallest Manhattan distance to the chosen ones."""
    d = np.abs(Z - Z.mean(0)).sum(1)
    chosen = [int(d.argmax())]
    mind = np.abs(Z - Z[chosen[0]]).sum(1)
    mind[chosen[0]] = -1.0
    for _ in range(1, n):
        i = int(mind.argmax())
        chosen.append(i)
        mind = np.minimum(mind, np.abs(Z - Z[i]).sum(1))
        mind[i] = -1.0
    return np.array(chosen)


def fps_train_map(Z, seed, size, passes, alpha=(0.05, 0.01)):
    """train_map's robust loop, but prototypes start on FPS rows with small noise."""
    G, r = lattice(size), RRandom(seed)
    n = len(G)
    chosen = fps_rows(Z, n)
    W = Z[chosen] + 0.05 * np.random.default_rng(seed).standard_normal((n, Z.shape[1]))
    for _ in range(n):
        r.below(len(Z))                      # keep train_map's pick sequence
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    if som_core.lib() is not None:
        return som_core.robust(np.ascontiguousarray(W), np.ascontiguousarray(Z),
                               np.ascontiguousarray(G), np.ascontiguousarray(pick),
                               alpha, float(np.quantile(G, 2 / 3)), True, clip)
    r0, S = float(np.quantile(G, 2 / 3)), len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad, a = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f
        e = Z[i] - W
        b = np.abs(e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(e[near], -clip, clip)
    return W


def vote_fps(Ztr, Zte, seed, maps=20, size=7, passes=200):
    """vote_links with FPS-initialized prototypes."""
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = fps_train_map(Ztr, 1000 * seed + i, size, passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_fps(Ztr, Zte, seed)
```

```
mean 0.8834, best so far 0.8872 on the same seeds: -0.0038 (standard error 0.0021; children better / worse: 5 / 14)
  rqa       0.8027  (-0.0081)
  autocorr  0.9641  (+0.0006)
time 2.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: kept clipping and all vote_links settings (maps=20, size=7, passes=200), but replaced each map's random prototype init with farthest-point sampling of 49 rows (first the row farthest from the column mean, then rows with the largest smallest Manhattan distance), plus 0.05*randn noise, then ran train_map's robust SOM loop with the same pick sequence. Local check on rqa/autocorr seeds 0-2 was mixed (mean ~-0.0015). Official score: mean 0.8834 vs best 0.8872 (-0.0038, se 0.0021), rqa -0.0081, autocorr +0.0006, children better/worse 5/14. The idea is worse, mainly on rqa, so I did not rescue it. Likely reason (guess): FPS puts prototypes exactly on data rows spread over the whole space, including outliers, so nodes near the crawling patch get no dedicated capacity and the 20 maps become more similar to each other — the vote loses the diversity that makes it robust; random starts let the online updates concentrate nodes where data density is high, and averaging over 20 maps already cancels bad random starts, so a fixed covered start adds nothing.
