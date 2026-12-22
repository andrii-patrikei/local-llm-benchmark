# Use robust correlation map distances

Before training each map, center every row across its 27 standardized features and give each row unit Euclidean norm. Replace the map's Manhattan winner distances with Euclidean distances between these row-normalized vectors, leaving prototype updates, clipping, grid size, pass count, and ensemble voting unchanged.

Why: This makes map winners depend on the pattern of task features rather than a child's overall movement magnitude. It is a different distance geometry, not another tail-trimming or feature-weighting variant.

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

## run_python list working folder, check som_core availability

```python
import os, numpy as np
print(os.listdir('.'))
import movement_lab
try:
    import som_core
    print('som_core ok', som_core.lib())
except Exception as e:
    print('som_core fail', e)
print(movement_lab.SETS)
```

```
script: scripts/step01.py
exit code: 0   time: 0.07 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']
som_core ok <CDLL '~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_388/libsom_core.so', handle 12ae6cb0 at 0x730409bda270>
('rqa', 'autocorr', 'spectr', 'mix', 'tsfresh')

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

## run_python build row-normalized Euclidean vote_links variant, verify compiled core, time one set

```python
import time, numpy as np
import movement_lab as ml
import som_core

def _norm_rows(A):
    A = A - A.mean(1, keepdims=True)
    return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)

def _train_map_euc(Z, seed, size, passes, alpha=(0.05, 0.01)):
    G, r = ml.lattice(size), ml.RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    lib = som_core.lib()
    if lib is not None:
        return som_core.robust(W, np.ascontiguousarray(Z), G, pick, alpha, float(np.quantile(G, 2/3)), 0, clip)
    r0, S = float(np.quantile(G, 2/3)), len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad, a, e = r0*(1-f), alpha[0]-(alpha[0]-alpha[1])*f, Z[i]-W
        b = (e*e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a*np.clip(e[near], -clip, clip)
    return W

# verify compiled (manhattan=0) matches numpy fallback
Z = ml.load('autocorr')[0]
Z = np.clip(ml.standardize(Z[:300], Z)[0], -3, 3)
Zn = _norm_rows(Z)
Wc = _train_map_euc(Zn, 7, 4, 50)
import movement_lab
# force numpy path by monkeypatch
lib = som_core.lib()
som_core.lib = lambda: None
Wn = _train_map_euc(Zn, 7, 4, 50)
som_core.lib = lambda: lib
print('compiled==numpy:', np.allclose(Wc, Wn), np.abs(Wc-Wn).max())

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _norm_rows(np.clip(Ztr, -3, 3)), _norm_rows(np.clip(Zte, -3, 3))
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = _train_map_euc(Ztr, 1000*seed+i, size, passes)
        a = ((Ztr[:, None, :]-W)**2).sum(2).argmin(1)
        b = ((Zte[:, None, :]-W)**2).sum(2).argmin(1)
        C = ml.links(Ztr, W, False) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C/d[:, None]/d
        S += Q[np.ix_(a, a)]/maps
        T += Q[np.ix_(b, a)]/maps
    w, U, d = ml.top_vectors(S, ml.GROUPS)
    lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    V = ml.unit_rows(T/np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None]/d @ U/w)
    return lab, ((V[:, None]-centres[None])**2).sum(2).argmin(1)

X, y, ch = ml.load('autocorr')
t0 = time.time()
r = ml.score(cluster, sets=('autocorr',), seeds=(1,))
print('time', time.time()-t0, r)
# group count and determinism check
tr = np.setdiff1d(np.arange(len(y)), ml.folds(ch, 1)[0])
gtr, gte = cluster(*ml.standardize(X[tr], X[tr]), 1)
print('groups tr', len(set(gtr.tolist())), 'te', len(set(gte.tolist())))
g2 = cluster(*ml.standardize(X[tr], X[tr]), 1)
print('deterministic', np.array_equal(gtr, g2))
```

```
script: scripts/step02.py
exit code: 0   time: 13.75 s
--- stdout ---
compiled==numpy: True 0.0
time 9.649045467376709 {'autocorr': 0.8865740740740741, 'mean': 0.8865740740740741}
groups tr 7 te 7
deterministic False

```

## run_python check whether compiled map training is deterministic

```python
import numpy as np, movement_lab as ml, som_core
def _norm_rows(A):
    A = A - A.mean(1, keepdims=True)
    return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
def _train_map_euc(Z, seed, size, passes, alpha=(0.05,0.01)):
    G, r = ml.lattice(size), ml.RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z)*r.runif(passes*len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    return som_core.robust(W, np.ascontiguousarray(Z), G, pick, alpha, float(np.quantile(G,2/3)), 0, clip)
Z = ml.load('autocorr')[0]
Z = np.clip(ml.standardize(Z, Z)[0], -3, 3); Zn = _norm_rows(Z)
A = _train_map_euc(Zn, 3, 8, 100)
B = _train_map_euc(Zn, 3, 8, 100)
print('map deterministic:', np.array_equal(A, B), np.abs(A-B).max())
C = ml.train_map(Zn, 3, size=8, passes=100)
D = ml.train_map(Zn, 3, size=8, passes=100)
print('stock robust deterministic:', np.array_equal(C, D))
```

```
script: scripts/step03.py
exit code: 0   time: 0.34 s
--- stdout ---
map deterministic: True 0.0
stock robust deterministic: True

```

## run_python recheck determinism of full cluster function

```python
import numpy as np, movement_lab as ml, som_core
def _norm_rows(A):
    A = A - A.mean(1, keepdims=True)
    return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
def _train_map_euc(Z, seed, size, passes, alpha=(0.05,0.01)):
    G, r = ml.lattice(size), ml.RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z)*r.runif(passes*len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    return som_core.robust(W, np.ascontiguousarray(Z), G, pick, alpha, float(np.quantile(G,2/3)), 0, clip)
def cluster(Ztr, Zte, seed):
    Ztr, Zte = _norm_rows(np.clip(Ztr,-3,3)), _norm_rows(np.clip(Zte,-3,3))
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr),len(Ztr))); T = np.zeros((len(Zte),len(Ztr)))
    for i in range(maps):
        W = _train_map_euc(Ztr, 1000*seed+i, size, passes)
        a = ((Ztr[:,None,:]-W)**2).sum(2).argmin(1)
        b = ((Zte[:,None,:]-W)**2).sum(2).argmin(1)
        C = ml.links(Ztr, W, False) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1),1))
        Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps
        T += Q[np.ix_(b,a)]/maps
    w,U,d = ml.top_vectors(S, ml.GROUPS)
    lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    V = ml.unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U/w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)
X,y,ch = ml.load('autocorr')
tr = np.setdiff1d(np.arange(len(y)), ml.folds(ch,1)[0])
Ztr, Zte = ml.standardize(X[tr], X[tr])
g1 = cluster(Ztr, Zte, 1)
g2 = cluster(Ztr, Zte, 1)
print('gtr equal:', np.array_equal(g1[0], g2[0]), 'gte equal:', np.array_equal(g1[1], g2[1]))
print('diffs', (g1[0]!=g2[0]).sum(), (g1[1]!=g2[1]).sum())
```

```
script: scripts/step04.py
exit code: 0   time: 3.94 s
--- stdout ---
gtr equal: True gte equal: True
diffs 0 0

```

## score Row-normalized (centered, unit-norm) vectors; Euclidean map winners with clipped robust pull; same 30x8x100 vote ensemble.

```python
import numpy as np
import movement_lab as ml
import som_core


def _norm_rows(A):
    A = A - A.mean(1, keepdims=True)
    return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)


def _train_map_euc(Z, seed, size, passes, alpha=(0.05, 0.01)):
    G, r = ml.lattice(size), ml.RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    lib = som_core.lib()
    if lib is not None:
        return som_core.robust(W, np.ascontiguousarray(Z), G, pick, alpha,
                               float(np.quantile(G, 2 / 3)), 0, clip)
    r0, S = float(np.quantile(G, 2 / 3)), len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad, a, e = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f, Z[i] - W
        b = (e * e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(e[near], -clip, clip)
    return W


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _norm_rows(np.clip(Ztr, -3, 3)), _norm_rows(np.clip(Zte, -3, 3))
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = _train_map_euc(Ztr, 1000 * seed + i, size, passes)
        a = ((Ztr[:, None, :] - W) ** 2).sum(2).argmin(1)
        b = ((Zte[:, None, :] - W) ** 2).sum(2).argmin(1)
        C = ml.links(Ztr, W, False) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = ml.top_vectors(S, ml.GROUPS)
    lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8769, best so far 0.8944 on the same seeds: -0.0176 (standard error 0.0076; children better / worse: 16 / 36)
  rqa       0.6493  (+0.0116)
  autocorr  0.8762  (-0.0301)
  spectr    0.9549  (-0.0266)
  mix       0.9479  (-0.0301)
  tsfresh   0.9560  (-0.0127)
time 24.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: a vote_links ensemble (30 maps, 8x8 hex grid, 100 passes) in which every standardized feature row is first centered across its 27 features and rescaled to unit Euclidean norm, and the map's winner uses Euclidean distance on these row-normalized vectors (robust clipped pull kept, clip computed on the normalized rows); links and test assignment also Euclidean. Verified the compiled core path (manhattan=0, clip) matches a NumPy fallback exactly, the function is deterministic, and gives 7 groups. Scored on all five sets: mean 0.8769 vs current best 0.8944 (-0.0176, SE 0.0076), worse on autocorr, spectr, mix and tsfresh, slightly better only on rqa (+0.012). Most likely reason: row centering removes the per-segment overall magnitude, but that magnitude (and the absolute feature scale) carries task information the Manhattan winner on standardized features exploits; normalizing each row destroys this shared scale cue, so map winners and node links become less task-discriminative. Guess (untested): the loss would shrink if prototypes were also row-normalized or if centering were only applied to the heaviest-tailed sets.
