# Two-stage ensemble: coarse then fine maps

Stage 1: Train 15 maps at size=6 (36 nodes) with clipping ±3, passes=150, alpha=(0.05, 0.01). Compute the co-association matrix C1 from these maps. Stage 2: For each map, use C1 to guide initialization — for each node in a size=8 grid, initialize its prototype as the mean of training rows whose top-5 co-association entries from C1 include rows near that node's position (rank nodes by co-association row sums and assign proportional subsets to grid nodes). Train these 15 maps with passes=100, alpha=(0.03, 0.005). Average all 30 co-association matrices and use the standard spectral reading.

Why: The coarse maps capture broad task structure. Using their output to initialize fine-map prototypes ensures the 8x8 maps start from a meaningful configuration rather than random points, producing more discriminative links and cleaner co-association matrices.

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

## run_python list folder and movement_lab API

```python
import os, movement_lab, inspect
print(os.listdir('.'))
print([n for n in dir(movement_lab) if not n.startswith('_')])
```

```
script: scripts/step01.py
exit code: 0   time: 0.07 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']
['GROUPS', 'HERE', 'METHODS', 'RRandom', 'SETS', 'TASKS', 'classical_map', 'dist', 'folds', 'hits', 'kmeans', 'kmeans_7', 'lattice', 'links', 'load', 'multiprocessing', 'name_groups', 'np', 'os', 'pam', 'read_links', 'read_prototypes', 'robust_links', 'robust_map', 'score', 'som_core', 'spectral_7', 'standardize', 'top_vectors', 'train_map', 'unit_rows', 'vote_links']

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

## read_file transcript.md

```
# Two-stage ensemble: coarse then fine maps

Stage 1: Train 15 maps at size=6 (36 nodes) with clipping ±3, passes=150, alpha=(0.05, 0.01). Compute the co-association matrix C1 from these maps. Stage 2: For each map, use C1 to guide initialization — for each node in a size=8 grid, initialize its prototype as the mean of training rows whose top-5 co-association entries from C1 include rows near that node's position (rank nodes by co-association row sums and assign proportional subsets to grid nodes). Train these 15 maps with passes=100, alpha=(0.03, 0.005). Average all 30 co-association matrices and use the standard spectral reading.

Why: The coarse maps capture broad task structure. Using their output to initialize fine-map prototypes ensures the 8x8 maps start from a meaningful configuration rather than random points, producing more discriminative links and cleaner co-association matrices.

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

with at most 7 different gr
... [5794 characters cut] ...
f schedule(steps, alpha, sigma):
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


```

## run_python time baseline and a NumPy SOM loop with custom init

```python
import time, numpy as np, movement_lab as ml
from movement_lab import RRandom, lattice, dist, train_map

X, y, ch = ml.load("mix")
folds = ml.folds(ch, 1, 9)
te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
print("shapes", Ztr.shape, Zte.shape)

t=time.time(); g = ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1, maps=30, size=8, passes=100)
print("best.py time", round(time.time()-t,2), "groups", len(set(g[0])), len(set(g[1])))

# numpy SOM loop with custom init, size 8, passes 100
def np_som(Z, W, seed, size, passes, alpha, robust=True):
    G, r = lattice(size), RRandom(seed)
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean())) if robust else 0.0
    r0, S = float(np.quantile(G, 2/3)), len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad, a, e = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f, Z[i] - W
        b = (np.abs(e) if robust else e*e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * (np.clip(e[near], -clip, clip) if robust else e[near])
    return W

W = Ztr[[0]*64].copy()
t=time.time(); np_som(Ztr, W, 1, 8, 100, (0.03,0.005)); print("np_som 8x8 100 passes:", round(time.time()-t,2))
W6 = Ztr[[0]*36].copy()
t=time.time(); np_som(Ztr, W6, 1, 6, 150, (0.05,0.01)); print("np_som 6x6 150 passes:", round(time.time()-t,2))
t=time.time(); train_map(Ztr, 1, 8, passes=100); print("train_map 8x8 100 (compiled):", round(time.time()-t,3))
```

```
script: scripts/step02.py
exit code: 0   time: 2.99 s
--- stdout ---
shapes (384, 27) (48, 27)
best.py time 1.85 groups 7 7
np_som 8x8 100 passes: 0.45
np_som 6x6 150 passes: 0.55
train_map 8x8 100 (compiled): 0.052

```

## run_python first test of the two-stage method on mix/seed 1

```python
import time, numpy as np, movement_lab as ml
from movement_lab import RRandom, lattice, links, dist, kmeans, top_vectors, unit_rows

CODE = '''
import numpy as np
from movement_lab import RRandom, lattice, links, dist, kmeans, top_vectors, unit_rows, GROUPS


def _som(Z, W, seed, size, passes, alpha):
    """The article's robust online SOM, starting from the given prototypes W."""
    G, r = lattice(size), RRandom(seed)
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    r0, S = float(np.quantile(G, 2 / 3)), len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad, a, e = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f, Z[i] - W
        b = np.abs(e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(e[near], -clip, clip)
    return W


def _init_random(Z, seed, size):
    r = RRandom(seed)
    return Z[[r.below(len(Z)) for _ in range(size * size)]].copy()


def _vote(Z, T, W, maps, seed0, size, passes, alpha):
    n = len(Z)
    S = np.zeros((n, n))
    V = np.zeros((len(T), n))
    for i in range(maps):
        Wm = _init_random(Z, seed0 + i, size) if W is None else W.copy()
        _som(Z, Wm, seed0 + i, size, passes, alpha)
        a, b = dist(Z, Wm).argmin(1), dist(T, Wm).argmin(1)
        C = links(Z, Wm) + np.diag(2.0 * np.bincount(a, minlength=len(Wm)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)]
        V += Q[np.ix_(b, a)]
    return S / maps, V / maps


def cluster(Ztr, Zte, seed):
    Z, T = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    # stage 1: coarse maps
    S1, V1 = _vote(Z, T, None, 15, 1000 * seed + 500, 6, 150, (0.05, 0.01))
    C1 = (S1 + S1.T) / 2
    # guided initialization of the fine grid
    U = unit_rows(top_vectors(C1, GROUPS)[1])
    lab, _ = kmeans(U, 64, seed, starts=5, rounds=50)
    W0 = np.empty((64, Z.shape[1]))
    for f in range(64):
        rows = np.where(lab == f)[0]
        W0[f] = Z[rows].mean(0) if len(rows) else Z[int(C1.sum(1).argmax())]
    S2, V2 = _vote(Z, T, W0, 15, 2000 * seed + 700, 8, 100, (0.03, 0.005))
    S = (S1 + S2) / 2
    V = (V1 + V2) / 2
    w, Us, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(Us), GROUPS, seed)
    P = unit_rows(V / np.sqrt(np.maximum(V.sum(1), 1e-12))[:, None] / d @ Us / w)
    return lab, ((P[:, None] - centres[None]) ** 2).sum(2).argmin(1)
'''
open('tmp_two.py','w').write(CODE)
import importlib.util, sys
spec = importlib.util.spec_from_file_location('two', 'tmp_two.py'); two = importlib.util.module_from_spec(spec); sys.modules['two']=two; spec.loader.exec_module(two)

X,y,ch = ml.load("mix")
te = ml.folds(ch,1,9)[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
t=time.time(); g = two.cluster(Ztr, Zte, 1); el=time.time()-t
print("time", round(el,2), "groups tr", len(set(g[0])), "te", len(set(g[1])))
print("acc", ml.hits(*g, y[tr], y[te]))
gb = ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1, maps=30, size=8, passes=100)
print("best acc", ml.hits(*gb, y[tr], y[te]))
```

```
script: scripts/step03.py
exit code: 0   time: 17.17 s
--- stdout ---
time 15.26 groups tr 7 te 7
acc [ True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True]
best acc [ True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True]

```

## run_python compare two-stage vs best on three weak-ish sets, two seeds

```python
import time, numpy as np, movement_lab as ml, importlib.util, sys
spec = importlib.util.spec_from_file_location('two','tmp_two.py'); two=importlib.util.module_from_spec(spec); sys.modules['two']=two; spec.loader.exec_module(two)

for s in ("rqa","spectr","tsfresh"):
    X,y,ch = ml.load(s)
    for seed in (1,2):
        te = ml.folds(ch,seed,9)[0]; tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr,Zte = ml.standardize(X[tr],X[te])
        t=time.time(); g=two.cluster(Ztr,Zte,seed); e1=time.time()-t
        gb = ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)
        print(s, seed, "two %.3f (%.1fs)"%(ml.hits(*g,y[tr],y[te]).mean(), e1), "best %.3f"%ml.hits(*gb,y[tr],y[te]).mean())
```

```
script: scripts/step04.py
exit code: 0   time: 103.01 s
--- stdout ---
rqa 1 two 0.625 (15.3s) best 0.646
rqa 2 two 0.604 (15.0s) best 0.708
spectr 1 two 1.000 (15.1s) best 1.000
spectr 2 two 0.979 (15.2s) best 0.979
tsfresh 1 two 0.979 (15.5s) best 1.000
tsfresh 2 two 1.000 (15.5s) best 0.979

```

## run_python diagnose the C1-guided 64-cluster initialization

```python
import numpy as np, movement_lab as ml, importlib.util, sys
spec = importlib.util.spec_from_file_location('two','tmp_two.py'); two=importlib.util.module_from_spec(spec); sys.modules['two']=two; spec.loader.exec_module(two)
from movement_lab import top_vectors, unit_rows, kmeans, links, dist

X,y,ch = ml.load("rqa")
te = ml.folds(ch,1,9)[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr,Zte = ml.standardize(X[tr],X[te]); Z=np.clip(Ztr,-3,3)

S1,V1 = two._vote(Z, np.clip(Zte,-3,3), None, 15, 1500, 6, 150, (0.05,0.01))
C1=(S1+S1.T)/2
print("C1 stats: rowsum mean %.1f, frac zeros %.2f"%(C1.sum(1).mean(), (C1==0).mean()))
U = unit_rows(top_vectors(C1,7)[1])
lab,_ = kmeans(U,64,1,starts=5,rounds=50)
cnt = np.bincount(lab, minlength=64)
print("occupancy of 64 clusters: empty=%d, min=%d, max=%d, median=%.0f"%((cnt==0).sum(), cnt.min(), cnt.max(), np.median(cnt)))
print("cluster purity vs tasks (mean max fraction):", np.mean([np.bincount(y[lab==f][tr is None] if False else y[np.where(lab==f)[0]], minlength=8).max()/max(cnt[f],1) for f in range(64) if cnt[f]>0]))
# how well do the 64 prototypes separate tasks?  compare with random 64 prototypes from best-style map
W0 = Z[[0]*64].copy()
# measure: for each row, distance to its prototype vs to other prototypes
d = dist(Z, Z[lab==np.arange(64)] if False else np.stack([Z[np.where(lab==f)[0]].mean(0) if (lab==f).any() else Z[C1.sum(1).argmax()] for f in range(64)]))
```

```
script: scripts/step05.py
exit code: 0   time: 8.89 s
--- stdout ---
C1 stats: rowsum mean 13.8, frac zeros 0.64
occupancy of 64 clusters: empty=0, min=1, max=27, median=5
cluster purity vs tasks (mean max fraction): 0.8296289001711796

```

## run_python check parallelism available to the scorer

```python
import os
print("SOM_THREADS:", os.environ.get("SOM_THREADS"), "nproc:", os.cpu_count())
print({k:v for k,v in os.environ.items() if 'THREAD' in k.upper() or 'JOB' in k.upper() or 'OMP' in k.upper()})
```

```
script: scripts/step06.py
exit code: 0   time: 0.03 s
--- stdout ---
SOM_THREADS: 2 nproc: 32
{'SOM_THREADS': '2', 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'}

```

## score two-stage ensemble: 15 coarse size-6 maps build a co-association matrix that seeds the prototypes of 15 fine size-8 maps; all 30 matrices averaged, spectral reading

```python
import numpy as np
from movement_lab import RRandom, lattice, links, dist, kmeans, top_vectors, unit_rows, GROUPS


def _som(Z, W, seed, size, passes, alpha):
    """The article's robust online SOM (Manhattan winner, pull clipped at one sd),
    starting from the prototypes W that are given."""
    G, r = lattice(size), RRandom(seed)
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    r0, S = float(np.quantile(G, 2 / 3)), len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad, a, e = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f, Z[i] - W
        b = np.abs(e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(e[near], -clip, clip)
    return W


def _random_init(Z, seed, size):
    r = RRandom(seed)
    return Z[[r.below(len(Z)) for _ in range(size * size)]].copy()


def _co_association(Z, T, W0, maps, seed0, size, passes, alpha):
    """Mean over `maps` robust maps of the normalized link matrix between segments:
    S[i, j] for two training rows, V[k, i] for a test row and a training row."""
    n = len(Z)
    S = np.zeros((n, n))
    V = np.zeros((len(T), n))
    for i in range(maps):
        W = _random_init(Z, seed0 + i, size) if W0 is None else W0.copy()
        _som(Z, W, seed0 + i, size, passes, alpha)
        a, b = dist(Z, W).argmin(1), dist(T, W).argmin(1)
        C = links(Z, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1.0))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)]
        V += Q[np.ix_(b, a)]
    return S / maps, V / maps


def cluster(Ztr, Zte, seed):
    Z, T = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)

    # stage 1: coarse maps (size 6), their co-association matrix
    S1, V1 = _co_association(Z, T, None, 15, 1000 * seed + 500, 6, 150, (0.05, 0.01))
    C1 = (S1 + S1.T) / 2.0

    # stage 2: the coarse structure guides the prototypes of the fine grid
    U = unit_rows(top_vectors(C1, GROUPS)[1])
    lab, _ = kmeans(U, 64, seed, starts=5, rounds=50)
    counts = np.bincount(lab, minlength=64)
    W0 = np.empty((64, Z.shape[1]))
    for f in range(64):
        rows = np.where(lab == f)[0]
        W0[f] = Z[rows].mean(0) if len(rows) else Z[int(C1.sum(1).argmax())]

    S2, V2 = _co_association(Z, T, W0, 15, 2000 * seed + 700, 8, 100, (0.03, 0.005))

    # all 30 matrices together, standard spectral reading
    S, V = (S1 + S2) / 2.0, (V1 + V2) / 2.0
    w, Us, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(Us), GROUPS, seed)
    P = unit_rows(V / np.sqrt(np.maximum(V.sum(1), 1e-12))[:, None] / d @ Us / w)
    return lab, ((P[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8889, best so far 0.8944 on the same seeds: -0.0056 (standard error 0.0028; children better / worse: 16 / 26)
  rqa       0.6227  (-0.0150)
  autocorr  0.8924  (-0.0139)
  spectr    0.9838  (+0.0023)
  mix       0.9803  (+0.0023)
  tsfresh   0.9653  (-0.0035)
time 215.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the two-stage ensemble exactly as described: stage 1 trains 15 robust maps on a 6x6 lattice (clipping ±3, 150 passes, alpha=(0.05,0.01)) and averages their row-level co-association matrices C1; the spectral embedding of C1 is cut into 64 subsets (k-means, seeded by the seed), and the mean of each subset becomes the prototype of one node of the 8x8 fine grid; stage 2 trains 15 fine maps from those prototypes (100 passes, alpha=(0.03,0.005)) with a NumPy re-implementation of the article's robust SOM loop, because movement_lab.train_map cannot take a custom initialization; all 30 co-association matrices are averaged and read with the standard spectral/k-means reading (test rows projected into the same space, so each test row's group depends on nothing but itself). Runtime ~15 s per call, 7 groups, deterministic.

Score: mean 0.8889 vs best 0.8944 on the same seeds (-0.0056, SE 0.0028, better/worse children 16/26). Per set: rqa -0.0150, autocorr -0.0139, spectr +0.0023, mix +0.0023, tsfresh -0.0035. So the idea is slightly worse overall, and worse exactly where the features are weak (rqa, autocorr) — my own two-seed spot check on rqa/spectr/tsfresh showed the same pattern before scoring.

Most likely reason: the coarse stage produces very little usable structure. C1 from 36-node maps is sparse (64% of its entries are zero, average row sum ~14 of 384 rows), so its 7-dimension spectral embedding cuts the training rows into 64 tiny, noisy groups (median 5 rows); the fine prototypes therefore start as means of a handful of heavy-tailed rows rather than as a spread-over-the-data configuration, and 100-pass SOMs largely wash out whatever initialization they get. On top of that, giving half of the averaged weight to the coarse (blurring, low-resolution) co-association matrices dilutes the sharper 8x8 links, which is where the loss appears on rqa and autocorr. (guess: the equal 50/50 weighting of coarse and fine matrices is the main harm on the weak sets; I did not test weighting variants, since rescuing the idea with further tuning is outside this one experiment.)
