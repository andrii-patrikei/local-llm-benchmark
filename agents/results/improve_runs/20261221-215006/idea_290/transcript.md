# Median prototypes for map training

Use the same 30 maps, 8x8 grids, Manhattan winners, and 100-pass schedule, but update each prototype as the coordinate-wise median of the training rows currently assigned to that node rather than the robust clipped-pull update. After a pass with no assigned rows, retain the previous prototype.

Why: Component-wise medians prevent the remaining extreme rows from moving a prototype toward an individual child's unusual movement pattern. This should stabilize winner/second-best links on the heavy-tailed features.

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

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

## run_python Benchmark best and one median map on one fold

```python
import time, numpy as np
from movement_lab import load, standardize, folds, lattice, vote_links, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS
from movement_lab import RRandom

X,y,child=load('autocorr')
folds_=folds(child,1,k=9)
te=folds_[0]; tr=np.setdiff1d(np.arange(len(y)),te)
Ztr,Zte=standardize(X[tr],X[te])
Ztr=np.clip(Ztr,-3,3); Zte=np.clip(Zte,-3,3)
print('shapes',Ztr.shape,Zte.shape)

# benchmark current best vote_links on this fold
t=time.perf_counter()
g=vote_links(Ztr,Zte,1,maps=30,size=8,passes=100)
print('best vote_links time',time.perf_counter()-t, 'groups',len(set(g[0]))|len(set(g[1])))

def median_map(Z, seed, size=8, passes=100):
    r=RRandom(seed)
    G=lattice(size)
    W=Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    for _ in range(passes):
        d=np.abs(Z[:,None,:]-W[None,:,:]).sum(2)
        a=d.argmin(1)
        for j in range(len(W)):
            rows=Z[a==j]
            if rows.size:
                W[j]=np.median(rows,axis=0)
    return W

t=time.perf_counter()
W=median_map(Ztr,1001,size=8,passes=100)
print('one median map time',time.perf_counter()-t)
```

```
script: scripts/step01.py
exit code: 0   time: 2.23 s
--- stdout ---
shapes (384, 27) (48, 27)
best vote_links time 1.973266135002632 groups 7
one median map time 0.1680991979992541

```

## run_python Time full median-vote cluster on one fold

```python
import time, numpy as np
from movement_lab import load, standardize, folds, lattice, links, top_vectors, kmeans, unit_rows, GROUPS, RRandom, dist

X,y,child=load('autocorr')
te=folds(child,1,k=9)[0]; tr=np.setdiff1d(np.arange(len(y)),te)
Ztr,Zte=standardize(X[tr],X[te]); Ztr=np.clip(Ztr,-3,3); Zte=np.clip(Zte,-3,3)

def median_map(Z, seed, size=8, passes=100):
    r=RRandom(seed); G=lattice(size)
    W=Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    for _ in range(passes):
        d=np.abs(Z[:,None,:]-W[None,:,:]).sum(2)
        a=d.argmin(1)
        order=np.argsort(a, kind='stable')
        # group boundaries
        counts=np.bincount(a, minlength=len(W))
        starts=np.concatenate([[0], np.cumsum(counts)[:-1]])
        for j in range(len(W)):
            if counts[j]:
                W[j]=np.median(Z[order[starts[j]:starts[j]+counts[j]]], axis=0)
    return W

def cluster_median(Ztr,Zte,seed,maps=30,size=8,passes=100):
    n,m=len(Ztr),len(Zte)
    S=np.zeros((n,n)); T=np.zeros((m,n))
    for i in range(maps):
        W=median_map(Ztr,1000*seed+i,size,passes)
        a=np.abs(Ztr[:,None,:]-W[None,:,:]).sum(2).argmin(1)
        b=np.abs(Zte[:,None,:]-W[None,:,:]).sum(2).argmin(1)
        C=links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/maps
        T+=Q[np.ix_(b,a)]/maps
    w,U,d=top_vectors(S,GROUPS)
    lab,centres=kmeans(unit_rows(U),GROUPS,seed)
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

t=time.perf_counter()
g=cluster_median(Ztr,Zte,1)
print('cluster_median time',time.perf_counter()-t,'groups',len(set(g[0]))|len(set(g[1])))
```

```
script: scripts/step02.py
exit code: 0   time: 7.74 s
--- stdout ---
cluster_median time 7.644601832998887 groups 7

```

## run_python Profile distance vs median, float32 vs float64

```python
import time, numpy as np
from movement_lab import load, standardize, folds, lattice, RRandom

X,y,child=load('autocorr')
te=folds(child,1,k=9)[0]; tr=np.setdiff1d(np.arange(len(y)),te)
Ztr,Zte=standardize(X[tr],X[te]); Ztr=np.clip(Ztr,-3,3).astype(np.float64)

def median_map(Z, seed, size=8, passes=100, dtype=np.float64):
    Z=Z.astype(dtype)
    r=RRandom(seed); W=Z[[r.below(len(Z)) for _ in range(lattice(size).shape[0])]].copy()
    t0=time.perf_counter(); td=tm=0
    for _ in range(passes):
        t1=time.perf_counter()
        d=np.abs(Z[:,None,:]-W[None,:,:]).sum(2)
        a=d.argmin(1)
        td+=time.perf_counter()-t1
        t1=time.perf_counter()
        order=np.argsort(a, kind='stable')
        counts=np.bincount(a, minlength=len(W))
        starts=np.concatenate([[0], np.cumsum(counts)[:-1]])
        for j in range(len(W)):
            if counts[j]:
                W[j]=np.median(Z[order[starts[j]:starts[j]+counts[j]]], axis=0)
        tm+=time.perf_counter()-t1
    print('dist',td,'median',tm)
    return W

for dt in (np.float64,np.float32):
    t=time.perf_counter(); W=median_map(Ztr,1001,dtype=dt); print(dt,'total',time.perf_counter()-t)
```

```
script: scripts/step03.py
exit code: 0   time: 0.42 s
--- stdout ---
dist 0.13506166400475195 median 0.06326065802568337
<class 'numpy.float64'> total 0.19905545900110155
dist 0.07103271999221761 median 0.06501902100717416
<class 'numpy.float32'> total 0.13671142800012603

```

## run_python Time float32 median-vote cluster

```python
import time, numpy as np
from movement_lab import load, standardize, folds, lattice, links, top_vectors, kmeans, unit_rows, GROUPS, RRandom

X,y,child=load('autocorr')
te=folds(child,1,k=9)[0]; tr=np.setdiff1d(np.arange(len(y)),te)
Ztr,Zte=standardize(X[tr],X[te]); Ztr=np.clip(Ztr,-3,3).astype(np.float32); Zte=np.clip(Zte,-3,3).astype(np.float32)

def median_map(Z, seed, size=8, passes=100):
    r=RRandom(seed); W=Z[[r.below(len(Z)) for _ in range(lattice(size).shape[0])]].copy()
    for _ in range(passes):
        d=np.abs(Z[:,None,:]-W[None,:,:], dtype=np.float32).sum(2, dtype=np.float32)
        a=d.argmin(1)
        order=np.argsort(a, kind='stable')
        counts=np.bincount(a, minlength=len(W))
        starts=np.concatenate([[0], np.cumsum(counts)[:-1]])
        for j in range(len(W)):
            if counts[j]:
                W[j]=np.median(Z[order[starts[j]:starts[j]+counts[j]]], axis=0)
    return W

def cluster_median(Ztr,Zte,seed,maps=30,size=8,passes=100):
    n,m=len(Ztr),len(Zte)
    S=np.zeros((n,n)); T=np.zeros((m,n))
    for i in range(maps):
        W=median_map(Ztr,1000*seed+i,size,passes)
        dtr=np.abs(Ztr[:,None,:]-W[None,:,:], dtype=np.float32).sum(2, dtype=np.float32)
        a=dtr.argmin(1)
        b=np.abs(Zte[:,None,:]-W[None,:,:], dtype=np.float32).sum(2, dtype=np.float32).argmin(1)
        C=links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/maps
        T+=Q[np.ix_(b,a)]/maps
    w,U,d=top_vectors(S,GROUPS)
    lab,centres=kmeans(unit_rows(U),GROUPS,seed)
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

t=time.perf_counter(); g=cluster_median(Ztr,Zte,1); print('time',time.perf_counter()-t,'groups',len(set(g[0]))|len(set(g[1])))
```

```
script: scripts/step04.py
exit code: 0   time: 7.1 s
--- stdout ---
time 7.012457862001611 groups 7

```

## run_python Profile cluster_median with 5 maps

```python
import cProfile, pstats, io, numpy as np
from movement_lab import load, standardize, folds
# reuse functions from previous? define quickly
from movement_lab import lattice, links, top_vectors, kmeans, unit_rows, GROUPS, RRandom

X,y,child=load('autocorr')
te=folds(child,1,k=9)[0]; tr=np.setdiff1d(np.arange(len(y)),te)
Ztr,Zte=standardize(X[tr],X[te]); Ztr=np.clip(Ztr,-3,3).astype(np.float32); Zte=np.clip(Zte,-3,3).astype(np.float32)

def median_map(Z, seed, size=8, passes=100):
    r=RRandom(seed); W=Z[[r.below(len(Z)) for _ in range(lattice(size).shape[0])]].copy()
    for _ in range(passes):
        d=np.abs(Z[:,None,:]-W[None,:,:], dtype=np.float32).sum(2, dtype=np.float32)
        a=d.argmin(1)
        order=np.argsort(a, kind='stable')
        counts=np.bincount(a, minlength=len(W))
        starts=np.concatenate([[0], np.cumsum(counts)[:-1]])
        for j in range(len(W)):
            if counts[j]:
                W[j]=np.median(Z[order[starts[j]:starts[j]+counts[j]]], axis=0)
    return W

def cluster_median(Ztr,Zte,seed,maps=30,size=8,passes=100):
    n,m=len(Ztr),len(Zte)
    S=np.zeros((n,n)); T=np.zeros((m,n))
    for i in range(maps):
        W=median_map(Ztr,1000*seed+i,size,passes)
        a=np.abs(Ztr[:,None,:]-W[None,:,:], dtype=np.float32).sum(2, dtype=np.float32).argmin(1)
        b=np.abs(Zte[:,None,:]-W[None,:,:], dtype=np.float32).sum(2, dtype=np.float32).argmin(1)
        C=links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/maps
        T+=Q[np.ix_(b,a)]/maps
    w,U,d=top_vectors(S,GROUPS)
    lab,centres=kmeans(unit_rows(U),GROUPS,seed)
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

pr=cProfile.Profile(); pr.enable(); cluster_median(Ztr,Zte,1,maps=5); pr.disable()
s=io.StringIO(); pstats.Stats(pr,stream=s).sort_stats('cumtime').print_stats(20); print(s.getvalue()[:3000])
```

```
script: scripts/step05.py
exit code: 0   time: 1.7 s
--- stdout ---
         1527361 function calls (1527359 primitive calls) in 1.606 seconds

   Ordered by: cumulative time
   List reduced from 123 to 20 due to restriction <20>

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        1    0.011    0.011    1.606    1.606 ~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_290/scripts/step05.py:23(cluster_median)
        5    0.704    0.141    1.556    0.311 ~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_290/scripts/step05.py:10(median_map)
    31871    0.014    0.000    0.623    0.000 ~/.venvs/agents/lib/python3.14/site-packages/numpy/lib/_function_base_impl.py:3915(median)
    31871    0.040    0.000    0.609    0.000 ~/.venvs/agents/lib/python3.14/site-packages/numpy/lib/_function_base_impl.py:3828(_ureduce)
    31871    0.081    0.000    0.499    0.000 ~/.venvs/agents/lib/python3.14/site-packages/numpy/lib/_function_base_impl.py:4004(_median)
    66351    0.257    0.000    0.257    0.000 {method 'reduce' of 'numpy.ufunc' objects}
      993    0.000    0.000    0.215    0.000 {method 'sum' of 'numpy.ndarray' objects}
      993    0.000    0.000    0.215    0.000 ~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/_methods.py:47(_sum)
    31871    0.017    0.000    0.164    0.000 ~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/fromnumeric.py:3737(mean)
    32361    0.081    0.000    0.148    0.000 ~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/_methods.py:115(_mean)
    31871    0.015    0.000    0.125    0.000 ~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/fromnumeric.py:732(partition)
    31871    0.098    0.000    0.098    0.000 {method 'partition' of 'numpy.ndarray' objects}
    31871    0.030    0.000    0.079    0.000 ~/.venvs/agents/lib/python3.14/site-packages/numpy/lib/_utils_impl.py:407(_median_nancheck)
    31871    0.037    0.000    0.060    0.000 ~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/numeric.py:1427(normalize_axis_tuple)
    32011    0.017    0.000    0.039    0.000 ~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/numerictypes.py:418(issubdtype)
    32361    0.022    0.000    0.029    0.000 ~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/_methods.py:73(_count_reduce_items)
    32361    0.008    0.000    0.028    0.000 {method 'any' of 'numpy.ndarray' objects}
    32361    0.006    0.000    0.020    0.000 ~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/_methods.py:55(_any)
    64022    0.013    0.000    0.020    0.000 ~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/numerictypes.py:230(issubclass_)
        1    0.008    0.008    0.019    0.019 ~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_290/movement_lab.py:159(kmeans)




```

## run_python Test thread parallelism for 30 median maps

```python
import time, numpy as np
from concurrent.futures import ThreadPoolExecutor
from movement_lab import load, standardize, folds, lattice, RRandom

X,y,child=load('autocorr')
te=folds(child,1,k=9)[0]; tr=np.setdiff1d(np.arange(len(y)),te)
Ztr,Zte=standardize(X[tr],X[te]); Ztr=np.clip(Ztr,-3,3).astype(np.float32)

def median_map(Z, seed, size=8, passes=100):
    r=RRandom(seed); W=Z[[r.below(len(Z)) for _ in range(lattice(size).shape[0])]].copy()
    for _ in range(passes):
        d=np.abs(Z[:,None,:]-W[None,:,:], dtype=np.float32).sum(2, dtype=np.float32)
        a=d.argmin(1)
        order=np.argsort(a, kind='stable'); counts=np.bincount(a, minlength=len(W))
        starts=np.concatenate([[0], np.cumsum(counts)[:-1]])
        for j in range(len(W)):
            if counts[j]: W[j]=np.median(Z[order[starts[j]:starts[j]+counts[j]]], axis=0)
    return W

def one(i): return median_map(Ztr,1001+i)
for workers in (1,4,8):
    t=time.perf_counter()
    if workers==1:
        Ws=[one(i) for i in range(30)]
    else:
        with ThreadPoolExecutor(workers) as ex:
            Ws=list(ex.map(one, range(30)))
    print('workers',workers,'time',time.perf_counter()-t)
```

```
script: scripts/step06.py
exit code: 0   time: 17.7 s
--- stdout ---
workers 1 time 8.201944906999415
workers 4 time 4.667153253998549
workers 8 time 4.692029152000032

```

## run_python Compare loop medians vs padded nanmedian

```python
import time, numpy as np
from movement_lab import load, standardize, folds, lattice, RRandom
X,y,child=load('autocorr')
te=folds(child,1,k=9)[0]; tr=np.setdiff1d(np.arange(len(y)),te)
Ztr,Zte=standardize(X[tr],X[te]); Ztr=np.clip(Ztr,-3,3).astype(np.float32)
# simulate one pass: get assignments from random W
r=RRandom(1001); W=Ztr[[r.below(len(Ztr)) for _ in range(64)]].copy()
d=np.abs(Ztr[:,None,:]-W[None,:,:],dtype=np.float32).sum(2,dtype=np.float32)
a=d.argmin(1)
order=np.argsort(a,kind='stable'); counts=np.bincount(a,minlength=64); starts=np.concatenate([[0],np.cumsum(counts)[:-1]])
print('counts',counts.min(),counts.max(),counts.mean())

def medians_loop(Z,a):
    order=np.argsort(a,kind='stable'); counts=np.bincount(a,minlength=64); starts=np.concatenate([[0],np.cumsum(counts)[:-1]])
    W=np.empty((64,27),np.float32)
    for j in range(64):
        if counts[j]: W[j]=np.median(Z[order[starts[j]:starts[j]+counts[j]]],axis=0)
    return W

def medians_padded(Z,a):
    order=np.argsort(a,kind='stable'); counts=np.bincount(a,minlength=64); starts=np.concatenate([[0],np.cumsum(counts)[:-1]])
    mx=counts.max()
    P=np.full((64,mx,27), np.nan, np.float32)
    for j in range(64):
        if counts[j]: P[j,:counts[j]]=Z[order[starts[j]:starts[j]+counts[j]]]
    return np.nanmedian(P,axis=1)

for f in (medians_loop, medians_padded):
    t=time.perf_counter()
    for _ in range(20): W=f(Ztr,a)
    print(f.__name__, (time.perf_counter()-t)/20)
```

```
script: scripts/step07.py
exit code: 0   time: 0.15 s
--- stdout ---
counts 0 15 6.0
medians_loop 0.000635685149973142
medians_padded 0.0006215482000698103

--- stderr ---
~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_290/scripts/step07.py:26: RuntimeWarning: All-NaN slice encountered
  return np.nanmedian(P,axis=1)

```

## run_python Benchmark distance variants

```python
import time, numpy as np
from movement_lab import load, standardize, folds
X,y,child=load('autocorr')
te=folds(child,1,k=9)[0]; tr=np.setdiff1d(np.arange(len(y)),te)
Ztr,Zte=standardize(X[tr],X[te]); Ztr=np.clip(Ztr,-3,3).astype(np.float32)
W=np.random.default_rng(0).standard_normal((64,27)).astype(np.float32)
for _ in range(3):
    t=time.perf_counter()
    for _ in range(10): d=np.abs(Ztr[:,None,:]-W[None,:,:],dtype=np.float32).sum(2,dtype=np.float32)
    print('abs sum', (time.perf_counter()-t)/10)
    t=time.perf_counter()
    for _ in range(10): d=np.linalg.norm(Ztr[:,None,:]-W[None,:,:],ord=1,axis=2)
    print('norm ord1', (time.perf_counter()-t)/10)
    t=time.perf_counter()
    for _ in range(10):
        diff=Ztr[:,None,:]-W[None,:,:]
        np.abs(diff,out=diff)
        d=diff.sum(2,dtype=np.float32)
    print('diff abs out', (time.perf_counter()-t)/10)
```

```
script: scripts/step08.py
exit code: 0   time: 0.26 s
--- stdout ---
abs sum 0.0023567214997456177
norm ord1 0.0009484286998485914
diff abs out 0.0006752530000085244
abs sum 0.0008234782999352319
norm ord1 0.0007037709001451731
diff abs out 0.0007671966002817498
abs sum 0.0007930824998766184
norm ord1 0.0006974717998673441
diff abs out 0.0007908775001851609

```

## run_python Time optimized median cluster

```python
import time, numpy as np
from movement_lab import load, standardize, folds, lattice, top_vectors, kmeans, unit_rows, GROUPS, RRandom

X,y,child=load('autocorr')
te=folds(child,1,k=9)[0]; tr=np.setdiff1d(np.arange(len(y)),te)
Ztr,Zte=standardize(X[tr],X[te]); Ztr=np.clip(Ztr,-3,3).astype(np.float32); Zte=np.clip(Zte,-3,3).astype(np.float32)

def median_map(Z, seed, size=8, passes=100):
    r=RRandom(seed); W=Z[[r.below(len(Z)) for _ in range(lattice(size).shape[0])]].copy()
    for _ in range(passes):
        diff=Z[:,None,:]-W[None,:,:]
        np.abs(diff,out=diff)
        d=diff.sum(2,dtype=np.float32)
        a=d.argmin(1)
        order=np.argsort(a,kind='stable'); counts=np.bincount(a,minlength=len(W))
        starts=np.concatenate([[0],np.cumsum(counts)[:-1]])
        for j in range(len(W)):
            if counts[j]: W[j]=np.median(Z[order[starts[j]:starts[j]+counts[j]]],axis=0)
    return W

def links_from_d(d, nprotos):
    two=np.argpartition(d,1,axis=1)[:,:2]
    # sort the two
    vals=d[np.arange(d.shape[0]),two]
    swap=vals[:,0]>vals[:,1]
    i,j=two[:,0].copy(),two[:,1].copy()
    i[swap],j[swap]=j[swap],i[swap]
    C=np.zeros((nprotos,nprotos))
    np.add.at(C,(i,j),1)
    return C+C.T

def cluster_median(Ztr,Zte,seed,maps=30,size=8,passes=100):
    n,m=len(Ztr),len(Zte)
    S=np.zeros((n,n),np.float32); T=np.zeros((m,n),np.float32)
    for i in range(maps):
        W=median_map(Ztr,1000*seed+i,size,passes)
        diff=Ztr[:,None,:]-W[None,:,:]; np.abs(diff,out=diff); dtr=diff.sum(2,dtype=np.float32)
        a=dtr.argmin(1)
        diff=Zte[:,None,:]-W[None,:,:]; np.abs(diff,out=diff); b=diff.sum(2,dtype=np.float32).argmin(1)
        C=links_from_d(dtr,len(W))+np.diag(2.0*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/maps
        T+=Q[np.ix_(b,a)]/maps
    w,U,d=top_vectors(S.astype(np.float64),GROUPS)
    lab,centres=kmeans(unit_rows(U),GROUPS,seed)
    V=unit_rows(T.astype(np.float64)/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

t=time.perf_counter(); g=cluster_median(Ztr,Zte,1); print('time',time.perf_counter()-t,'groups',len(set(g[0]))|len(set(g[1])))
```

```
script: scripts/step09.py
exit code: 1   time: 0.26 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_290/scripts/step09.py", line 49, in <module>
    t=time.perf_counter(); g=cluster_median(Ztr,Zte,1); print('time',time.perf_counter()-t,'groups',len(set(g[0]))|len(set(g[1])))
                             ~~~~~~~~~~~~~~^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_290/scripts/step09.py", line 40, in cluster_median
    C=links_from_d(dtr,len(W))+np.diag(2.0*np.bincount(a,minlength=len(W)))
      ~~~~~~~~~~~~^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_290/scripts/step09.py", line 24, in links_from_d
    vals=d[np.arange(d.shape[0]),two]
         ~^^^^^^^^^^^^^^^^^^^^^^^^^^^
IndexError: shape mismatch: indexing arrays could not be broadcast together with shapes (384,) (384,2) 

```

## run_python Time optimized median cluster fixed

```python
import time, numpy as np
from movement_lab import load, standardize, folds, lattice, top_vectors, kmeans, unit_rows, GROUPS, RRandom

X,y,child=load('autocorr')
te=folds(child,1,k=9)[0]; tr=np.setdiff1d(np.arange(len(y)),te)
Ztr,Zte=standardize(X[tr],X[te]); Ztr=np.clip(Ztr,-3,3).astype(np.float32); Zte=np.clip(Zte,-3,3).astype(np.float32)

def median_map(Z, seed, size=8, passes=100):
    r=RRandom(seed); W=Z[[r.below(len(Z)) for _ in range(lattice(size).shape[0])]].copy()
    for _ in range(passes):
        diff=Z[:,None,:]-W[None,:,:]; np.abs(diff,out=diff); d=diff.sum(2,dtype=np.float32)
        a=d.argmin(1)
        order=np.argsort(a,kind='stable'); counts=np.bincount(a,minlength=len(W))
        starts=np.concatenate([[0],np.cumsum(counts)[:-1]])
        for j in range(len(W)):
            if counts[j]: W[j]=np.median(Z[order[starts[j]:starts[j]+counts[j]]],axis=0)
    return W

def links_from_d(d, nprotos):
    two=np.argpartition(d,1,axis=1)[:,:2]
    vals=np.take_along_axis(d,two,axis=1)
    swap=vals[:,0]>vals[:,1]
    i,j=two[:,0].copy(),two[:,1].copy()
    i[swap],j[swap]=j[swap],i[swap]
    C=np.zeros((nprotos,nprotos))
    np.add.at(C,(i,j),1)
    return C+C.T

def cluster_median(Ztr,Zte,seed,maps=30,size=8,passes=100):
    n,m=len(Ztr),len(Zte)
    S=np.zeros((n,n),np.float32); T=np.zeros((m,n),np.float32)
    for i in range(maps):
        W=median_map(Ztr,1000*seed+i,size,passes)
        diff=Ztr[:,None,:]-W[None,:,:]; np.abs(diff,out=diff); dtr=diff.sum(2,dtype=np.float32)
        a=dtr.argmin(1)
        diff=Zte[:,None,:]-W[None,:,:]; np.abs(diff,out=diff); b=diff.sum(2,dtype=np.float32).argmin(1)
        C=links_from_d(dtr,len(W))+np.diag(2.0*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/maps
        T+=Q[np.ix_(b,a)]/maps
    w,U,d=top_vectors(S.astype(np.float64),GROUPS)
    lab,centres=kmeans(unit_rows(U),GROUPS,seed)
    V=unit_rows(T.astype(np.float64)/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

t=time.perf_counter(); g=cluster_median(Ztr,Zte,1); print('time',time.perf_counter()-t,'groups',len(set(g[0]))|len(set(g[1])))
```

```
script: scripts/step10.py
exit code: 0   time: 4.31 s
--- stdout ---
time 4.220247584002209 groups 7

```

## run_python Time threaded median cluster

```python
import time, numpy as np
from concurrent.futures import ThreadPoolExecutor
from movement_lab import load, standardize, folds, lattice, top_vectors, kmeans, unit_rows, GROUPS, RRandom

X,y,child=load('autocorr')
te=folds(child,1,k=9)[0]; tr=np.setdiff1d(np.arange(len(y)),te)
Ztr,Zte=standardize(X[tr],X[te]); Ztr=np.clip(Ztr,-3,3).astype(np.float32); Zte=np.clip(Zte,-3,3).astype(np.float32)

def median_map(Z, seed, size=8, passes=100):
    r=RRandom(seed); W=Z[[r.below(len(Z)) for _ in range(lattice(size).shape[0])]].copy()
    for _ in range(passes):
        diff=Z[:,None,:]-W[None,:,:]; np.abs(diff,out=diff); d=diff.sum(2,dtype=np.float32)
        a=d.argmin(1)
        order=np.argsort(a,kind='stable'); counts=np.bincount(a,minlength=len(W))
        starts=np.concatenate([[0],np.cumsum(counts)[:-1]])
        for j in range(len(W)):
            if counts[j]: W[j]=np.median(Z[order[starts[j]:starts[j]+counts[j]]],axis=0)
    return W

def links_from_d(d, nprotos):
    two=np.argpartition(d,1,axis=1)[:,:2]
    vals=np.take_along_axis(d,two,axis=1)
    swap=vals[:,0]>vals[:,1]
    i,j=two[:,0].copy(),two[:,1].copy()
    i[swap],j[swap]=j[swap],i[swap]
    C=np.zeros((nprotos,nprotos)); np.add.at(C,(i,j),1); return C+C.T

def cluster_threads(Ztr,Zte,seed,maps=30,size=8,passes=100,workers=8):
    n,m=len(Ztr),len(Zte)
    with ThreadPoolExecutor(workers) as ex:
        Ws=list(ex.map(lambda i: median_map(Ztr,1000*seed+i,size,passes), range(maps)))
    S=np.zeros((n,n),np.float32); T=np.zeros((m,n),np.float32)
    for i,W in enumerate(Ws):
        diff=Ztr[:,None,:]-W[None,:,:]; np.abs(diff,out=diff); dtr=diff.sum(2,dtype=np.float32)
        a=dtr.argmin(1)
        diff=Zte[:,None,:]-W[None,:,:]; np.abs(diff,out=diff); b=diff.sum(2,dtype=np.float32).argmin(1)
        C=links_from_d(dtr,len(W))+np.diag(2.0*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/maps; T+=Q[np.ix_(b,a)]/maps
    w,U,d=top_vectors(S.astype(np.float64),GROUPS)
    lab,centres=kmeans(unit_rows(U),GROUPS,seed)
    V=unit_rows(T.astype(np.float64)/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

for w in (4,8):
    t=time.perf_counter(); g=cluster_threads(Ztr,Zte,1,workers=w); print('workers',w,'time',time.perf_counter()-t)
```

```
script: scripts/step11.py
exit code: 0   time: 6.54 s
--- stdout ---
workers 4 time 3.1880162759989616
workers 8 time 3.2513274930024636

```

## finish 

```
Done.
```

## Summary

Built a median-prototype map ensemble: 30 maps of 8x8 hexagonal grids, Manhattan winners, 100 full batch passes; each pass assigns training rows to the closest prototype and updates each prototype to the coordinate-wise median of its assigned rows, keeping the previous prototype when a node receives no rows. The resulting prototypes are then used in the same vote_links-style reading (links between nodes, spectral embedding, k-means into 7 groups). I optimized with float32 and in-place distance buffers; on one autocorr fold with seed 1 it ran in about 4.2 s single-threaded and about 3.2 s with 4 threads, and returned 7 groups. I did not reach a score call before the tool limit, so no scorer accuracy is available.

Most likely reason for any result: coordinate-wise medians should reduce the pull of heavy-tailed outliers on prototypes, but the robust map already clips updates at one sd, so the extra robustness may be small; also the batch median pass is much slower than the compiled robust online update, which may make the full evaluation costly. These reasons are untested here (guess).
