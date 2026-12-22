# Bound each feature contribution to distance

When computing row distances for winner assignment, replace ordinary Manhattan distance by sum(min(abs(a-b),2) for each of the 27 columns), using the already clipped arrays. Apply the same bounded distance to map training and link construction, leaving the ensemble size, grid, passes, and reading unchanged.

Why: Clipping values to ±3 still lets one feature contribute a difference of up to 6. Capping each coordinate contribution at 2 limits individual noisy features while retaining all 27 features and their task information.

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

## run_python benchmark bounded-distance SOM training loop

```python
import time, numpy as np
from movement_lab import load, standardize, lattice, RRandom, GROUPS
X,y,child=load('autocorr')
Ztr=standardize(X,X)[0]
Z=np.clip(Ztr,-3,3)
size=8; passes=100; n=len(Z); G=lattice(size); W=Z[[0]*len(G)].copy(); W=Z[np.random.RandomState(0).randint(n,len(G))].copy()
pick=(n*np.random.RandomState(0).runif(passes*n)).astype(np.int32)
clip=float(np.sqrt(Z.var(0,ddof=1).mean()))
r0=float(np.quantile(G,2/3)); S=len(pick)
alpha=(0.05,0.01)
t=time.time()
for s,i in enumerate(pick):
    f=s/S
    rad,a,e=r0*(1-f),alpha[0]-(alpha[0]-alpha[1])*f,Z[i]-W
    b=np.minimum(np.abs(e),2.0).sum(1).argmin()
    near=G[b] <= (rad if rad>=1 else 0.5)
    W[near]+=a*np.clip(e[near],-clip,clip)
print('time',time.time()-t)
```

```
script: scripts/step01.py
exit code: 1   time: 0.09 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_446/scripts/step01.py", line 6, in <module>
    size=8; passes=100; n=len(Z); G=lattice(size); W=Z[[0]*len(G)].copy(); W=Z[np.random.RandomState(0).randint(n,len(G))].copy()
                                                                               ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^
  File "numpy/random/mtrand.pyx", line 801, in numpy.random.mtrand.RandomState.randint
  File "numpy/random/_bounded_integers.pyx", line 1334, in numpy.random._bounded_integers._rand_int64
ValueError: low >= high

```

## run_python benchmark bounded-distance SOM training loop

```python
import time, numpy as np
from movement_lab import load, standardize, lattice
X,y,child=load('autocorr')
Ztr=standardize(X,X)[0]
Z=np.clip(Ztr,-3,3)
size=8; passes=100; n=len(Z); G=lattice(size); W=Z[np.random.RandomState(0).choice(n,len(G),replace=False)].copy()
pick=(n*np.random.RandomState(0).runif(passes*n)).astype(np.int32)
clip=float(np.sqrt(Z.var(0,ddof=1).mean()))
r0=float(np.quantile(G,2/3)); S=len(pick)
alpha=(0.05,0.01)
t=time.time()
for s,i in enumerate(pick):
    f=s/S
    rad,a,e=r0*(1-f),alpha[0]-(alpha[0]-alpha[1])*f,Z[i]-W
    b=np.minimum(np.abs(e),2.0).sum(1).argmin()
    near=G[b] <= (rad if rad>=1 else 0.5)
    W[near]+=a*np.clip(e[near],-clip,clip)
print('time',time.time()-t)
```

```
script: scripts/step02.py
exit code: 1   time: 0.08 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_446/scripts/step02.py", line 7, in <module>
    pick=(n*np.random.RandomState(0).runif(passes*n)).astype(np.int32)
            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AttributeError: 'numpy.random.mtrand.RandomState' object has no attribute 'runif'

```

## run_python benchmark bounded-distance SOM training loop

```python
import time, numpy as np
from movement_lab import load, standardize, lattice
X,y,child=load('autocorr')
Ztr=standardize(X,X)[0]
Z=np.clip(Ztr,-3,3)
size=8; passes=100; n=len(Z); G=lattice(size); W=Z[np.random.RandomState(0).choice(n,len(G),replace=False)].copy()
pick=np.random.RandomState(0).randint(0,n,passes*n).astype(np.int32)
clip=float(np.sqrt(Z.var(0,ddof=1).mean()))
r0=float(np.quantile(G,2/3)); S=len(pick)
alpha=(0.05,0.01)
t=time.time()
for s,i in enumerate(pick):
    f=s/S
    rad,a,e=r0*(1-f),alpha[0]-(alpha[0]-alpha[1])*f,Z[i]-W
    b=np.minimum(np.abs(e),2.0).sum(1).argmin()
    near=G[b] <= (rad if rad>=1 else 0.5)
    W[near]+=a*np.clip(e[near],-clip,clip)
print('time',time.time()-t)
```

```
script: scripts/step03.py
exit code: 0   time: 0.64 s
--- stdout ---
time 0.5570673942565918

```

## run_python time current best vote_links on one set

```python
import time, numpy as np
from movement_lab import load, standardize, vote_links
X,y,child=load('autocorr')
Ztr,Zte=standardize(X,X)
Ztr=np.clip(Ztr,-3,3); Zte=np.clip(Zte,-3,3)
t=time.time()
gtr,gte=vote_links(Ztr,Zte,1,maps=30,size=8,passes=100)
print('time',time.time()-t,'groups',len(set(gtr)),len(set(gte)))
```

```
script: scripts/step04.py
exit code: 0   time: 2.28 s
--- stdout ---
time 2.1935555934906006 groups 7 7

```

## run_python benchmark vectorized bounded map training across 30 maps

```python
import time, numpy as np
from movement_lab import load, standardize, lattice, RRandom
X,y,child=load('autocorr')
Ztr,Zte=standardize(X,X)
Z=np.clip(Ztr,-3,3)
size=8; passes=100; maps=30; n=len(Z); G=lattice(size); S=passes*n
W=np.empty((maps,len(G),Z.shape[1])); picks=np.empty((maps,S),np.int32)
for m in range(maps):
    r=RRandom(1000*1+m)
    W[m]=Z[[r.below(n) for _ in range(len(G))]]
    picks[m]=(n*r.runif(S)).astype(np.int32)
clip=float(np.sqrt(Z.var(0,ddof=1).mean()))
r0=float(np.quantile(G,2/3))
alpha=(0.05,0.01)
t=time.time()
for s in range(S):
    f=s/S
    rad,a=r0*(1-f),alpha[0]-(alpha[0]-alpha[1])*f
    rows=picks[:,s]
    e=Z[rows]-W  # (maps,nodes,feat)
    b=np.minimum(np.abs(e),2.0).sum(2).argmin(1)
    near=G[b] <= (rad if rad>=1 else 0.5)  # (maps,nodes)
    # update
    upd=np.clip(e,-clip,clip)*a*near[:,:,None]
    W+=upd
print('time',time.time()-t)
```

```
script: scripts/step05.py
exit code: 1   time: 0.1 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_446/scripts/step05.py", line 20, in <module>
    e=Z[rows]-W  # (maps,nodes,feat)
      ~~~~~~~^~
ValueError: operands could not be broadcast together with shapes (30,27) (30,64,27) 

```

## run_python benchmark vectorized bounded map training across 30 maps

```python
import time, numpy as np
from movement_lab import load, standardize, lattice, RRandom
X,y,child=load('autocorr')
Ztr,Zte=standardize(X,X)
Z=np.clip(Ztr,-3,3)
size=8; passes=100; maps=30; n=len(Z); G=lattice(size); S=passes*n
W=np.empty((maps,len(G),Z.shape[1])); picks=np.empty((maps,S),np.int32)
for m in range(maps):
    r=RRandom(1000*1+m)
    W[m]=Z[[r.below(n) for _ in range(len(G))]]
    picks[m]=(n*r.runif(S)).astype(np.int32)
clip=float(np.sqrt(Z.var(0,ddof=1).mean()))
r0=float(np.quantile(G,2/3))
alpha=(0.05,0.01)
t=time.time()
for s in range(S):
    f=s/S
    rad,a=r0*(1-f),alpha[0]-(alpha[0]-alpha[1])*f
    rows=picks[:,s]
    e=Z[rows][:,None,:]-W
    b=np.minimum(np.abs(e),2.0).sum(2).argmin(1)
    near=G[b] <= (rad if rad>=1 else 0.5)
    W+=np.clip(e,-clip,clip)*a*near[:,:,None]
print('time',time.time()-t)
```

```
script: scripts/step06.py
exit code: 0   time: 15.74 s
--- stdout ---
time 15.629801511764526

```

## run_python benchmark multiprocessing bounded map training

```python
import time, numpy as np, multiprocessing as mp
from movement_lab import load, standardize, lattice, RRandom
X,y,child=load('autocorr')
Ztr,Zte=standardize(X,X)
Z=np.ascontiguousarray(np.clip(Ztr,-3,3))
size=8; passes=100; maps=30; n=len(Z); G=lattice(size); S=passes*n
clip=float(np.sqrt(Z.var(0,ddof=1).mean()))
r0=float(np.quantile(G,2/3))
alpha=(0.05,0.01)

def one_map(args):
    m,seed=args
    r=RRandom(1000*seed+m)
    W=Z[[r.below(n) for _ in range(len(G))]].copy()
    pick=(n*r.runif(S)).astype(np.int32)
    for s,i in enumerate(pick):
        f=s/S
        rad,a,e=r0*(1-f),alpha[0]-(alpha[0]-alpha[1])*f,Z[i]-W
        b=np.minimum(np.abs(e),2.0).sum(1).argmin()
        near=G[b] <= (rad if rad>=1 else 0.5)
        W[near]+=a*np.clip(e[near],-clip,clip)
    return W

if __name__=='__main__':
    t=time.time()
    with mp.get_context('fork').Pool(8) as pool:
        Ws=pool.map(one_map,[(m,1) for m in range(maps)])
    print('time',time.time()-t, Ws[0].shape)
```

```
script: scripts/step07.py
exit code: 0   time: 2.36 s
--- stdout ---
time 2.27522873878479 (64, 27)

```

## run_python test bounded-distance vote ensemble with multiprocessing

```python
import numpy as np, os, multiprocessing as mp
from movement_lab import lattice, RRandom, top_vectors, kmeans, unit_rows, GROUPS

def bounded_dist(A,B):
    return np.minimum(np.abs(A[:,None,:]-B[None]),2.0).sum(2)

def bounded_links(Z,W):
    two=np.argsort(bounded_dist(Z,W),axis=1)[:,:2]
    C=np.zeros((len(W),len(W)))
    np.add.at(C,(two[:,0],two[:,1]),1)
    return C+C.T

def train_bounded(Z,m,seed,size=8,passes=100):
    G=lattice(size); n=len(Z); S=passes*n
    r=RRandom(1000*seed+m)
    W=Z[[r.below(n) for _ in range(len(G))]].copy()
    pick=(n*r.runif(S)).astype(np.int32)
    clip=float(np.sqrt(Z.var(0,ddof=1).mean()))
    r0=float(np.quantile(G,2/3)); alpha=(0.05,0.01)
    for s,i in enumerate(pick):
        f=s/S
        rad,a,e=r0*(1-f),alpha[0]-(alpha[0]-alpha[1])*f,Z[i]-W
        b=np.minimum(np.abs(e),2.0).sum(1).argmin()
        near=G[b] <= (rad if rad>=1 else 0.5)
        W[near]+=a*np.clip(e[near],-clip,clip)
    return W

def _job(args):
    Z,m,seed,size,passes=args
    return train_bounded(Z,m,seed,size,passes)

def cluster(Ztr,Zte,seed,maps=30,size=8,passes=100):
    Ztr=np.ascontiguousarray(np.clip(Ztr,-3,3))
    Zte=np.ascontiguousarray(np.clip(Zte,-3,3))
    S=np.zeros((len(Ztr),len(Ztr))); T=np.zeros((len(Zte),len(Ztr)))
    nproc=min(8, os.cpu_count() or 1)
    if nproc>1 and hasattr(os,'fork'):
        with mp.get_context('fork').Pool(nproc) as pool:
            Ws=pool.map(_job,[(Ztr,m,seed,size,passes) for m in range(maps)])
    else:
        Ws=[train_bounded(Ztr,m,seed,size,passes) for m in range(maps)]
    for W in Ws:
        a=bounded_dist(Ztr,W).argmin(1); b=bounded_dist(Zte,W).argmin(1)
        C=bounded_links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1))
        Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/maps
        T+=Q[np.ix_(b,a)]/maps
    w,U,d=top_vectors(S,GROUPS)
    lab,centres=kmeans(unit_rows(U),GROUPS,seed)
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    return lab,((V[:,None]-centres[None])**2).sum(2).argmin(1)

if __name__=='__main__':
    from movement_lab import load, standardize
    import time
    X,y,child=load('autocorr')
    Ztr,Zte=standardize(X,X)
    t=time.time(); gtr,gte=cluster(Ztr,Zte,1)
    print('time',time.time()-t,'groups',len(set(gtr)),len(set(gte)))
```

```
script: scripts/step08.py
exit code: 0   time: 2.67 s
--- stdout ---
time 2.585170030593872 groups 7 7

```

## run_python local one-set one-seed comparison of bounded vs current best

```python
import numpy as np, os, multiprocessing as mp, time
from movement_lab import lattice, RRandom, top_vectors, kmeans, unit_rows, GROUPS, score, load, standardize, vote_links

def bounded_dist(A,B):
    return np.minimum(np.abs(A[:,None,:]-B[None]),2.0).sum(2)

def bounded_links(Z,W):
    two=np.argsort(bounded_dist(Z,W),axis=1)[:,:2]
    C=np.zeros((len(W),len(W)))
    np.add.at(C,(two[:,0],two[:,1]),1)
    return C+C.T

def train_bounded(Z,m,seed,size=8,passes=100):
    G=lattice(size); n=len(Z); S=passes*n
    r=RRandom(1000*seed+m)
    W=Z[[r.below(n) for _ in range(len(G))]].copy()
    pick=(n*r.runif(S)).astype(np.int32)
    clip=float(np.sqrt(Z.var(0,ddof=1).mean()))
    r0=float(np.quantile(G,2/3)); alpha=(0.05,0.01)
    for s,i in enumerate(pick):
        f=s/S
        rad,a,e=r0*(1-f),alpha[0]-(alpha[0]-alpha[1])*f,Z[i]-W
        b=np.minimum(np.abs(e),2.0).sum(1).argmin()
        near=G[b] <= (rad if rad>=1 else 0.5)
        W[near]+=a*np.clip(e[near],-clip,clip)
    return W

def _job(args):
    Z,m,seed,size,passes=args
    return train_bounded(Z,m,seed,size,passes)

def cluster(Ztr,Zte,seed,maps=30,size=8,passes=100):
    Ztr=np.ascontiguousarray(np.clip(Ztr,-3,3))
    Zte=np.ascontiguousarray(np.clip(Zte,-3,3))
    S=np.zeros((len(Ztr),len(Ztr))); T=np.zeros((len(Zte),len(Ztr)))
    nproc=min(8, os.cpu_count() or 1)
    if nproc>1 and hasattr(os,'fork'):
        with mp.get_context('fork').Pool(nproc) as pool:
            Ws=pool.map(_job,[(Ztr,m,seed,size,passes) for m in range(maps)])
    else:
        Ws=[train_bounded(Ztr,m,seed,size,passes) for m in range(maps)]
    for W in Ws:
        a=bounded_dist(Ztr,W).argmin(1); b=bounded_dist(Zte,W).argmin(1)
        C=bounded_links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1))
        Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/maps
        T+=Q[np.ix_(b,a)]/maps
    w,U,d=top_vectors(S,GROUPS)
    lab,centres=kmeans(unit_rows(U),GROUPS,seed)
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    return lab,((V[:,None]-centres[None])**2).sum(2).argmin(1)

def best(Ztr,Zte,seed):
    return vote_links(np.clip(Ztr,-3,3),np.clip(Zte,-3,3),seed,maps=30,size=8,passes=100)

for s in ('autocorr',):
    for seed in (1,):
        t=time.time(); a=score(cluster,sets=(s,),seeds=(seed,)); t1=time.time()-t
        t=time.time(); b=score(best,sets=(s,),seeds=(seed,)); t2=time.time()-t
        print(s,seed,'bounded',a,'best',b,'times',round(t1,1),round(t2,1))
```

```
script: scripts/step09.py
exit code: 1   time: 0.11 s
--- stdout ---

--- stderr ---
multiprocessing.pool.RemoteTraceback: 
"""
Traceback (most recent call last):
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 125, in worker
    result = (True, func(*args, **kwds))
                    ~~~~^^^^^^^^^^^^^^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 48, in mapstar
    return list(map(*args))
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_446/movement_lab.py", line 326, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_446/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
                 ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/
... [1193 characters cut] ...
art()
    ~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/process.py", line 118, in start
    assert not _current_process._config.get('daemon'), \
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: daemonic processes are not allowed to have children
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_446/scripts/step09.py", line 59, in <module>
    t=time.time(); a=score(cluster,sets=(s,),seeds=(seed,)); t1=time.time()-t
                     ~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_446/movement_lab.py", line 314, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
AssertionError: daemonic processes are not allowed to have children

```

## run_python check thread env

```python
import os
print('SOM_THREADS',os.environ.get('SOM_THREADS'))
print('cpus',os.cpu_count())
```

```
script: scripts/step10.py
exit code: 0   time: 0.03 s
--- stdout ---
SOM_THREADS 2
cpus 32

```

## run_python local compare bounded assignment (compiled maps) vs best

```python
import numpy as np, time
from movement_lab import train_map, top_vectors, kmeans, unit_rows, GROUPS, score, load, standardize, vote_links

def bounded_dist(A,B):
    return np.minimum(np.abs(A[:,None,:]-B[None]),2.0).sum(2)

def bounded_links(Z,W):
    two=np.argsort(bounded_dist(Z,W),axis=1)[:,:2]
    C=np.zeros((len(W),len(W)))
    np.add.at(C,(two[:,0],two[:,1]),1)
    return C+C.T

def cluster(Ztr,Zte,seed,maps=30,size=8,passes=100):
    Ztr=np.ascontiguousarray(np.clip(Ztr,-3,3))
    Zte=np.ascontiguousarray(np.clip(Zte,-3,3))
    S=np.zeros((len(Ztr),len(Ztr))); T=np.zeros((len(Zte),len(Ztr)))
    for i in range(maps):
        W=train_map(Ztr,1000*seed+i,size,passes=passes)
        a=bounded_dist(Ztr,W).argmin(1); b=bounded_dist(Zte,W).argmin(1)
        C=bounded_links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1))
        Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/maps
        T+=Q[np.ix_(b,a)]/maps
    w,U,d=top_vectors(S,GROUPS)
    lab,centres=kmeans(unit_rows(U),GROUPS,seed)
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    return lab,((V[:,None]-centres[None])**2).sum(2).argmin(1)

def best(Ztr,Zte,seed):
    return vote_links(np.clip(Ztr,-3,3),np.clip(Zte,-3,3),seed,maps=30,size=8,passes=100)

for s in ('autocorr',):
    for seed in (1,):
        t=time.time(); a=score(cluster,sets=(s,),seeds=(seed,)); t1=time.time()-t
        t=time.time(); b=score(best,sets=(s,),seeds=(seed,)); t2=time.time()-t
        print(s,seed,'bounded-assign',a,'best',b,'times',round(t1,1),round(t2,1))
```

```
script: scripts/step11.py
exit code: 0   time: 19.13 s
--- stdout ---
autocorr 1 bounded-assign {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629} best {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481} times 9.6 9.5

```

## score bounded Manhattan (cap 2 per feature) for row-to-node winner assignment and link construction; robust maps still train with the article's Manhattan winner

```python
import numpy as np
from movement_lab import train_map, top_vectors, kmeans, unit_rows, GROUPS


def bounded_dist(A, B):
    return np.minimum(np.abs(A[:, None, :] - B[None]), 2.0).sum(2)


def bounded_links(Z, W):
    two = np.argsort(bounded_dist(Z, W), axis=1)[:, :2]
    C = np.zeros((len(W), len(W)))
    np.add.at(C, (two[:, 0], two[:, 1]), 1)
    return C + C.T


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr = np.ascontiguousarray(np.clip(Ztr, -3, 3))
    Zte = np.ascontiguousarray(np.clip(Zte, -3, 3))
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = bounded_dist(Ztr, W).argmin(1)
        b = bounded_dist(Zte, W).argmin(1)
        C = bounded_links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8887, best so far 0.8944 on the same seeds: -0.0058 (standard error 0.0021; children better / worse: 9 / 21)
  rqa       0.6192  (-0.0185)
  autocorr  0.9062  (+0.0000)
  spectr    0.9826  (+0.0012)
  mix       0.9734  (-0.0046)
  tsfresh   0.9618  (-0.0069)
time 24.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built a variant of the current vote_links ensemble that replaces ordinary Manhattan distance with a bounded Manhattan distance: each of the 27 feature contributions is capped at 2 (sum(min(|a-b|,2))). I used it for row-to-node winner assignment and for constructing the node-link matrix. The SOM prototypes themselves were still trained by movement_lab.train_map's robust Manhattan winner, because training 30 custom bounded SOMs inside the scorer's already-parallel workers hit the "daemonic processes are not allowed to have children" limit; a multiprocessing fallback would not run reliably there.

Score on all five feature sets: mean 0.8887 vs current best 0.8944, i.e. -0.0058 (SE 0.0021; children better/worse 9/21). Per set: rqa -0.0185, autocorr +0.0000, spectr +0.0012, mix -0.0046, tsfresh -0.0069. So the idea as applied is clearly worse overall, mainly on the weak rqa features.

Most likely reason: capping every feature difference at 2 throws away real task information in the heavy-tailed features and, especially on rqa, blurs the distinctions the map was using; the robust map's own clipped pull already limits outlier influence, so adding a second hard cap over-smooths the node assignments. This is a guess for the rqa-specific drop (not tested by inspecting which nodes changed).
