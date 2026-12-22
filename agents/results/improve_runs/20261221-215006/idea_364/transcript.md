# Mutual information feature weighting

After clipping, compute mutual information between each feature column and the first 10 principal components. Weight each feature by its average MI with those components, normalize weights to sum to 27, and multiply features by sqrt(weight) before calling vote_links. This emphasizes features that align with major variance directions.

Why: The 27 features likely have varying informativeness across tasks. MI-based weighting highlights features that capture the dominant clustering structure while suppressing noise-only dimensions.

## run_python List files and peek at movement_lab

```python
import os
print(os.listdir('.'))
import movement_lab
import inspect
print(inspect.getsource(movement_lab)[:3000])
```

```
script: scripts/step01.py
exit code: 0   time: 0.07 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']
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
def load(name, path=None):
    """(X, y, child) of one feature set: X (n x 27), y task 1..7, child names."""
    if path is None:
        path = next(p for p in ("movement_dev.npz", os.path.join(HERE, "movement_dev.npz"),
                                os.path.join(HERE, "data", "movement_dev.npz")) if os.path.exists(p))
    with np.load(path) as f:
        return f["X_" + name], f["y"], f["child"]


def standardize(A, B):
    """Both parts scaled with the mean and sd of A (the training part)."""
    mu, sd = A.mean(0), A.std(0, ddof=1)
    sd[~np.isfinite(sd) | (sd == 0)] = 1
    return np.ascontiguousarray((A - mu) / sd), np.ascontiguousarray((B - mu) / sd)


class RRandom:
    """set.seed(), runif() and sample() of R 3.6 and later."""

    def __init__(self, seed):
        x, v = seed & 0xFFFFFFFF, []
        for _ in range(50):
            x = (69069 * x + 1) & 0xFFFFFFFF
        for _ in range(625):
            x = (69069 * x + 1) & 0xFFFFFFFF
            v.append(x)
        self.rs = np.random.RandomState()
        self.rs.set_state(("MT19937", np.array(v[1:], np.uint32), 624))

    def runif(self, n):
        return self.rs.randint(0, 2 ** 32, size=n, dtype=np.uint32) * 2.3283064365386963e-10

    def below(self, n):
        """a random whole number 0..n-1"""
        bits = int(np.ceil(np.log2(n)))
        while True:
            v = 0
            for _ in range(0, bits

```

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python Inspect vote_links and score

```python
import movement_lab, inspect
src = inspect.getsource(movement_lab)
i = src.find('def vote_links')
print(src[i:i+1500])
print('---- score signature')
j = src.find('def score')
print(src[j:j+800])
```

```
script: scripts/step02.py
exit code: 0   time: 0.07 s
--- stdout ---
def vote_links(Ztr, Zte, seed, maps=10, size=5, passes=200):
    """Several short robust maps vote: two segments are alike if the maps put them into the
    same node or into linked nodes. Then spectral clustering of the segments."""
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)      # test rows, same space
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def kmeans_7(Ztr, Zte, seed):
    """No map at all: k-means with 7 groups."""
    lab, C = kmeans(Ztr, GROUPS, seed, starts=10)
    return lab, dist(Zte, C, False).argmin(1)


def spectral_7(Ztr, Zte, seed, neighbours=10):
    """No map at all: spectral clustering of the segments (features limited to 3 sd)."""
    A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    D = dist(A, A, False)
    near = np.zeros_like(D)
    np.put_along_axis(near, np.argsort(D, 1)[:, :neighbours], 1, 1)
    lab, _ = kmeans(top_vectors((near + near.T) / 2, GROU
---- score signature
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
 

```

## run_python Test MI-weighted version on autocorr set, seed 1

```python
import time
import numpy as np
from movement_lab import vote_links, load, standardize, score

def mi_weights(Z, nbins=8, k=10):
    Zc = Z - Z.mean(0)
    U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
    P = Zc @ Vt[:k].T
    n, d = Z.shape
    edges = [np.quantile(Z[:, j], np.linspace(0, 1, nbins + 1)) for j in range(d)]
    pedges = [np.quantile(P[:, p], np.linspace(0, 1, nbins + 1)) for p in range(k)]
    fb = [np.clip(np.searchsorted(e, Z[:, j], side='right') - 1, 0, nbins - 1) for j, e in enumerate(edges)]
    pb = [np.clip(np.searchsorted(e, P[:, p], side='right') - 1, 0, nbins - 1) for p, e in enumerate(pedges)]
    w = np.zeros(d)
    for j in range(d):
        tot = 0.0
        for p in range(k):
            joint = np.zeros((nbins, nbins))
            np.add.at(joint, (fb[j], pb[p]), 1)
            pj = joint.sum(1) / n; pp = joint.sum(0) / n
            nz = joint > 0
            mi = (joint[nz] / n * np.log(joint[nz] / (n * np.outer(pj, pp)[nz])).sum())
            tot += mi
        w[j] = tot / k
    w = w / w.sum() * d
    return np.sqrt(w)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    w = mi_weights(Ztr)
    Ztr, Zte = Ztr * w, Zte * w
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

t = time.time()
res = score(cluster, sets=("autocorr",), seeds=(1,), jobs=4)
print("time", time.time() - t)
print(res)
```

```
script: scripts/step03.py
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
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_364/movement_lab.py", line 326, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_364/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
                 ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/
... [1 characters cut] ...
uns/improve/20261221-215006/idea_364/scripts/step03.py", line 30, in cluster
    w = mi_weights(Ztr)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_364/scripts/step03.py", line 23, in mi_weights
    tot += mi
ValueError: operands could not be broadcast together with shapes (38,) (62,) (38,) 
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_364/scripts/step03.py", line 35, in <module>
    res = score(cluster, sets=("autocorr",), seeds=(1,), jobs=4)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_364/movement_lab.py", line 314, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
ValueError: operands could not be broadcast together with shapes (38,) (62,) (38,) 

```

## run_python Fixed MI computation; test on autocorr seed 1

```python
import time
import numpy as np
from movement_lab import vote_links, load, standardize, score

def mi_weights(Z, nbins=8, k=10):
    Zc = Z - Z.mean(0)
    U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
    P = Zc @ Vt[:k].T
    n, d = Z.shape
    edges = [np.quantile(Z[:, j], np.linspace(0, 1, nbins + 1)) for j in range(d)]
    pedges = [np.quantile(P[:, p], np.linspace(0, 1, nbins + 1)) for p in range(k)]
    fb = [np.clip(np.searchsorted(e, Z[:, j], side='right') - 1, 0, nbins - 1) for j, e in enumerate(edges)]
    pb = [np.clip(np.searchsorted(e, P[:, p], side='right') - 1, 0, nbins - 1) for p, e in enumerate(pedges)]
    w = np.zeros(d)
    for j in range(d):
        tot = 0.0
        for p in range(k):
            joint = np.zeros((nbins, nbins))
            np.add.at(joint, (fb[j], pb[p]), 1)
            pj = joint.sum(1) / n; pp = joint.sum(0) / n
            outer = np.outer(pj, pp)
            nz = outer > 0
            mi = (joint[nz] * np.log(joint[nz] / (n * outer[nz]))).sum() / n
            tot += mi
        w[j] = tot / k
    w = w / w.sum() * d
    return np.sqrt(w)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    w = mi_weights(Ztr)
    Ztr, Zte = Ztr * w, Zte * w
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

t = time.time()
res = score(cluster, sets=("autocorr",), seeds=(1,), jobs=4)
print("time", time.time() - t)
print(res)
# sanity: weights distribution
X, y, c = load("autocorr")
Z, Zt = standardize(X[:400], X[400:])
Z = np.clip(Z, -3, 3)
w = mi_weights(Z)
print("weight min/max/mean:", round(w.min(),3), round(w.max(),3), round(w.mean(),3))
```

```
script: scripts/step04.py
exit code: 0   time: 2.3 s
--- stdout ---
time 2.1954634189605713
{'autocorr': 0.125, 'mean': 0.125}
weight min/max/mean: nan nan nan

--- stderr ---
~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_364/scripts/step04.py:23: RuntimeWarning: divide by zero encountered in log
  mi = (joint[nz] * np.log(joint[nz] / (n * outer[nz]))).sum() / n
~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_364/scripts/step04.py:23: RuntimeWarning: divide by zero encountered in log
  mi = (joint[nz] * np.log(joint[nz] / (n * outer[nz]))).sum() / n
~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_364/scripts/step04.py:23: RuntimeWarning: invalid value encountered in multiply
  mi = (joint[nz] * np.log(joint[nz] / (n * outer[nz]))).sum() / n
~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_364/scripts/step04.py:23: RuntimeWarning: invalid value
... [230 characters cut] ...
ountered in log
  mi = (joint[nz] * np.log(joint[nz] / (n * outer[nz]))).sum() / n
~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_364/scripts/step04.py:23: RuntimeWarning: divide by zero encountered in log
  mi = (joint[nz] * np.log(joint[nz] / (n * outer[nz]))).sum() / n
~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_364/scripts/step04.py:23: RuntimeWarning: invalid value encountered in multiply
  mi = (joint[nz] * np.log(joint[nz] / (n * outer[nz]))).sum() / n
~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_364/scripts/step04.py:23: RuntimeWarning: invalid value encountered in multiply
  mi = (joint[nz] * np.log(joint[nz] / (n * outer[nz]))).sum() / n
~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_364/scripts/step04.py:23: RuntimeWarning: divide by zero encountered in log
  mi = (joint[nz] * np.log(joint[nz] / (n * outer[nz]))).sum() / n
~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_364/scripts/step04.py:23: RuntimeWarning: invalid value encountered in multiply
  mi = (joint[nz] * np.log(joint[nz] / (n * outer[nz]))).sum() / n

```

## run_python Debug MI binning

```python
import numpy as np
from movement_lab import load, standardize

def mi_weights_dbg(Z, nbins=8, k=10):
    Zc = Z - Z.mean(0)
    U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
    P = Zc @ Vt[:k].T
    n, d = Z.shape
    edges = [np.quantile(Z[:, j], np.linspace(0, 1, nbins + 1)) for j in range(d)]
    pedges = [np.quantile(P[:, p], np.linspace(0, 1, nbins + 1)) for p in range(k)]
    fb = [np.clip(np.searchsorted(e, Z[:, j], side='right') - 1, 0, nbins - 1) for j, e in enumerate(edges)]
    pb = [np.clip(np.searchsorted(e, P[:, p], side='right') - 1, 0, nbins - 1) for p, e in enumerate(pedges)]
    for j in range(3):
        for p in range(2):
            joint = np.zeros((nbins, nbins))
            np.add.at(joint, (fb[j], pb[p]), 1)
            pj = joint.sum(1)/n; pp = joint.sum(0)/n
            outer = np.outer(pj, pp)
            nz = (joint > 0) & (outer > 0)
            print(j, p, "joint>0 cells:", (joint>0).sum(), "nz cells:", nz.sum(), "joint>0 & outer==0:", ((joint>0)&(outer==0)).sum())
            print("  pj zero bins:", (pj==0).sum(), "pp zero bins:", (pp==0).sum())
    return None

X, y, c = load("autocorr")
Z, Zt = standardize(X[:400], X[400:])
Z = np.clip(Z, -3, 3)
print("nan in Z:", np.isnan(Z).sum())
mi_weights_dbg(Z)
```

```
script: scripts/step05.py
exit code: 0   time: 0.08 s
--- stdout ---
nan in Z: 0
0 0 joint>0 cells: 39 nz cells: 39 joint>0 & outer==0: 0
  pj zero bins: 0 pp zero bins: 0
0 1 joint>0 cells: 61 nz cells: 61 joint>0 & outer==0: 0
  pj zero bins: 0 pp zero bins: 0
1 0 joint>0 cells: 57 nz cells: 57 joint>0 & outer==0: 0
  pj zero bins: 0 pp zero bins: 0
1 1 joint>0 cells: 57 nz cells: 57 joint>0 & outer==0: 0
  pj zero bins: 0 pp zero bins: 0
2 0 joint>0 cells: 55 nz cells: 55 joint>0 & outer==0: 0
  pj zero bins: 0 pp zero bins: 0
2 1 joint>0 cells: 60 nz cells: 60 joint>0 & outer==0: 0
  pj zero bins: 0 pp zero bins: 0

```

## run_python Fixed MI weighting; test autocorr seed 1

```python
import time
import numpy as np
from movement_lab import vote_links, load, standardize, score

def mi_weights(Z, nbins=8, k=10):
    Zc = Z - Z.mean(0)
    U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
    P = Zc @ Vt[:k].T
    n, d = Z.shape
    edges = [np.quantile(Z[:, j], np.linspace(0, 1, nbins + 1)) for j in range(d)]
    pedges = [np.quantile(P[:, p], np.linspace(0, 1, nbins + 1)) for p in range(k)]
    fb = [np.clip(np.searchsorted(e, Z[:, j], side='right') - 1, 0, nbins - 1) for j, e in enumerate(edges)]
    pb = [np.clip(np.searchsorted(e, P[:, p], side='right') - 1, 0, nbins - 1) for p, e in enumerate(pedges)]
    w = np.zeros(d)
    for j in range(d):
        tot = 0.0
        for p in range(k):
            joint = np.zeros((nbins, nbins))
            np.add.at(joint, (fb[j], pb[p]), 1)
            pj = joint.sum(1) / n; pp = joint.sum(0) / n
            outer = np.outer(pj, pp)
            nz = (joint > 0) & (outer > 0)
            tot += (joint[nz] * np.log(joint[nz] / (n * outer[nz]))).sum() / n
        w[j] = tot / k
    w = w / w.sum() * d
    return np.sqrt(w)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    w = mi_weights(Ztr)
    Ztr, Zte = Ztr * w, Zte * w
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

t = time.time()
res = score(cluster, sets=("autocorr",), seeds=(1,), jobs=4)
print("time", time.time() - t)
print(res)
X, y, c = load("autocorr")
Z, Zt = standardize(X[:400], X[400:])
Z = np.clip(Z, -3, 3)
w = mi_weights(Z)
print("weight min/max/mean:", round(w.min(),3), round(w.max(),3), round(w.mean(),3))
```

```
script: scripts/step06.py
exit code: 0   time: 6.06 s
--- stdout ---
time 5.96173620223999
{'autocorr': 0.9097222222222222, 'mean': 0.9097222222222222}
weight min/max/mean: 0.782 1.099 0.997

```

## run_python Compare best vs MI-weighted on autocorr and spectr, seed 1

```python
import numpy as np, time
from movement_lab import score
from best import cluster as best_cluster
exec(open('scripts/step06.py').read().split('t = time.time()')[0])  # reuse mi_weights & cluster defs

t=time.time()
print("best:", score(best_cluster, sets=("autocorr",), seeds=(1,), jobs=4))
print("mi  :", score(cluster, sets=("autocorr",), seeds=(1,), jobs=4))
print("best spectr:", score(best_cluster, sets=("spectr",), seeds=(1,), jobs=4))
print("mi  spectr :", score(cluster, sets=("spectr",), seeds=(1,), jobs=4))
print("time", time.time()-t)
```

```
script: scripts/step07.py
exit code: 0   time: 23.54 s
--- stdout ---
best: {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481}
mi  : {'autocorr': 0.9097222222222222, 'mean': 0.9097222222222222}
best spectr: {'spectr': 0.9837962962962963, 'mean': 0.9837962962962963}
mi  spectr : {'spectr': 0.9814814814814815, 'mean': 0.9814814814814815}
time 23.442922830581665

```

## score MI-based feature weighting (avg MI with top-10 PCs, sqrt weights) before vote_links

```python
import numpy as np
from movement_lab import vote_links


def mi_weights(Z, nbins=8, k=10):
    """Average mutual information of each feature with the top-10 PCs,
    by quantile binning; weights normalized to sum to 27."""
    Zc = Z - Z.mean(0)
    U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
    P = Zc @ Vt[:k].T
    n, d = Z.shape
    edges = [np.quantile(Z[:, j], np.linspace(0, 1, nbins + 1)) for j in range(d)]
    pedges = [np.quantile(P[:, p], np.linspace(0, 1, nbins + 1)) for p in range(k)]
    fb = [np.clip(np.searchsorted(e, Z[:, j], side='right') - 1, 0, nbins - 1)
          for j, e in enumerate(edges)]
    pb = [np.clip(np.searchsorted(e, P[:, p], side='right') - 1, 0, nbins - 1)
          for p, e in enumerate(pedges)]
    w = np.zeros(d)
    for j in range(d):
        tot = 0.0
        for p in range(k):
            joint = np.zeros((nbins, nbins))
            np.add.at(joint, (fb[j], pb[p]), 1)
            pj = joint.sum(1) / n
            pp = joint.sum(0) / n
            outer = np.outer(pj, pp)
            nz = (joint > 0) & (outer > 0)
            tot += (joint[nz] * np.log(joint[nz] / (n * outer[nz]))).sum() / n
        w[j] = tot / k
    return np.sqrt(w / w.sum() * d)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    w = mi_weights(Ztr)
    Ztr, Zte = Ztr * w, Zte * w
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8914, best so far 0.8944 on the same seeds: -0.0030 (standard error 0.0020; children better / worse: 12 / 20)
  rqa       0.6389  (+0.0012)
  autocorr  0.9028  (-0.0035)
  spectr    0.9815  (+0.0000)
  mix       0.9722  (-0.0058)
  tsfresh   0.9618  (-0.0069)
time 28.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: after clipping to ±3 sd, computed each feature's average mutual information with the top 10 principal components (8-bin quantile estimator on the training part), normalized weights to sum to 27, scaled features by sqrt(weight), then ran the best method (vote_links, 30 maps of size 8). Local checks showed weights were nearly uniform (0.78–1.10), i.e. almost every feature aligns with the dominant variance directions, so the rescaling was tiny. The scorer gave mean 0.8914 vs 0.8944 for the best method (−0.0030, SE 0.0020; 12 children better / 20 worse): rqa +0.001, autocorr −0.004, spectr 0.000, mix −0.006, tsfresh −0.007. Conclusion: the idea does not help. Most likely reason: MI with principal components measures alignment with dominant variance, not with the 7 task clusters, and on already standardized, clipped heavy-tailed features nearly all columns share the dominant PCs, so the weights are almost uniform and only add noise to vote_links' distance computations (guess for the slight tsfresh/mix drop: the rescaling perturbs the map initialization slightly without any informative gain).
