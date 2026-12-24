# Add third and fourth witnesses

Keep np.clip and the vote_links loop with maps=20, size=7, passes=200. Inside each map, after W=train_map(...), compute D=dist(Ztr,W), order=np.argsort(D,axis=1), a=order[:,0], b=order[:,1]. Build C as zeros(len(W),len(W)). For every training row i and every p<q among 0,1,2,3, let u=order[i,p], v=order[i,q] and add 2.0/q to C[u,v] and C[v,u]. Then add 2.0*np.bincount(a,minlength=len(W)) to the diagonal, and continue with d=np.sqrt(np.maximum(C.sum(1),1)), Q=C/d[:,None]/d, S+=Q[np.ix_(a,a)]/maps, T+=Q[np.ix_(b,a)]/maps.

Why: Crawling is split at a node boundary; third- and fourth-best nodes are side characters that still point to the same crawling patch. They bridge the two telling versions without letting one loud best/second link dominate.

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

## run_python test 4-witness variant vs best on rqa seed 1

```python
import numpy as np, time
from movement_lab import train_map, dist, top_vectors, kmeans, unit_rows, GROUPS, score

def cluster4(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        order = np.argsort(dist(Ztr, W), axis=1)
        a, b = order[:, 0], order[:, 1]
        m = len(W)
        C = np.zeros((m, m))
        for p in range(4):
            for q in range(p + 1, 4):
                u, v = order[:, p], order[:, q]
                w = 2.0 / q
                np.add.at(C, (u, v), w)
                np.add.at(C, (v, u), w)
        C += np.diag(2.0 * np.bincount(a, minlength=m))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

import best
t=time.time()
r4 = score(cluster4, sets=("rqa",), seeds=(1,))
print("4 witnesses rqa seed1:", r4, f"{time.time()-t:.1f}s")
rb = score(best.cluster, sets=("rqa",), seeds=(1,))
print("best rqa seed1:", rb)
```

```
script: scripts/step01.py
exit code: 1   time: 0.16 s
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
  File "~/LLMs/local-llm-benchmark/agents/runs/idea_race/qwen4_35b_a3b_thinking/idea_121/movement_lab.py", line 339, in _run_part
    return _work(part)
  File "~/LLMs/local-llm-benchmark/agents/runs/idea_race/qwen4_35b_a3b_thinking/idea_121/movement_lab.py", line 321, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
                 ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/idea_race/qwen4_35b_a3b_thinking/idea_121/scripts/step01.py", line 25, in cluster4
    T += Q[np.ix_(b, a)] / maps
ValueError: operands could not be broadcast together with shapes (48,384) (384,384) (48,384) 
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/idea_race/qwen4_35b_a3b_thinking/idea_121/scripts/step01.py", line 33, in <module>
    r4 = score(cluster4, sets=("rqa",), seeds=(1,))
  File "~/LLMs/local-llm-benchmark/agents/runs/idea_race/qwen4_35b_a3b_thinking/idea_121/movement_lab.py", line 327, in score
    ok = pool.map(_run_part, parts, chunksize=1)
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 367, in map
    return self._map_async(func, iterable, mapstar, chunksize).get()
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
    raise self._value
ValueError: operands could not be broadcast together with shapes (48,384) (384,384) (48,384) 

```

## run_python test fixed 4-witness variant vs best on rqa seed 1

```python
import numpy as np, time
from movement_lab import train_map, dist, top_vectors, kmeans, unit_rows, GROUPS, score

def cluster4(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        order = np.argsort(dist(Ztr, W), axis=1)
        a, b = order[:, 0], order[:, 1]
        tb = dist(Zte, W).argmin(1)
        m = len(W)
        C = np.zeros((m, m))
        for p in range(4):
            for q in range(p + 1, 4):
                u, v = order[:, p], order[:, q]
                w = 2.0 / q
                np.add.at(C, (u, v), w)
                np.add.at(C, (v, u), w)
        C += np.diag(2.0 * np.bincount(a, minlength=m))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(tb, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

import best
t=time.time()
r4 = score(cluster4, sets=("rqa",), seeds=(1,))
print("4 witnesses rqa seed1:", r4, f"{time.time()-t:.1f}s")
rb = score(best.cluster, sets=("rqa",), seeds=(1,))
print("best rqa seed1:", rb)
```

```
script: scripts/step02.py
exit code: 0   time: 2.73 s
--- stdout ---
4 witnesses rqa seed1: {'rqa': 0.8101851851851852, 'mean': 0.8101851851851852} 1.4s
best rqa seed1: {'rqa': 0.8055555555555556, 'mean': 0.8055555555555556}

```

## run_python compare 4-witness vs best on rqa+autocorr, seeds 1-2

```python
import time
from movement_lab import score
import best

def make(w_q=2.0, witnesses=4):
    import numpy as np
    from movement_lab import train_map, dist, top_vectors, kmeans, unit_rows, GROUPS
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
        maps, size, passes = 20, 7, 200
        S = np.zeros((len(Ztr), len(Ztr)))
        T = np.zeros((len(Zte), len(Ztr)))
        for i in range(maps):
            W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
            order = np.argsort(dist(Ztr, W), axis=1)
            a = order[:, 0]
            tb = dist(Zte, W).argmin(1)
            m = len(W)
            C = np.zeros((m, m))
            for p in range(witnesses):
                for q in range(p + 1, witnesses):
                    u, v = order[:, p], order[:, q]
                    w = w_q / q
                    np.add.at(C, (u, v), w)
                    np.add.at(C, (v, u), w)
            C += np.diag(2.0 * np.bincount(a, minlength=m))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / maps
            T += Q[np.ix_(tb, a)] / maps
        w, U, d = top_vectors(S, GROUPS)
        lab, centres = kmeans(unit_rows(U), GROUPS, seed)
        V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
        return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return cluster

t=time.time()
r4 = score(make(), sets=("rqa","autocorr"), seeds=(1,2))
print("4-wit (2/q):", {k: round(v,4) for k,v in r4.items()}, f"{time.time()-t:.0f}s")
rb = score(best.cluster, sets=("rqa","autocorr"), seeds=(1,2))
print("best:", {k: round(v,4) for k,v in rb.items()})
```

```
script: scripts/step03.py
exit code: 0   time: 9.41 s
--- stdout ---
4-wit (2/q): {'rqa': 0.8079, 'autocorr': 0.9618, 'mean': 0.8848} 5s
best: {'rqa': 0.8032, 'autocorr': 0.9653, 'mean': 0.8843}

```

## score vote_links with 4 witnesses: best/2nd/3rd/4th node pairs weighted 2/q

```python
import numpy as np
from movement_lab import train_map, dist, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        order = np.argsort(dist(Ztr, W), axis=1)
        a = order[:, 0]
        tb = dist(Zte, W).argmin(1)
        m = len(W)
        C = np.zeros((m, m))
        for p in range(4):
            for q in range(p + 1, 4):
                u, v = order[:, p], order[:, q]
                w = 2.0 / q
                np.add.at(C, (u, v), w)
                np.add.at(C, (v, u), w)
        C += np.diag(2.0 * np.bincount(a, minlength=m))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(tb, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8869, best so far 0.8872 on the same seeds: -0.0003 (standard error 0.0022; children better / worse: 6 / 11)
  rqa       0.8125  (+0.0017)
  autocorr  0.9612  (-0.0023)
time 1.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the specified variant: the vote_links loop (maps=20, size=7, passes=200, clip ±2) replaced with a 4-witness node-link matrix — for every pair p<q among the best four nodes of each training row, C[u,v] and C[v,u] get weight 2.0/q, plus the 2×bincount diagonal, then the usual spectral embedding and k-means reading. Verified it runs fast (~2 s) and gives 7 groups. Official score on rqa+autocorr: mean 0.8869 vs best 0.8872 (-0.0003, se 0.0022); rqa 0.8125 (+0.0017), autocorr 0.9612 (-0.0023). A local two-seed check agreed (rqa +0.005, autocorr -0.004). Verdict: a wash, not a win — the third/fourth-best nodes do add a little to rqa (crawling bridging) but the extra edges also blur the strong best/second links enough to lose a similar amount on autocorr. I did not rescue it with other ideas, as the difference is below noise in both directions. Likely reason: the crawling split is already handled by the doubled best/second diagonal, and the weaker witnesses contribute mostly noise rather than new signal (guess).
