# Capacity-constrained spectral k-means

Replace the final kmeans(unit_rows(U), 7, seed) in vote_links with a capacity-constrained version tried for each choice of double-sized cluster d in 0..6. Use k-means++ centres, then assign rows greedily in decreasing order of margin between nearest and second-nearest centre, respecting caps of about 2n/7 for cluster d and n/7 for the others, recompute centres, and repeat. Keep the run with lowest within-cluster squared error and assign test rows by nearest centre as before.

Why: It encodes the known fact that crawling was recorded twice, so one group should be roughly double-sized. This should absorb both crawling halves into one group instead of forcing cone shuffle run and bench jumping to share a group.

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

## run_python Test capacity-constrained version on rqa seed 1

```python
import numpy as np, time, os
from movement_lab import train_map, links, dist, top_vectors, unit_rows, GROUPS

def cap_kmeans(U, k, seed, double_idx, starts=5):
    n = len(U)
    cap_other = int(np.ceil(n / k))
    cap_double = int(np.ceil(2 * n / k))
    caps = np.full(k, cap_other, dtype=int); caps[double_idx] = cap_double
    best = (np.inf, None, None)
    for s in range(starts):
        rng = np.random.default_rng(seed * 10000 + double_idx * 100 + s)
        C = U[[rng.integers(n)]]
        while len(C) < k:
            d2 = ((U[:, None] - C[None]) ** 2).sum(2).min(1)
            tot = d2.sum()
            C = np.vstack([C, U[rng.choice(n, p=d2/tot) if tot > 0 else rng.integers(n)]])
        lab = None
        for _ in range(30):
            d_euc = np.sqrt(((U[:, None] - C[None]) ** 2).sum(2))
            order = np.argsort(d_euc, axis=1)
            margin = d_euc[np.arange(n), order[:, 1]] - d_euc[np.arange(n), order[:, 0]]
            seq = np.argsort(-margin, kind='stable')
            remaining = caps.copy()
            new = np.empty(n, dtype=int)
            for i in seq:
                for j in order[i]:
                    if remaining[j] > 0:
                        new[i] = j; remaining[j] -= 1; break
                else:
                    new[i] = order[i, 0]  # fallback, should not happen
            if lab is not None and np.array_equal(new, lab):
                lab = new; break
            lab = new
            C = np.stack([U[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        cost = ((U - C[lab]) ** 2).sum()
        if cost < best[0]:
            best = (cost, lab, C)
    return best[1], best[2]

def vote_links_cap(Ztr, Zte, seed, maps=20, size=7, passes=200):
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
    Uu = unit_rows(U)
    best = None
    for dbl in range(GROUPS):
        lab, centres = cap_kmeans(Uu, GROUPS, seed, dbl, starts=5)
        cost = ((Uu - centres[lab]) ** 2).sum()
        if best is None or cost < best[0]:
            best = (cost, lab, centres)
    _, lab, centres = best
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links_cap(Ztr, Zte, seed, maps=20, size=7, passes=200)

from movement_lab import score
t0=time.time()
print(score(cluster, sets=("rqa",), seeds=(1,), jobs=4))
print("elapsed", time.time()-t0)

```

```
script: scripts/step01.py
exit code: 0   time: 1.07 s
--- stdout ---
{'rqa': 0.7986111111111112, 'mean': 0.7986111111111112}
elapsed 1.0036365985870361

```

## run_python Baseline rqa seed 1 for comparison

```python
import time
from movement_lab import score
import numpy as np
from movement_lab import vote_links
def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
t0=time.time(); print(score(cluster, sets=("rqa",), seeds=(1,), jobs=4)); print("elapsed", time.time()-t0)

```

```
script: scripts/step02.py
exit code: 0   time: 0.91 s
--- stdout ---
{'rqa': 0.8055555555555556, 'mean': 0.8055555555555556}
elapsed 0.839827299118042

```

## run_python Capacity version with 20 starts per d on rqa seed 1

```python
import numpy as np, time
from movement_lab import train_map, links, dist, top_vectors, unit_rows, GROUPS, score

def cap_kmeans(U, k, seed, double_idx, starts=20):
    n=len(U); caps=np.full(k,int(np.ceil(n/k)),dtype=int); caps[double_idx]=int(np.ceil(2*n/k))
    best=(np.inf,None,None)
    for s in range(starts):
        rng=np.random.default_rng(seed*10000+double_idx*100+s)
        C=U[[rng.integers(n)]]
        while len(C)<k:
            d2=((U[:,None]-C[None])**2).sum(2).min(1); tot=d2.sum()
            C=np.vstack([C,U[rng.choice(n,p=d2/tot) if tot>0 else rng.integers(n)]])
        lab=None
        for _ in range(30):
            d=np.sqrt(((U[:,None]-C[None])**2).sum(2)); order=np.argsort(d,axis=1)
            margin=d[np.arange(n),order[:,1]]-d[np.arange(n),order[:,0]]
            rem=caps.copy(); new=np.empty(n,dtype=int)
            for i in np.argsort(-margin,kind='stable'):
                for j in order[i]:
                    if rem[j]>0: new[i]=j; rem[j]-=1; break
                else: new[i]=order[i,0]
            if lab is not None and np.array_equal(new,lab): lab=new; break
            lab=new; C=np.stack([U[lab==j].mean(0) if (lab==j).any() else C[j] for j in range(k)])
        cost=((U-C[lab])**2).sum()
        if cost<best[0]: best=(cost,lab,C)
    return best[1],best[2]

def vote_links_cap(Ztr,Zte,seed,maps=20,size=7,passes=200):
    S,T=np.zeros((len(Ztr),len(Ztr))),np.zeros((len(Zte),len(Ztr)))
    for i in range(maps):
        W=train_map(Ztr,1000*seed+i,size,passes=passes); a,b=dist(Ztr,W).argmin(1),dist(Zte,W).argmin(1)
        C=links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W))); d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/maps; T+=Q[np.ix_(b,a)]/maps
    w,U,d=top_vectors(S,GROUPS); Uu=unit_rows(U); best=None
    for dbl in range(GROUPS):
        lab,centres=cap_kmeans(Uu,GROUPS,seed,dbl,starts=20)
        cost=((Uu-centres[lab])**2).sum()
        if best is None or cost<best[0]: best=(cost,lab,centres)
    _,lab,centres=best
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d@U/w)
    return lab,((V[:,None]-centres[None])**2).sum(2).argmin(1)
def cluster(Ztr,Zte,seed):
    return vote_links_cap(np.clip(Ztr,-2,2),np.clip(Zte,-2,2),seed,maps=20,size=7,passes=200)
t0=time.time(); print(score(cluster,sets=("rqa",),seeds=(1,),jobs=4)); print("elapsed",time.time()-t0)

```

```
script: scripts/step03.py
exit code: 0   time: 1.64 s
--- stdout ---
{'rqa': 0.7986111111111112, 'mean': 0.7986111111111112}
elapsed 1.568535566329956

```

## run_python Compare new vs baseline on autocorr seed 1

```python
import numpy as np, time
from movement_lab import train_map, links, dist, top_vectors, unit_rows, GROUPS, score, vote_links
# reuse cap version by exec of previous? simpler: import scripts/step03? It runs score on import. Instead redefine compactly via loading file? 
# Define cap_kmeans and vote_links_cap copied from step03 by reading file and exec up to def cluster
src=open('scripts/step03.py').read().split('def cluster')[0]
exec(src)
def cluster_new(Ztr,Zte,seed):
    return vote_links_cap(np.clip(Ztr,-2,2),np.clip(Zte,-2,2),seed,maps=20,size=7,passes=200)
def cluster_base(Ztr,Zte,seed):
    return vote_links(np.clip(Ztr,-2,2),np.clip(Zte,-2,2),seed,maps=20,size=7,passes=200)
print("new autocorr", score(cluster_new, sets=("autocorr",), seeds=(1,), jobs=4))
print("base autocorr", score(cluster_base, sets=("autocorr",), seeds=(1,), jobs=4))

```

```
script: scripts/step04.py
exit code: 0   time: 2.4 s
--- stdout ---
new autocorr {'autocorr': 0.9652777777777778, 'mean': 0.9652777777777778}
base autocorr {'autocorr': 0.9652777777777778, 'mean': 0.9652777777777778}

```

## score Capacity-constrained spectral k-means: try double-sized cluster d=0..6, greedy margin assignment with caps, keep lowest SSE

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, GROUPS


def _cap_kmeans(U, k, seed, double_idx, starts=20):
    n = len(U)
    caps = np.full(k, int(np.ceil(n / k)), dtype=int)
    caps[double_idx] = int(np.ceil(2 * n / k))
    best = (np.inf, None, None)
    for s in range(starts):
        rng = np.random.default_rng(seed * 10000 + double_idx * 100 + s)
        C = U[[rng.integers(n)]]
        while len(C) < k:
            d2 = ((U[:, None] - C[None]) ** 2).sum(2).min(1)
            tot = d2.sum()
            C = np.vstack([C, U[rng.choice(n, p=d2 / tot) if tot > 0 else rng.integers(n)]])
        lab = None
        for _ in range(30):
            d = np.sqrt(((U[:, None] - C[None]) ** 2).sum(2))
            order = np.argsort(d, axis=1)
            margin = d[np.arange(n), order[:, 1]] - d[np.arange(n), order[:, 0]]
            rem = caps.copy()
            new = np.empty(n, dtype=int)
            for i in np.argsort(-margin, kind="stable"):
                for j in order[i]:
                    if rem[j] > 0:
                        new[i] = j
                        rem[j] -= 1
                        break
                else:
                    new[i] = order[i, 0]
            if lab is not None and np.array_equal(new, lab):
                lab = new
                break
            lab = new
            C = np.stack([U[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        cost = ((U - C[lab]) ** 2).sum()
        if cost < best[0]:
            best = (cost, lab, C)
    return best[1], best[2]


def _vote_links_cap(Ztr, Zte, seed, maps=20, size=7, passes=200):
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
    Uu = unit_rows(U)
    best = None
    for dbl in range(GROUPS):
        lab, centres = _cap_kmeans(Uu, GROUPS, seed, dbl, starts=20)
        cost = ((Uu - centres[lab]) ** 2).sum()
        if best is None or cost < best[0]:
            best = (cost, lab, centres)
    _, lab, centres = best
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return _vote_links_cap(Ztr, Zte, seed, maps=20, size=7, passes=200)

```

```
mean 0.8860, best so far 0.8872 on the same seeds: -0.0012 (standard error 0.0020; children better / worse: 6 / 7)
  rqa       0.8084  (-0.0023)
  autocorr  0.9635  (+0.0000)
time 3.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built capacity-constrained spectral k-means inside vote_links: for each double-sized cluster d in 0..6, k-means++ starts (20), greedy assignment by decreasing nearest/second-nearest margin under caps ceil(2n/7) for d and ceil(n/7) for others, centre recomputation, keeping the lowest within-cluster SSE; test rows assigned by nearest centre as before. Local checks: rqa seed 1 0.7986 vs baseline 0.8056, autocorr seed 1 identical (0.9653). Full score: mean 0.8860 vs best 0.8872 (-0.0012), rqa 0.8084 (-0.0023), autocorr 0.9635 (0.0000) — no meaningful improvement, so the idea is not a win and was not rescued. guess: the SSE-optimal capacity run often picks a double cap that does not correspond to crawling, so the constraint mainly redistributes error rather than absorbing both crawling halves into one group.
