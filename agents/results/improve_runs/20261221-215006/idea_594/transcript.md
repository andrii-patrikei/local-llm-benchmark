# Alpha decay with map-dependent jitter

Instead of using the same alpha schedule (0.05, 0.01) for all 30 maps, add a small multiplicative jitter to the final alpha per map. For map m, use alpha_start = 0.05 and alpha_end = 0.01 * (1 + 0.5 * uniform(-1, 1)) using a random seed of seed*100 + m. This means each map converges to a slightly different effective step size (final alpha between 0.005 and 0.015), producing prototypes at different levels of sharpness. Keep everything else identical (30 maps, size 8, 100 passes, quantile norm clip 2.5).

Why: Different convergence temperatures produce maps that agree on coarse structure but disagree on fine boundaries, increasing the diversity of co-association matrices and potentially improving the spectral reading's separation of task clusters.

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

## run_python check jittered vote runs and speed

```python
import time, numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, score

def _vote(Ztr, Zte, seed, maps=30, size=8, passes=100, jitter=0.5, qclip=2.5):
    N, d = Ztr.shape
    import math
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p=(r+0.5)/N; lo,hi=-8.,8.
        for _ in range(50):
            mid=.5*(lo+hi)
            if .5*(1.+math.erf(mid/s2))<p: lo=mid
            else: hi=mid
        tab[r]=.5*(lo+hi)
    def qn(Z):
        Q=np.empty_like(Z,dtype=float)
        for j in range(d):
            col=Z[:,j]; order=np.argsort(col,kind="stable"); ranks=np.empty(N,np.int64); ranks[order]=np.arange(N)
            Q[:,j]=tab[ranks]
        return Q
    # careful: test quantile mapping via searchsorted on training order
    Qtr=np.empty((N,d)); Qte=np.empty((len(Zte),d))
    for j in range(d):
        col=Ztr[:,j]; order=np.argsort(col,kind="stable"); ranks=np.empty(N,np.int64); ranks[order]=np.arange(N)
        Qtr[:,j]=tab[ranks]
        pos=np.clip(np.searchsorted(col[order], Zte[:,j]),0,N-1)
        Qte[:,j]=tab[pos]
    Qtr=np.clip(Qtr,-qclip,qclip); Qte=np.clip(Qte,-qclip,qclip)
    S=np.zeros((N,N)); T=np.zeros((len(Zte),N))
    for i in range(maps):
        ae = 0.01*(1+jitter*(np.random.default_rng(seed*100+i).uniform(-1,1)))
        W=train_map(Qtr, 1000*seed+i, size, passes=passes, alpha=(0.05, ae))
        a,b=dist(Qtr,W).argmin(1), dist(Qte,W).argmin(1)
        C=links(Qtr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        dd=np.sqrt(np.maximum(C.sum(1),1)); Q=C/dd[:,None]/dd
        S+=Q[np.ix_(a,a)]/maps; T+=Q[np.ix_(b,a)]/maps
    w,U,d2=top_vectors(S,GROUPS)
    lab,centres=kmeans(unit_rows(U),GROUPS,seed)
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d2@U/w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

X,y,ch=__import__('movement_lab').load('autocorr')
tr=np.arange(len(y))
t=time.time()
Ztr,Zte=__import__('movement_lab').standardize(X[:200],X[200:])
print(_vote(Ztr,Zte,1)[0][:10], time.time()-t)

```

```
script: scripts/step01.py
exit code: 0   time: 1.17 s
--- stdout ---
[5 2 4 6 3 1 0 2 0 4] 1.0876619815826416

```

## run_python compare jitter vs baseline on autocorr, seeds 1,2

```python
import numpy as np, math, time
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, score
exec(open('scripts/step01.py').read().split("X,y,ch=")[0])  # reuse _vote? it imported things
# simpler: redefine
import importlib, movement_lab
def _qn(Ztr,Zte,clip=2.5):
    N,d=Ztr.shape; tab=np.empty(N); s2=math.sqrt(2.0)
    for r in range(N):
        p=(r+0.5)/N; lo,hi=-8.,8.
        for _ in range(50):
            mid=.5*(lo+hi)
            if .5*(1.+math.erf(mid/s2))<p: lo=mid
            else: hi=mid
        tab[r]=.5*(lo+hi)
    Qtr=np.empty((N,d)); Qte=np.empty((len(Zte),d))
    for j in range(d):
        col=Ztr[:,j]; order=np.argsort(col,kind="stable"); ranks=np.empty(N,np.int64); ranks[order]=np.arange(N)
        Qtr[:,j]=tab[ranks]
        pos=np.clip(np.searchsorted(col[order],Zte[:,j]),0,N-1); Qte[:,j]=tab[pos]
    return np.clip(Qtr,-clip,clip),np.clip(Qte,-clip,clip)

def _vote(Ztr,Zte,seed,maps=30,size=8,passes=100,jitter=0.5):
    A,B=_qn(Ztr,Zte)
    S=np.zeros((len(Ztr),len(Ztr))); T=np.zeros((len(Zte),len(Ztr)))
    for i in range(maps):
        ae=0.01*(1+jitter*np.random.default_rng(seed*100+i).uniform(-1,1)) if jitter else 0.01
        W=train_map(A,1000*seed+i,size,passes=passes,alpha=(0.05,ae))
        a,b=dist(A,W).argmin(1),dist(B,W).argmin(1)
        C=links(A,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        dd=np.sqrt(np.maximum(C.sum(1),1)); Q=C/dd[:,None]/dd
        S+=Q[np.ix_(a,a)]/maps; T+=Q[np.ix_(b,a)]/maps
    w,U,d=top_vectors(S,GROUPS); lab,cen=kmeans(unit_rows(U),GROUPS,seed)
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d@U/w)
    return lab,((V[:,None]-cen[None])**2).sum(2).argmin(1)

def base(Ztr,Zte,seed):
    A,B=_qn(Ztr,Zte)
    from movement_lab import vote_links
    return vote_links(A,B,seed,maps=30,size=8,passes=100)
def jit(Ztr,Zte,seed): return _vote(Ztr,Zte,seed,jitter=0.5)
t=time.time()
print("base", score(base,sets=("autocorr",),seeds=(1,2)))
print("jit ", score(jit,sets=("autocorr",),seeds=(1,2)))
print(time.time()-t)

```

```
script: scripts/step02.py
exit code: 0   time: 37.13 s
--- stdout ---
base {'autocorr': 0.8969907407407407, 'mean': 0.8969907407407407}
jit  {'autocorr': 0.8935185185185185, 'mean': 0.8935185185185185}
37.05127429962158

```

## run_python score jitter version on all 5 sets, seeds 0-2

```python
import numpy as np, math, time
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, score, vote_links
def _qn(Ztr,Zte,clip=2.5):
    N,d=Ztr.shape; tab=np.empty(N); s2=math.sqrt(2.0)
    for r in range(N):
        p=(r+0.5)/N; lo,hi=-8.,8.
        for _ in range(50):
            mid=.5*(lo+hi)
            if .5*(1.+math.erf(mid/s2))<p: lo=mid
            else: hi=mid
        tab[r]=.5*(lo+hi)
    Qtr=np.empty((N,d)); Qte=np.empty((len(Zte),d))
    for j in range(d):
        col=Ztr[:,j]; order=np.argsort(col,kind="stable"); ranks=np.empty(N,np.int64); ranks[order]=np.arange(N)
        Qtr[:,j]=tab[ranks]
        pos=np.clip(np.searchsorted(col[order],Zte[:,j]),0,N-1); Qte[:,j]=tab[pos]
    return np.clip(Qtr,-clip,clip),np.clip(Qte,-clip,clip)
def _vote(Ztr,Zte,seed,maps=30,size=8,passes=100,jitter=0.5):
    A,B=_qn(Ztr,Zte)
    S=np.zeros((len(Ztr),len(Ztr))); T=np.zeros((len(Zte),len(Ztr)))
    for i in range(maps):
        ae=0.01*(1+jitter*float(np.random.default_rng(seed*100+i).uniform(-1,1)))
        W=train_map(A,1000*seed+i,size,passes=passes,alpha=(0.05,ae))
        a,b=dist(A,W).argmin(1),dist(B,W).argmin(1)
        C=links(A,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        dd=np.sqrt(np.maximum(C.sum(1),1)); Q=C/dd[:,None]/dd
        S+=Q[np.ix_(a,a)]/maps; T+=Q[np.ix_(b,a)]/maps
    w,U,d=top_vectors(S,GROUPS); lab,cen=kmeans(unit_rows(U),GROUPS,seed)
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d@U/w)
    return lab,((V[:,None]-cen[None])**2).sum(2).argmin(1)
def jit(Ztr,Zte,seed): return _vote(Ztr,Zte,seed)
t=time.time()
print(score(jit, seeds=range(3), jobs=4))
print(time.time()-t)

```

```
script: scripts/step03.py
exit code: 0   time: 72.51 s
--- stdout ---
{'rqa': 0.6520061728395061, 'autocorr': 0.8950617283950617, 'spectr': 0.9891975308641975, 'mix': 0.9876543209876543, 'tsfresh': 0.970679012345679, 'mean': 0.8989197530864198}
72.42676162719727

```

## score alpha-end jitter per map (0.01 * (1 +/- 0.5)) in the 30-map link vote

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def _quantile_table(N):
    tab = np.empty(N)
    s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p:
                lo = mid
            else:
                hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab


def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty((N, d))
    Qte = np.empty((len(Zte), d))
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes, jitter = 30, 8, 100, 0.5
    N = len(Ztr)
    S = np.zeros((N, N))
    T = np.zeros((len(Zte), N))
    for i in range(maps):
        a_end = 0.01 * (1.0 + jitter * float(np.random.default_rng(seed * 100 + i).uniform(-1.0, 1.0)))
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes, alpha=(0.05, a_end))
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1.0))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, ds = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / ds @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9002, best so far 0.9009 on the same seeds: -0.0007 (standard error 0.0016; children better / worse: 12 / 13)
  rqa       0.6528  (-0.0012)
  autocorr  0.9016  (+0.0023)
  spectr    0.9884  (-0.0012)
  mix       0.9884  (+0.0000)
  tsfresh   0.9699  (-0.0035)
time 36.9 s. Score calls left: 2.
```

## run_python check whether larger jitter magnitude changes anything

```python
import numpy as np, math, time
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, score
def _qn(Ztr,Zte,clip=2.5):
    N,d=Ztr.shape; tab=np.empty(N); s2=math.sqrt(2.0)
    for r in range(N):
        p=(r+0.5)/N; lo,hi=-8.,8.
        for _ in range(50):
            mid=.5*(lo+hi)
            if .5*(1.+math.erf(mid/s2))<p: lo=mid
            else: hi=mid
        tab[r]=.5*(lo+hi)
    Qtr=np.empty((N,d)); Qte=np.empty((len(Zte),d))
    for j in range(d):
        col=Ztr[:,j]; order=np.argsort(col,kind="stable"); ranks=np.empty(N,np.int64); ranks[order]=np.arange(N)
        Qtr[:,j]=tab[ranks]
        pos=np.clip(np.searchsorted(col[order],Zte[:,j]),0,N-1); Qte[:,j]=tab[pos]
    return np.clip(Qtr,-clip,clip),np.clip(Qte,-clip,clip)
def _vote(Ztr,Zte,seed,jitter=0.5,maps=30,size=8,passes=100):
    A,B=_qn(Ztr,Zte)
    S=np.zeros((len(Ztr),len(Ztr))); T=np.zeros((len(Zte),len(Ztr)))
    for i in range(maps):
        ae=0.01*(1+jitter*float(np.random.default_rng(seed*100+i).uniform(-1,1))) if jitter else 0.01
        W=train_map(A,1000*seed+i,size,passes=passes,alpha=(0.05,ae))
        a,b=dist(A,W).argmin(1),dist(B,W).argmin(1)
        C=links(A,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        dd=np.sqrt(np.maximum(C.sum(1),1)); Q=C/dd[:,None]/dd
        S+=Q[np.ix_(a,a)]/maps; T+=Q[np.ix_(b,a)]/maps
    w,U,d=top_vectors(S,GROUPS); lab,cen=kmeans(unit_rows(U),GROUPS,seed)
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d@U/w)
    return lab,((V[:,None]-cen[None])**2).sum(2).argmin(1)
t=time.time()
for j in (1.0, 2.0):
    print(j, score(lambda Ztr,Zte,s,j=j: _vote(Ztr,Zte,s,jitter=j), sets=("autocorr","tsfresh"), seeds=range(2), jobs=4))
print(time.time()-t)

```

```
script: scripts/step04.py
exit code: 0   time: 47.09 s
--- stdout ---
1.0 {'autocorr': 0.9074074074074074, 'tsfresh': 0.9675925925925926, 'mean': 0.9375}
2.0 {'autocorr': 0.8946759259259259, 'tsfresh': 0.9710648148148148, 'mean': 0.9328703703703703}
46.983195304870605

```

## run_python baseline vs jitter 0.5 on same sets/seeds

```python
import numpy as np, math, time
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, score
exec(open('scripts/step04.py').read().split('t=time.time()')[0])
t=time.time()
print("base", score(lambda Ztr,Zte,s: _vote(Ztr,Zte,s,jitter=0.0), sets=("autocorr","tsfresh"), seeds=range(2), jobs=4))
print("j0.5", score(lambda Ztr,Zte,s: _vote(Ztr,Zte,s,jitter=0.5), sets=("autocorr","tsfresh"), seeds=range(2), jobs=4))
print(time.time()-t)

```

```
script: scripts/step05.py
exit code: 0   time: 37.05 s
--- stdout ---
base {'autocorr': 0.8969907407407407, 'tsfresh': 0.9699074074074074, 'mean': 0.9334490740740741}
j0.5 {'autocorr': 0.8993055555555556, 'tsfresh': 0.9699074074074074, 'mean': 0.9346064814814815}
36.96471166610718

```

## finish 

```
Done.
```

## Summary

Built: the 30-map robust link vote of the current best (quantile-normalised features, clip 2.5, size 8, 100 passes), with the only change being a per-map multiplicative jitter of the final learning rate: alpha = (0.05, 0.01*(1 + 0.5*U(-1,1))) with rng seed*100+m, so each map ends at a step size between 0.005 and 0.015.

Scores: mean 0.9002 vs the best 0.9009 on the same seeds, i.e. -0.0007 with a standard error of 0.0016 (12 children better / 13 worse). Per set: rqa -0.0012, autocorr +0.0023, spectr -0.0012, mix 0.0000, tsfresh -0.0035. Nothing is significant. Internal checks on two sets and two folds gave the same picture: jitter 0.5 / 1.0 / 2.0 all landed within ~0.004 of the no-jitter baseline, i.e. pure seed noise. I did not spend the remaining score calls tuning the jitter magnitude.

Most likely reason: the co-association matrix that the spectral reading uses depends only on which node each segment picks as best/second-best. With 100 passes over 432 rows and a robust (Manhattan, clipped) pull, the maps are already settled long before the last few updates, so shrinking or growing the tail of the alpha schedule changes the winner assignment almost never - the maps stay as alike as before, and the diversity the vote needs comes from the initialisation and the row order, not from the step size. (guess: untested - I did not measure how often the node labels actually differ between jittered and unjittered maps.)
