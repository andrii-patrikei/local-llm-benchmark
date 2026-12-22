# Larger alpha schedule for map training

Call vote_links with a custom alpha schedule: instead of the default (0.05, 0.01), pass alpha=(0.08, 0.005). This means prototypes move more aggressively early (0.08) and settle more precisely late (0.005), with the same 100 passes. Keep quantile normalization at ±2.5, 30 maps, size 8.

Why: The current best uses the default schedule tuned for general use. A higher initial alpha lets prototypes reach their basin faster within 100 passes, while the smaller final alpha reduces jitter around converged positions, potentially producing cleaner link matrices and better co-association.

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

## run_python check custom-alpha vote_links runs on one set

```python
import numpy as np, time
import movement_lab as ml

def _quantile_table(N):
    import math
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p=(r+0.5)/N; lo,hi=-8.0,8.0
        for _ in range(50):
            mid=0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2))<p: lo=mid
            else: hi=mid
        tab[r]=0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N,d=Ztr.shape; tab=_quantile_table(N)
    Qtr=np.empty_like(Ztr,dtype=float); Qte=np.empty_like(Zte,dtype=float)
    for j in range(d):
        col=Ztr[:,j]; order=np.argsort(col,kind="stable")
        ranks=np.empty(N,dtype=np.int64); ranks[order]=np.arange(N)
        Qtr[:,j]=tab[ranks]
        pos=np.clip(np.searchsorted(col[order],Zte[:,j]),0,N-1)
        Qte[:,j]=tab[pos]
    return np.clip(Qtr,-clip,clip), np.clip(Qte,-clip,clip)

def vote_links_alpha(Ztr, Zte, seed, maps=30, size=8, passes=100, alpha=(0.08,0.005)):
    S=np.zeros((len(Ztr),len(Ztr))); T=np.zeros((len(Zte),len(Ztr)))
    for i in range(maps):
        W=ml.train_map(Ztr,1000*seed+i,size,passes=passes,alpha=alpha)
        a,b=ml.dist(Ztr,W).argmin(1),ml.dist(Zte,W).argmin(1)
        C=ml.links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/maps
        T+=Q[np.ix_(b,a)]/maps
    w,U,d=ml.top_vectors(S,7)
    lab,centres=ml.kmeans(ml.unit_rows(U),7,seed)
    V=ml.unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

def cluster(Ztr,Zte,seed):
    Ztr,Zte=_qnorm(Ztr,Zte,2.5)
    return vote_links_alpha(Ztr,Zte,seed)

X,y,child=ml.load("autocorr")
folds=ml.folds(child,1,k=9)
te=folds[0]; tr=np.setdiff1d(np.arange(len(y)),te)
A,B=ml.standardize(X[tr],X[te])
t0=time.time()
gtr,gte=cluster(A,B,1)
print("time",round(time.time()-t0,1),"groups",len(set(gtr)|set(gte)))
print("acc",ml.hits(gtr,gte,y[tr],y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 2.17 s
--- stdout ---
time 2.1 groups 7
acc 0.9375

```

## run_python placeholder

```python
import numpy as np, time
import movement_lab as ml
exec(open('scripts/step01.py').read().split('X,y,child=')[0])  # reuse helpers? may fail
```

```
script: scripts/step02.py
exit code: 0   time: 0.08 s
--- stdout ---

```

## run_python compare alpha schedules on two sets, few folds

```python
import numpy as np, math, time
import movement_lab as ml

def _qtab(N):
    tab=np.empty(N); s2=math.sqrt(2.0)
    for r in range(N):
        p=(r+0.5)/N; lo,hi=-8.,8.
        for _ in range(50):
            mid=.5*(lo+hi)
            if .5*(1+math.erf(mid/s2))<p: lo=mid
            else: hi=mid
        tab[r]=.5*(lo+hi)
    return tab

def qnorm(Ztr,Zte,clip):
    N,d=Ztr.shape; tab=_qtab(N)
    Qtr=np.empty((N,d)); Qte=np.empty_like(Zte,dtype=float)
    for j in range(d):
        col=Ztr[:,j]; o=np.argsort(col,kind="stable"); rk=np.empty(N,np.int64); rk[o]=np.arange(N)
        Qtr[:,j]=tab[rk]; Qte[:,j]=tab[np.clip(np.searchsorted(col[o],Zte[:,j]),0,N-1)]
    return np.clip(Qtr,-clip,clip),np.clip(Qte,-clip,clip)

def vlink(Ztr,Zte,seed,alpha,maps=30,size=8,passes=100):
    S=np.zeros((len(Ztr),)*2); T=np.zeros((len(Zte),len(Ztr)))
    for i in range(maps):
        W=ml.train_map(Ztr,1000*seed+i,size,passes=passes,alpha=alpha)
        a,b=ml.dist(Ztr,W).argmin(1),ml.dist(Zte,W).argmin(1)
        C=ml.links(Ztr,W)+np.diag(2.*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/maps; T+=Q[np.ix_(b,a)]/maps
    w,U,d=ml.top_vectors(S,7)
    lab,cen=ml.kmeans(ml.unit_rows(U),7,seed)
    V=ml.unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d@U/w)
    return lab,((V[:,None]-cen[None])**2).sum(2).argmin(1)

sets=("autocorr","spectr")
scheds={"default":(0.05,0.01),"idea":(0.08,0.005),
        "high_only":(0.08,0.08),"low":(0.03,0.005),"mild":(0.065,0.008)}
res={k:[] for k in scheds}
for s in sets:
    X,y,ch=ml.load(s)
    for seed in (1,2,3):
        for te in ml.folds(ch,seed,k=9)[:4]:
            tr=np.setdiff1d(np.arange(len(y)),te)
            A,B=qnorm(*ml.standardize(X[tr],X[te]),2.5)
            for name,al in scheds.items():
                res[name].append(ml.hits(*vlink(A,B,seed,al),y[tr],y[te]).mean())
for name in scheds:
    print(name, round(np.mean(res[name]),4))
```

```
script: scripts/step03.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python parallel comparison of alpha schedules

```python
import numpy as np, math
from multiprocessing import get_context
import movement_lab as ml

def _qtab(N):
    tab=np.empty(N); s2=math.sqrt(2.0)
    for r in range(N):
        p=(r+0.5)/N; lo,hi=-8.,8.
        for _ in range(50):
            mid=.5*(lo+hi)
            if .5*(1+math.erf(mid/s2))<p: lo=mid
            else: hi=mid
        tab[r]=.5*(lo+hi)
    return tab

def qnorm(Ztr,Zte,clip):
    N,d=Ztr.shape; tab=_qtab(N)
    Qtr=np.empty((N,d)); Qte=np.empty_like(Zte,dtype=float)
    for j in range(d):
        col=Ztr[:,j]; o=np.argsort(col,kind="stable"); rk=np.empty(N,np.int64); rk[o]=np.arange(N)
        Qtr[:,j]=tab[rk]; Qte[:,j]=tab[np.clip(np.searchsorted(col[o],Zte[:,j]),0,N-1)]
    return np.clip(Qtr,-clip,clip),np.clip(Qte,-clip,clip)

def vlink(Ztr,Zte,seed,alpha,maps=30,size=8,passes=100):
    S=np.zeros((len(Ztr),)*2); T=np.zeros((len(Zte),len(Ztr)))
    for i in range(maps):
        W=ml.train_map(Ztr,1000*seed+i,size,passes=passes,alpha=alpha)
        a,b=ml.dist(Ztr,W).argmin(1),ml.dist(Zte,W).argmin(1)
        C=ml.links(Ztr,W)+np.diag(2.*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/maps; T+=Q[np.ix_(b,a)]/maps
    w,U,d=ml.top_vectors(S,7)
    lab,cen=ml.kmeans(ml.unit_rows(U),7,seed)
    V=ml.unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d@U/w)
    return lab,((V[:,None]-cen[None])**2).sum(2).argmin(1)

DATA={s:ml.load(s) for s in ml.SETS}
SCHED={"default":(0.05,0.01),"idea":(0.08,0.005),"mid":(0.065,0.008)}
parts=[]
for s in ("autocorr","spectr","mix"):
    for seed in (1,2,3):
        for te in ml.folds(DATA[s][2],seed,k=9)[:3]:
            tr=np.setdiff1d(np.arange(len(DATA[s][1])),te)
            A,B=qnorm(*ml.standardize(DATA[s][0][tr],DATA[s][0][te]),2.5)
            for name,al in SCHED.items():
                parts.append((s,name,seed,A,B,tr,te))

def work(p):
    s,name,seed,A,B,tr,te=p
    return (name, ml.hits(*vlink(A,B,seed,SCHED[name]),ml.DATA if False else DATA[s][1][tr],DATA[s][1][te]).mean())

with get_context("fork").Pool(6) as pool:
    out=pool.map(work,parts)
import collections
agg=collections.defaultdict(list)
for name,acc in out: agg[name].append(acc)
for name in SCHED:
    print(name, round(np.mean(agg[name]),4), round(np.std(agg[name]/1),4))
```

```
script: scripts/step04.py
exit code: 1   time: 32.64 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_558/scripts/step04.py", line 58, in <module>
    print(name, round(np.mean(agg[name]),4), round(np.std(agg[name]/1),4))
                                                          ~~~~~~~~~^~
TypeError: unsupported operand type(s) for /: 'list' and 'int'

```

## run_python rerun comparison with fixed reporting

```python
import numpy as np, math, collections
from multiprocessing import get_context
import movement_lab as ml
exec(open('scripts/step04.py').read().split('with get_context')[0])
with get_context("fork").Pool(6) as pool:
    out=pool.map(work,parts)
agg=collections.defaultdict(list)
for name,acc in out: agg[name].append(acc)
for name in SCHED:
    a=np.array(agg[name]); print(name, round(a.mean(),4), round(a.std(),4), len(a))
```

```
script: scripts/step05.py
exit code: 0   time: 32.78 s
--- stdout ---
default 0.9637 0.0522 27
idea 0.9591 0.0599 27
mid 0.9606 0.0568 27

```

## score vote_links with custom alpha=(0.08,0.005), rest unchanged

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
    Qtr = np.empty_like(Ztr, dtype=float)
    Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def _vote_links(Ztr, Zte, seed, alpha, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes, alpha=alpha)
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
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return _vote_links(Ztr, Zte, seed, alpha=(0.08, 0.005))
```

```
mean 0.9009, best so far 0.9009 on the same seeds: +0.0000 (standard error 0.0014; children better / worse: 10 / 12)
  rqa       0.6505  (-0.0035)
  autocorr  0.9005  (+0.0012)
  spectr    0.9896  (+0.0000)
  mix       0.9896  (+0.0012)
  tsfresh   0.9745  (+0.0012)
time 28.7 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the current best (quantile-normalized ±2.5, 30 robust 8x8 maps of 100 passes, link voting + spectral clustering of segments) but with a custom training schedule alpha=(0.08, 0.005) instead of the default (0.05, 0.01), passed through a local re-implementation of vote_links that forwards alpha to train_map. Everything else identical.

Scores: mean accuracy 0.9009, exactly the current best (+0.0000, standard error 0.0014; 10 children better / 12 worse). Per set: rqa -0.0035, autocorr +0.0012, spectr 0.0000, mix +0.0012, tsfresh +0.0012. A local check on three sets over 9 folds x 3 seeds also showed the new schedule slightly below the default (0.9591 vs 0.9637), with a middle schedule (0.065, 0.008) in between.

Conclusion: the larger-then-smaller alpha schedule changes nothing measurable. Reason: with 100 passes over ~350 rows each map is only weakly converged, and the link/voting reading is dominated by which nodes are nearest neighbours, not by the exact prototype positions; the schedule is absorbed by the 30-map averaging. Guess: the earlier high alpha (0.08) also makes prototypes overshoot more in the few late passes, which cancels the gain from the smaller final alpha. I did not keep the change, since it is not better than the default.
