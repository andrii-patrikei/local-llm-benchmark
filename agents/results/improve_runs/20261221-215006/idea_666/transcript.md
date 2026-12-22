# Larger alpha for map diversity

Instead of using the default alpha=(0.05, 0.01), use alpha=(0.15, 0.03) for all 30 maps in the vote_links call. A larger learning rate lets prototypes move more aggressively each pass, so the 30 maps trained from different random initializations explore more distinct local minima, increasing ensemble diversity without changing map size or count.

Why: With only 100 passes the prototypes may not fully converge; a larger alpha makes each map's final node geometry more sensitive to its random initialization, producing more diverse co-association patterns that average into a cleaner signal.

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

## run_python check vote_links signature and source

```python
import time, numpy as np
import movement_lab as ml
X, y, ch = ml.load("autocorr")
Ztr, Zte, ytr, yte = ml.split(X, y, ch, seed=1)
import inspect
print(inspect.signature(ml.vote_links))
print(inspect.getsource(ml.vote_links))
```

```
script: scripts/step01.py
exit code: 1   time: 0.09 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_666/scripts/step01.py", line 4, in <module>
    Ztr, Zte, ytr, yte = ml.split(X, y, ch, seed=1)
                         ^^^^^^^^
AttributeError: module 'movement_lab' has no attribute 'split'

```

## run_python compare default alpha vs (0.15,0.03) on 3 folds of autocorr

```python
import time, math, numpy as np
import movement_lab as ml

def _quantile_table(N):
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
        col=Ztr[:,j]; order=np.argsort(col,kind="stable"); ranks=np.empty(N,dtype=np.int64); ranks[order]=np.arange(N)
        Qtr[:,j]=tab[ranks]
        pos=np.clip(np.searchsorted(col[order],Zte[:,j]),0,N-1); Qte[:,j]=tab[pos]
    return np.clip(Qtr,-clip,clip), np.clip(Qte,-clip,clip)

def vote_alpha(Ztr, Zte, seed, maps=30, size=8, passes=100, alpha=(0.05,0.01)):
    S=np.zeros((len(Ztr),len(Ztr))); T=np.zeros((len(Zte),len(Ztr)))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000*seed+i, size, passes=passes, alpha=alpha)
        a,b = ml.dist(Ztr,W).argmin(1), ml.dist(Zte,W).argmin(1)
        C = ml.links(Ztr,W) + np.diag(2.0*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps
        T += Q[np.ix_(b,a)]/maps
    w,U,d = ml.top_vectors(S,7)
    lab,centres = ml.kmeans(ml.unit_rows(U),7,seed)
    V = ml.unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

X,y,ch = ml.load("autocorr")
folds = ml.folds(ch, 1, k=9)
for te in folds[:3]:
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr,Zte = ml.standardize(X[tr],X[te])
    Ztr,Zte = _qnorm(Ztr,Zte,2.5)
    for name, alpha in [("base",(0.05,0.01)),("big",(0.15,0.03))]:
        t=time.time()
        gtr,gte = vote_alpha(Ztr,Zte,1,alpha=alpha)
        acc = ml.hits(gtr,gte,y[tr],y[te]).mean()
        print(f"fold{name} alpha={name} acc={acc:.3f} groups={len(set(gtr)|set(gte))} time={time.time()-t:.1f}s")
```

```
script: scripts/step02.py
exit code: 0   time: 12.66 s
--- stdout ---
foldbase alpha=base acc=0.938 groups=7 time=2.1s
foldbig alpha=big acc=0.938 groups=7 time=2.1s
foldbase alpha=base acc=0.938 groups=7 time=2.0s
foldbig alpha=big acc=0.917 groups=7 time=2.1s
foldbase alpha=base acc=0.979 groups=7 time=2.0s
foldbig alpha=big acc=0.979 groups=7 time=2.2s

```

## run_python compare alphas over 2 seeds x 9 folds on two sets

```python
import time, math, numpy as np
import movement_lab as ml
exec(open('scripts/step02.py').read().split("X,y,ch = ml.load")[0])  # reuse helpers

def run(setname, seeds):
    X,y,ch = ml.load(setname)
    out = {"base":[], "big":[]}
    for seed in seeds:
        for te in ml.folds(ch, seed, k=9):
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr,Zte = ml.standardize(X[tr],X[te]); Ztr,Zte=_qnorm(Ztr,Zte,2.5)
            for name, alpha in [("base",(0.05,0.01)),("big",(0.15,0.03))]:
                gtr,gte = vote_alpha(Ztr,Zte,seed,alpha=alpha)
                out[name].append(ml.hits(gtr,gte,y[tr],y[te]).mean())
    return {k:np.mean(v) for k,v in out.items()}

for s in ("autocorr","spectr"):
    print(s, run(s,(1,2)))
```

```
script: scripts/step03.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python parallel comparison of alphas on two sets, 3 seeds

```python
import os, multiprocessing as mp, time, math, numpy as np
os.environ["SOM_THREADS"]="4"
import movement_lab as ml

def _quantile_table(N):
    tab=np.empty(N); s2=math.sqrt(2.0)
    for r in range(N):
        p=(r+0.5)/N; lo,hi=-8.0,8.0
        for _ in range(50):
            mid=0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2))<p: lo=mid
            else: hi=mid
        tab[r]=0.5*(lo+hi)
    return tab
def _qnorm(Ztr,Zte,clip):
    N,d=Ztr.shape; tab=_quantile_table(N)
    Qtr=np.empty_like(Ztr,dtype=float); Qte=np.empty_like(Zte,dtype=float)
    for j in range(d):
        col=Ztr[:,j]; order=np.argsort(col,kind="stable"); ranks=np.empty(N,dtype=np.int64); ranks[order]=np.arange(N)
        Qtr[:,j]=tab[ranks]
        pos=np.clip(np.searchsorted(col[order],Zte[:,j]),0,N-1); Qte[:,j]=tab[pos]
    return np.clip(Qtr,-clip,clip), np.clip(Qte,-clip,clip)
def vote_alpha(Ztr,Zte,seed,alpha=(0.05,0.01),maps=30,size=8,passes=100):
    S=np.zeros((len(Ztr),len(Ztr))); T=np.zeros((len(Zte),len(Ztr)))
    for i in range(maps):
        W=ml.train_map(Ztr,1000*seed+i,size,passes=passes,alpha=alpha)
        a,b=ml.dist(Ztr,W).argmin(1),ml.dist(Zte,W).argmin(1)
        C=ml.links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/maps; T+=Q[np.ix_(b,a)]/maps
    w,U,d=ml.top_vectors(S,7); lab,centres=ml.kmeans(ml.unit_rows(U),7,seed)
    V=ml.unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

def make(alpha):
    def cluster(Ztr,Zte,seed):
        Ztr,Zte=_qnorm(Ztr,Zte,2.5)
        return vote_alpha(Ztr,Zte,seed,alpha=alpha)
    return cluster

t=time.time()
base=ml.score(make((0.05,0.01)), sets=("autocorr","spectr"), seeds=range(3), jobs=4)
big=ml.score(make((0.15,0.03)), sets=("autocorr","spectr"), seeds=range(3), jobs=4)
print("base", {k:round(v,4) for k,v in base.items()})
print("big ", {k:round(v,4) for k,v in big.items()})
print("time", time.time()-t)
```

```
script: scripts/step04.py
exit code: 0   time: 59.08 s
--- stdout ---
base {'autocorr': 0.8958, 'spectr': 0.9884, 'mean': 0.9421}
big  {'autocorr': 0.8989, 'spectr': 0.9923, 'mean': 0.9456}
time 58.998520612716675

```

## score Same 30-map vote, alpha=(0.15,0.03) instead of (0.05,0.01)

```python
import math
import os
os.environ.setdefault("SOM_THREADS", "4")
import numpy as np
import movement_lab as ml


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


def _vote(Ztr, Zte, seed, alpha, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes, alpha=alpha)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = ml.top_vectors(S, 7)
    lab, centres = ml.kmeans(ml.unit_rows(U), 7, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return _vote(Ztr, Zte, seed, alpha=(0.15, 0.03))
```

```
mean 0.9014, best so far 0.9009 on the same seeds: +0.0005 (standard error 0.0015; children better / worse: 14 / 11)
  rqa       0.6597  (+0.0058)
  autocorr  0.8981  (-0.0012)
  spectr    0.9907  (+0.0012)
  mix       0.9861  (-0.0023)
  tsfresh   0.9722  (-0.0012)
time 31.0 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: the current best method (quantile-normalised features, clip 2.5, 30 short robust 8x8 maps voting through co-association + spectral clustering), changed only the SOM schedule to alpha=(0.15, 0.03) instead of (0.05, 0.01) for all 30 maps (vote_links does not take alpha, so the voting loop was reproduced locally with the alpha passed to train_map; everything else identical).

Local check first (autocorr+spectr, 3 seeds, parallel): big alpha 0.9456 vs base 0.9421 — +0.0035, consistent but below noise.

Full score (5 sets, 3 seeds): mean 0.9014 vs best 0.9009, +0.0005, standard error 0.0015, children better/worse 14/11. Per set: rqa +0.0058, autocorr -0.0012, spectr +0.0012, mix -0.0023, tsfresh -0.0012. So the change is inside the seed noise; it is not an improvement.

Most likely reason: in train_map the neighbourhood radius already shrinks to zero (rad = r0*(1-f)) over the schedule, so by the end of each map only the winner node moves; raising alpha from 0.05 to 0.15 mostly speeds up the early global ordering phase, and the 30 maps already get their diversity from the different random initialisations (seed 1000*seed+i) rather than from the learning rate. Guess: on the weak rqa set the extra step size slightly helps because the map is more sensitive to its init, but that is one set out of five and not testable as a real effect at this noise level. I did not rescue it with other alphas.
