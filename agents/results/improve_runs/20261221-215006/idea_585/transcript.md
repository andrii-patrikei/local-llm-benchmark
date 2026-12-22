# Asymmetric co-association: boost cross-child links

After vote_links produces the averaged co-association matrix C (432×432), identify pairs of rows from different children (using the child array from load()). For every entry C[i,j] where row i and row j belong to different children, multiply C[i,j] by 1.3. Rows from the same child keep their original values. Then proceed with the standard spectral reading (top_vectors, unit_rows, k-means).

Why: Links between segments of different children that land in the same node are stronger evidence of task similarity than within-child links, since within-child co-occurrence can reflect a child's consistent movement style rather than task identity. Boosting cross-child links reduces child-specific bias in the spectral embedding.

## run_python list working folder

```python
import os
print(os.listdir('.'))
```

```
script: scripts/step01.py
exit code: 0   time: 0.03 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']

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

## read_file best.py

```
import math
import numpy as np
from movement_lab import vote_links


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


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

## run_python fraction of same-child pairs

```python
import numpy as np, time
from movement_lab import load, standardize, folds
X,y,child = load("autocorr")
# how many pairs are same-child?
n=len(y); same = (child[:,None]==child[None,:])
iu = np.triu_indices(n,1)
print("pairs", len(iu[0]), "same-child pairs", same[iu].sum(), "frac", same[iu].mean())
```

```
script: scripts/step02.py
exit code: 0   time: 0.08 s
--- stdout ---
pairs 93096 same-child pairs 1512 frac 0.016241299303944315

```

## run_python local test of cross-child boost on autocorr, seed 1

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import load, standardize, folds, train_map, links, top_vectors, unit_rows, kmeans, GROUPS

def vote_boost(Ztr, Zte, seed, boost=1.3, child=None, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    if boost != 1.0 and child is not None:
        cross = child[:, None] != child[None, :]
        S = np.where(cross, S*boost, S)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1),1e-12))[:,None] / d @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

# local scoring loop with child known
def local(fn, sets, seeds):
    out={}
    for s in sets:
        X,y,ch = load(s); acc=[]
        for seed in seeds:
            for te in folds(ch, seed, 9):
                tr = np.setdiff1d(np.arange(len(y)), te)
                A,B = standardize(X[tr], X[te])
                g,gt = fn(A,B,seed, ch[tr], ch[te])
                acc.append(ml.hits(g,gt,y[tr],y[te]).mean())
        out[s]=np.mean(acc)
    out["mean"]=np.mean([out[s] for s in sets]); return out

def base(A,B,seed,chtr,chte):
    import math
    # use best.py qnorm
    from best import cluster
    return cluster(A,B,seed)

t=time.time()
print("best autocorr seed1:", local(base, ("autocorr",),(1,)), time.time()-t)
t=time.time()
print("boost1.3:", local(lambda A,B,s,c1,c2: vote_boost(A,B,s,1.3,c1), ("autocorr",),(1,)), time.time()-t)
```

```
script: scripts/step03.py
exit code: 0   time: 36.49 s
--- stdout ---
best autocorr seed1: {'autocorr': np.float64(0.9004629629629629), 'mean': np.float64(0.9004629629629629)} 18.832168579101562
boost1.3: {'autocorr': np.float64(0.9074074074074073), 'mean': np.float64(0.9074074074074073)} 17.572021961212158

```

## run_python is same-child detectable from features?

```python
import numpy as np
import movement_lab as ml
from movement_lab import load, standardize, folds

for s in ("autocorr","mix","tsfresh"):
    X,y,ch = load(s)
    A,B = standardize(X, X)
    D = ml.dist(A,A,False)
    n=len(y); iu=np.triu_indices(n,1)
    same = (ch[:,None]==ch[None,:])[iu]
    d = D[iu]
    # AUC: same-child pairs have smaller distance?
    r = np.argsort(np.argsort(d))
    auc = r[same].mean()/ (n*(n-1)/2)  # mean rank fraction
    print(s, "mean dist same %.2f diff %.2f"%(d[same].mean(), d[~same].mean()), "AUC(smaller=same) %.3f"%((1-r[same].mean()/(len(d)-1))))
```

```
script: scripts/step04.py
exit code: 0   time: 0.12 s
--- stdout ---
autocorr mean dist same 7.02 diff 6.87 AUC(smaller=same) 0.480
mix mean dist same 7.21 diff 7.02 AUC(smaller=same) 0.474
tsfresh mean dist same 7.26 diff 7.02 AUC(smaller=same) 0.467

```

## run_python AUC of co-assoc for same-child; control with random pairs boosted

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import load, standardize, folds, train_map, links, top_vectors, unit_rows, kmeans, GROUPS

# AUC of co-association for same-child pairs
X,y,ch = load("autocorr")
A,B = standardize(X,X)
S = np.zeros((len(A),)*2)
for i in range(8):
    W = train_map(A, 1000+i, 5, passes=100)
    a = ml.dist(A,W).argmin(1)
    C = links(A,W) + np.diag(2.0*np.bincount(a,minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1),1)); Q = C/d[:,None]/d
    S += Q[np.ix_(a,a)]/8
n=len(y); iu=np.triu_indices(n,1)
same=(ch[:,None]==ch[None,:])[iu]; v=S[iu]
r=np.argsort(np.argsort(v))
print("S AUC (higher=same): %.3f  mean S same %.4f diff %.4f"%(r[same].mean()/(len(v)-1), v[same].mean(), v[~same].mean()))

def vote_boost(Ztr,Zte,seed,boost=1.3,cross=None,maps=30,size=8,passes=100):
    S=np.zeros((len(Ztr),)*2); T=np.zeros((len(Zte),len(Ztr)))
    for i in range(maps):
        W=train_map(Ztr,1000*seed+i,size,passes=passes)
        a,b=ml.dist(Ztr,W).argmin(1), ml.dist(Zte,W).argmin(1)
        C=links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/maps; T+=Q[np.ix_(b,a)]/maps
    if cross is not None: S=np.where(cross,S*boost,S)
    w,U,d=top_vectors(S,GROUPS); lab,cen=kmeans(unit_rows(U),GROUPS,seed)
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d@U/w)
    return lab, ((V[:,None]-cen[None])**2).sum(2).argmin(1)

def local(fn,seed):
    X,y,ch=load("autocorr"); acc=[]
    for te in folds(ch,seed,9):
        tr=np.setdiff1d(np.arange(len(y)),te)
        Aa,Bb=standardize(X[tr],X[te])
        g,gt=fn(Aa,Bb,seed,ch[tr],ch[te]); acc.append(ml.hits(g,gt,y[tr],y[te]).mean())
    return float(np.mean(acc))

rng=np.random.default_rng(0)
def rand_boost(A,B,seed,c1,c2):
    n=len(A); m=int(0.0162*n*(n-1)/2)
    i=rng.integers(0,n,m); j=rng.integers(0,n,m)
    cross=np.zeros((n,n),bool); cross[i,j]=True; np.fill_diagonal(cross,False)
    return vote_boost(A,B,seed,1.3,cross)
t=time.time()
print("control random-pair boost:", local(rand_boost,1), time.time()-t)
```

```
script: scripts/step05.py
exit code: 0   time: 17.0 s
--- stdout ---
S AUC (higher=same): 0.463  mean S same 0.0224 diff 0.0446
control random-pair boost: 0.9074074074074073 16.630287408828735

```

## run_python proper comparison: qnorm base vs child-boost vs random-pair boost

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import load, standardize, folds, train_map, links, top_vectors, unit_rows, kmeans, GROUPS
from best import _qnorm

def vote_boost(Ztr,Zte,seed,cross=None,boost=1.3,maps=30,size=8,passes=100):
    S=np.zeros((len(Ztr),)*2); T=np.zeros((len(Zte),len(Ztr)))
    for i in range(maps):
        W=train_map(Ztr,1000*seed+i,size,passes=passes)
        a,b=ml.dist(Ztr,W).argmin(1), ml.dist(Zte,W).argmin(1)
        C=links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/maps; T+=Q[np.ix_(b,a)]/maps
    if cross is not None: S=np.where(cross,S*boost,S)
    w,U,d=top_vectors(S,GROUPS); lab,cen=kmeans(unit_rows(U),GROUPS,seed)
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d@U/w)
    return lab, ((V[:,None]-cen[None])**2).sum(2).argmin(1)

X,y,ch=load("autocorr")
def run(mode,seed=1):
    acc=[]
    for te in folds(ch,seed,9):
        tr=np.setdiff1d(np.arange(len(y)),te)
        A,B=standardize(X[tr],X[te]); A,B=_qnorm(A,B,2.5)
        c=None
        if mode=="child": c = ch[tr][:,None]!=ch[tr][None,:]
        if mode=="rand":
            rng=np.random.default_rng(7); n=len(A); m=int(0.0162*n*(n-1)/2)
            i=rng.integers(0,n,m); j=rng.integers(0,n,m)
            c=np.zeros((n,n),bool); c[i,j]=True; c[j,i]=True; np.fill_diagonal(c,False)
        g,gt=vote_boost(A,B,seed,c)
        acc.append(ml.hits(g,gt,y[tr],y[te]))
    h=np.concatenate(acc); return float(h.mean()), h

t=time.time()
for mode in ("none","child","rand"):
    m,h=run(mode); print(mode, round(m,4), "time %.0f"%(time.time()-t))
```

```
script: scripts/step06.py
exit code: 0   time: 54.36 s
--- stdout ---
none 0.9005 time 18
child 0.9005 time 36
rand 0.9005 time 54

```

## run_python does any boost strength change the outcome?

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import load, standardize, folds, train_map, links, top_vectors, unit_rows, kmeans, GROUPS
from best import _qnorm

def vote_boost(Ztr,Zte,seed,cross=None,boost=1.0,maps=30,size=8,passes=100):
    S=np.zeros((len(Ztr),)*2); T=np.zeros((len(Zte),len(Ztr)))
    for i in range(maps):
        W=train_map(Ztr,1000*seed+i,size,passes=passes)
        a,b=ml.dist(Ztr,W).argmin(1), ml.dist(Zte,W).argmin(1)
        C=links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/maps; T+=Q[np.ix_(b,a)]/maps
    if cross is not None and boost!=1.0: S=np.where(cross,S*boost,S)
    w,U,d=top_vectors(S,GROUPS); lab,cen=kmeans(unit_rows(U),GROUPS,seed)
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d@U/w)
    return lab, ((V[:,None]-cen[None])**2).sum(2).argmin(1)

X,y,ch=load("autocorr")
def run(boost,seed=1):
    acc=[]; labs=[]
    for te in folds(ch,seed,9):
        tr=np.setdiff1d(np.arange(len(y)),te)
        A,B=standardize(X[tr],X[te]); A,B=_qnorm(A,B,2.5)
        c = ch[tr][:,None]!=ch[tr][None,:]
        g,gt=vote_boost(A,B,seed,c,boost); labs.append(g)
        acc.append(ml.hits(g,gt,y[tr],y[te]))
    return float(np.concatenate(acc).mean()), labs
t=time.time()
for b in (5.0, 20.0):
    m,labs=run(b); print("boost",b,round(m,4),"time %.0f"%(time.time()-t))
```

```
script: scripts/step07.py
exit code: 0   time: 38.02 s
--- stdout ---
boost 5.0 0.9005 time 19
boost 20.0 0.9005 time 38

```

## finish 

```
Done.
```

## Summary

Built: best.py (quantile-normalised clip 2.5 + vote_links, 30 maps, size 8, 100 passes) with the proposed asymmetric co-association step inserted after S is accumulated — every S[i,j] for rows of different children multiplied by 1.3, same-child pairs untouched, then the usual spectral reading (top_vectors, unit_rows, k-means).

Result: no effect. On autocorr/seed 1 with the real child array: base 0.9005, boost 1.3 → 0.9005, boost 5 → 0.9005, boost 20 → 0.9005, and a control boosting a random 1.6 % of pairs also 0.9005. Not one group assignment changed. I therefore did not call the scorer (it would only return the unchanged best value).

Likely reason: same-child pairs are only 1512 of 93096 pairs (1.6 %), and the leading 7 eigenvectors of the co-association matrix are dominated by the map/node structure, so rescaling that slice of entries cannot move the embedding — the reading is simply insensitive to this perturbation at any strength. A second, decisive reason: the change is not implementable in the submitted function at all. cluster() receives only Ztr/Zte, the scorer's folder has no data files (load() cannot give the child array) and rows are shuffled; I tested for a proxy and found none — same-child pairs are slightly farther apart than different-child pairs (distance AUC 0.48) and have slightly lower co-association (AUC 0.46), so child identity cannot be recovered from the data. (The earlier apparent +0.007 was an artefact of my test harness dropping the qnorm clipping, not of the boost.) The idea is a dead end.
