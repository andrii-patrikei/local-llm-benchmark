# Laplacian-smoothed spectral embedding

After the averaged co-association matrix C is symmetrized to S and degree-normalized as in vote_links, apply one step of graph smoothing before extracting eigenvectors: replace each row S[i,:] with 0.7*S[i,:] + 0.3*mean(S[nearest 5 rows by S[i,:], :],). Then run top_vectors on this smoothed matrix with k=7 as usual.

Why: Border rows between tasks have weak, noisy co-association signals. Averaging their row with the rows most similar to them borrows strength from confident neighbours, sharpening the spectral clusters at exactly the decision boundaries that cause errors.

## run_python list working folder contents

```python
import os
for f in os.listdir('.'):
    print(f, os.path.getsize(f) if os.path.isfile(f) else '')
```

```
script: scripts/step01.py
exit code: 0   time: 0.03 s
--- stdout ---
scripts 
som_core.py 5276
libsom_core.so 23960
movement_lab.py 13929
movement_dev.npz 444075
tmp 
transcript.md 0
best.py 1114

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

## run_python time one smoothed vote_links call and check it runs

```python
import time, numpy as np, math
from movement_lab import load, folds, standardize, hits, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def _smooth(S, k=5, w=0.3, exclude_self=False):
    N = S.shape[0]; out = np.empty_like(S)
    for i in range(N):
        row = S[i]
        if exclude_self:
            idx = np.argsort(-row)[1:k+1]
        else:
            idx = np.argsort(-row)[:k]
        out[i] = (1-w)*row + w*S[idx].mean(0)
    return out

def vote_smooth(Ztr, Zte, seed, maps=30, size=8, passes=100, k=5, w=0.3, exclude_self=False):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    Ss = _smooth(S, k, w, exclude_self)
    w_, U, d = top_vectors(Ss, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w_)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

# quick timing + sanity on autocorr, seed 1, fold 0
X, y, child = load("autocorr")
fl = folds(child, 1, 9)
te = fl[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = vote_smooth(Ztr, Zte, 1)
print("time", round(time.time()-t0,1), "ngroups", len(set(gtr)|set(gte)))
print("acc fold0 autocorr seed1:", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step02.py
exit code: 0   time: 1.96 s
--- stdout ---
time 1.9 ngroups 7
acc fold0 autocorr seed1: 0.9375

```

## run_python compare baseline vs smoothing variants on autocorr seeds 1-2

```python
import time, numpy as np, math
from movement_lab import load, folds, standardize, hits, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p=(r+0.5)/N; lo,hi=-8.0,8.0
        for _ in range(50):
            mid=0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2))<p: lo=mid
            else: hi=mid
        tab[r]=0.5*(lo+hi)
    Qtr=np.empty_like(Ztr,dtype=float); Qte=np.empty_like(Zte,dtype=float)
    for j in range(d):
        col=Ztr[:,j]; order=np.argsort(col,kind="stable")
        ranks=np.empty(N,dtype=np.int64); ranks[order]=np.arange(N)
        Qtr[:,j]=tab[ranks]
        pos=np.clip(np.searchsorted(col[order],Zte[:,j]),0,N-1); Qte[:,j]=tab[pos]
    return np.clip(Qtr,-clip,clip), np.clip(Qte,-clip,clip)

def _smooth(S,k,w,exclude_self):
    N=S.shape[0]; out=np.empty_like(S)
    for i in range(N):
        row=S[i]
        idx=np.argsort(-row)[1:k+1] if exclude_self else np.argsort(-row)[:k]
        out[i]=(1-w)*row+w*S[idx].mean(0)
    return out

def vote_smooth(Ztr,Zte,seed,maps=30,size=8,passes=100,smooth=None):
    S,T=np.zeros((len(Ztr),len(Ztr))),np.zeros((len(Zte),len(Ztr)))
    for i in range(maps):
        W=train_map(Ztr,1000*seed+i,size,passes=passes)
        a,b=dist(Ztr,W).argmin(1),dist(Zte,W).argmin(1)
        C=links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/maps; T+=Q[np.ix_(b,a)]/maps
    Ss=_smooth(S,*smooth) if smooth else S
    w_,U,d=top_vectors(Ss,GROUPS)
    lab,centres=kmeans(unit_rows(U),GROUPS,seed)
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d@U/w_)
    return lab,((V[:,None]-centres[None])**2).sum(2).argmin(1)

variants={
 "base":None,
 "s_w.3_k5_self":(5,0.3,False),
 "s_w.3_k5_noself":(5,0.3,True),
 "s_w.5_k5_noself":(5,0.5,True),
}
for setname in ("autocorr",):
    X,y,child=load(setname)
    for seed in (1,2):
        fl=folds(child,seed,9)
        res={v:[] for v in variants}
        for fi in (0,1,2):
            te=fl[fi]; tr=np.setdiff1d(np.arange(len(y)),te)
            Ztr,Zte=_qnorm(*standardize(X[tr],X[te]),2.5)
            for vname,sm in variants.items():
                gtr,gte=vote_smooth(Ztr,Zte,seed,smooth=sm)
                res[vname].append(hits(gtr,gte,y[tr],y[te]).mean())
        print(setname,"seed",seed,{v:round(np.mean(a),4) for v,a in res.items()})
```

```
script: scripts/step03.py
exit code: 0   time: 46.64 s
--- stdout ---
autocorr seed 1 {'base': np.float64(0.9514), 's_w.3_k5_self': np.float64(0.9514), 's_w.3_k5_noself': np.float64(0.9514), 's_w.5_k5_noself': np.float64(0.9514)}
autocorr seed 2 {'base': np.float64(0.8819), 's_w.3_k5_self': np.float64(0.8889), 's_w.3_k5_noself': np.float64(0.8819), 's_w.5_k5_noself': np.float64(0.8889)}

```

## run_python broad comparison base vs two smoothing variants across all 5 sets

```python
import numpy as np, math
from movement_lab import load, folds, standardize, hits, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

def _qnorm(Ztr,Zte,clip):
    N,d=Ztr.shape; tab=np.empty(N); s2=math.sqrt(2.0)
    for r in range(N):
        p=(r+0.5)/N; lo,hi=-8.0,8.0
        for _ in range(50):
            mid=0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2))<p: lo=mid
            else: hi=mid
        tab[r]=0.5*(lo+hi)
    Qtr=np.empty_like(Ztr,dtype=float); Qte=np.empty_like(Zte,dtype=float)
    for j in range(d):
        col=Ztr[:,j]; order=np.argsort(col,kind="stable")
        ranks=np.empty(N,dtype=np.int64); ranks[order]=np.arange(N)
        Qtr[:,j]=tab[ranks]
        pos=np.clip(np.searchsorted(col[order],Zte[:,j]),0,N-1); Qte[:,j]=tab[pos]
    return np.clip(Qtr,-clip,clip),np.clip(Qte,-clip,clip)

def _smooth(S,k,w,ex):
    N=S.shape[0]; out=np.empty_like(S)
    for i in range(N):
        row=S[i]; idx=np.argsort(-row)[1:k+1] if ex else np.argsort(-row)[:k]
        out[i]=(1-w)*row+w*S[idx].mean(0)
    return out

def vote_smooth(Ztr,Zte,seed,smooth=None,maps=30,size=8,passes=100):
    S,T=np.zeros((len(Ztr),len(Ztr))),np.zeros((len(Zte),len(Ztr)))
    for i in range(maps):
        W=train_map(Ztr,1000*seed+i,size,passes=passes)
        a,b=dist(Ztr,W).argmin(1),dist(Zte,W).argmin(1)
        C=links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/maps; T+=Q[np.ix_(b,a)]/maps
    Ss=_smooth(S,*smooth) if smooth else S
    w_,U,d=top_vectors(Ss,GROUPS)
    lab,centres=kmeans(unit_rows(U),GROUPS,seed)
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d@U/w_)
    return lab,((V[:,None]-centres[None])**2).sum(2).argmin(1)

variants={"base":None,"self":(5,0.3,False),"noself":(5,0.3,True)}
overall={v:[] for v in variants}
for setname in ("rqa","autocorr","spectr","mix","tsfresh"):
    X,y,child=load(setname)
    acc={v:[] for v in variants}
    for seed in (1,):
        fl=folds(child,seed,9)
        for fi in (0,1,2):
            te=fl[fi]; tr=np.setdiff1d(np.arange(len(y)),te)
            Ztr,Zte=_qnorm(*standardize(X[tr],X[te]),2.5)
            for vn,sm in variants.items():
                gtr,gte=vote_smooth(Ztr,Zte,seed,smooth=sm)
                acc[vn].append(hits(gtr,gte,y[tr],y[te]).mean())
    print(setname,{v:round(np.mean(a),4) for v,a in acc.items()})
    for v in variants: overall[v].append(np.mean(acc[v]))
print("MEAN over sets",{v:round(np.mean(a),4) for v,a in overall.items()})
```

```
script: scripts/step04.py
exit code: 0   time: 89.69 s
--- stdout ---
rqa {'base': np.float64(0.6458), 'self': np.float64(0.6389), 'noself': np.float64(0.6389)}
autocorr {'base': np.float64(0.9514), 'self': np.float64(0.9514), 'noself': np.float64(0.9514)}
spectr {'base': np.float64(0.9931), 'self': np.float64(0.9931), 'noself': np.float64(0.9931)}
mix {'base': np.float64(0.9931), 'self': np.float64(0.9931), 'noself': np.float64(0.9931)}
tsfresh {'base': np.float64(0.9792), 'self': np.float64(0.9792), 'noself': np.float64(0.9792)}
MEAN over sets {'base': np.float64(0.9125), 'self': np.float64(0.9111), 'noself': np.float64(0.9111)}

```

## score Laplacian-smoothed spectral embedding: one row-smoothing step (0.7*S+0.3*mean of 5 nearest rows) before top_vectors, on top of the qnorm vote_links best method.

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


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


def _smooth(S, k=5, w=0.3):
    """One graph-smoothing step: each row blended with its k most-similar rows."""
    N = S.shape[0]
    out = np.empty_like(S)
    for i in range(N):
        row = S[i]
        idx = np.argsort(-row)[:k]
        out[i] = (1.0 - w) * row + w * S[idx].mean(0)
    return out


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    w_, U, d = top_vectors(_smooth(S, 5, 0.3), GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w_)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9009, best so far 0.9009 on the same seeds: +0.0000 (standard error 0.0006; children better / worse: 3 / 3)
  rqa       0.6539  (+0.0000)
  autocorr  0.8993  (+0.0000)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 25.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: kept the current best (quantile-normalized vote_links, maps=30, size=8, passes=100) and added one Laplacian-style row-smoothing step on the training co-association matrix S before extracting eigenvectors — each row replaced by 0.7*S[i,:] + 0.3*mean of its 5 most-similar rows (the literal "nearest 5 by S[i,:]", self included), then top_vectors(k=7) and the usual test projection.

Scores: on the fixed scorer the mean is 0.9009, +0.0000 vs the best (SE 0.0006), children better/worse 3/3 — a complete wash. A local 5-set check (seed 1, 3 folds) showed the same: identical or slightly lower than baseline, and the weak rqa set actually dropped (0.646 -> 0.639). I did not spend further score calls since there was no positive signal.

Most likely reason: the co-association rows are already dominated by same-cluster rows, so each row's 5 most-similar neighbours are mostly rows from its own cluster; averaging with them borrows no new information about the task boundaries and does not sharpen the spectral embedding. It mildly blurs the weak rqa signal but the effect cancels out across sets/seeds, netting zero. (The premise that "border rows" are captured by top-5 nearest co-association is not borne out — guess: border rows' strongest co-associations point within-cluster or to other border rows, not to confident neighbours, so the smoothing has nothing useful to borrow.) Conclusion: this idea does not help; not adopted.
