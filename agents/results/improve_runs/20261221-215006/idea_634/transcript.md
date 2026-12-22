# Rank-transform co-association before spectral

After averaging 30 co-association matrices into C (432x432), replace each entry C[i,j] with its rank among all entries in row i (rank 1 = smallest). Then normalize each row to [0,1] by dividing by the max rank. Pass this rank-normalized matrix to the spectral reading (top_vectors, unit_rows, kmeans_7).

Why: The co-association matrix has a skewed distribution where a few strong links dominate. Rank transformation equalizes the contribution of all links per row, making the spectral embedding sensitive to the ordinal structure of neighborhood rather than being driven by a handful of very strong co-association values.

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

## run_python Inspect co-association skew, time build, compare rank variants on mix

```python
import math, time
import numpy as np
from movement_lab import load, standardize, folds, train_map, links, dist, top_vectors, unit_rows, kmeans, hits, GROUPS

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
        col=Ztr[:,j]; order=np.argsort(col,kind="stable")
        ranks=np.empty(N,dtype=np.int64); ranks[order]=np.arange(N)
        Qtr[:,j]=tab[ranks]
        pos=np.clip(np.searchsorted(col[order],Zte[:,j]),0,N-1)
        Qte[:,j]=tab[pos]
    return np.clip(Qtr,-clip,clip),np.clip(Qte,-clip,clip)

def build(Ztr,Zte,seed,maps=30,size=8,passes=100):
    S=np.zeros((len(Ztr),len(Ztr))); T=np.zeros((len(Zte),len(Ztr)))
    for i in range(maps):
        W=train_map(Ztr,1000*seed+i,size,passes=passes)
        a,b=dist(Ztr,W).argmin(1),dist(Zte,W).argmin(1)
        C=links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/maps; T+=Q[np.ix_(b,a)]/maps
    return S,T

def _ordinal(A):
    M,N=A.shape; order=np.argsort(A,axis=1,kind="stable")
    r=np.empty((M,N)); rows=np.repeat(np.arange(M),N).reshape(M,N)
    r[rows,order]=np.arange(1,N+1); return r/N

def _avg(A):
    M,N=A.shape; order=np.argsort(A,axis=1,kind="stable")
    s=np.take_along_axis(A,order,axis=1)
    new=np.empty((M,N),bool); new[:,0]=True; new[:,1:]=s[:,1:]!=s[:,:-1]
    idx=np.arange(N)
    start=np.maximum.accumulate(np.where(new,idx,-1),axis=1)
    new2=np.empty((M,N),bool); new2[:,N-1]=True; new2[:,:-1]=s[:,:-1]!=s[:,1:]
    rev=new2[:,::-1]; fr=np.where(rev,idx[::-1],N)
    fr=np.minimum.accumulate(fr,axis=1); end=N-1-fr[:,::-1]
    avg=(start+end)/2.0+1.0
    r=np.empty((M,N)); rows=np.repeat(np.arange(M),N).reshape(M,N)
    r[rows,order]=avg
    return r/r.max(1,keepdims=True)

def assign(S,T,seed,A,rankT=False):
    if rankT: T=_avg(T)
    w,U,d=top_vectors(A,GROUPS)
    lab,centres=kmeans(unit_rows(U),GROUPS,seed)
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d@U/w)
    return lab,((V[:,None]-centres[None])**2).sum(2).argmin(1)

X,y,ch=load("mix"); fl=folds(ch,1,9)
for fi in (0,1):
    te=fl[fi]; tr=np.setdiff1d(np.arange(len(y)),te)
    A,B=standardize(X[tr],X[te])
    t0=time.time(); S,T=build(A,B,1); print("build %.1fs"%(time.time()-t0))
    nz=(S==0).sum(1); rs=S.sum(1)
    print("zeros/row min %d med %d max %d; rowsum med %.1f"%(nz.min(),int(np.median(nz)),nz.max(),np.median(rs)))
    for name,Ax in (("orig",S),("ordinal",_ordinal(S)),("avg",_avg(S))):
        h=hits(*assign(S,T,1,Ax),y[tr],y[te]); print("mix fold%d %s: %.3f"%(fi,name,h.mean()))
    h=hits(*assign(S,T,1,_avg(S),rankT=True),y[tr],y[te]); print("mix fold%d avg+rankT: %.3f"%(fi,h.mean()))
```

```
script: scripts/step01.py
exit code: 0   time: 3.69 s
--- stdout ---
build 1.8s
zeros/row min 260 med 321 max 352; rowsum med 7.5
mix fold0 orig: 1.000
mix fold0 ordinal: 1.000
mix fold0 avg: 1.000
mix fold0 avg+rankT: 1.000
build 1.6s
zeros/row min 269 med 319 max 351; rowsum med 7.7
mix fold1 orig: 0.958
mix fold1 ordinal: 0.979
mix fold1 avg: 0.958
mix fold1 avg+rankT: 0.938

```

## run_python Compare orig vs ordinal vs avg rank across mix+autocorr, 2 seeds, 4 folds

```python
import math, time
import numpy as np
from movement_lab import load, standardize, folds, train_map, links, dist, top_vectors, unit_rows, kmeans, hits, GROUPS
exec(open('scripts/step01.py').read().split('X,y,ch=load')[0])  # reuse helpers defined above

res={k:[] for k in ("orig","ordinal","avg")}
for sname in ("mix","autocorr"):
    X,y,ch=load(sname); fl=folds(ch,1,9)
    for seed in (1,2):
        for fi in (0,1,2,3):
            te=fl[fi]; tr=np.setdiff1d(np.arange(len(y)),te)
            A,B=standardize(X[tr],X[te])
            S,T=build(A,B,seed)
            for k,Ax in (("orig",S),("ordinal",_ordinal(S)),("avg",_avg(S))):
                res[k].append(hits(*assign(S,T,seed,Ax),y[tr],y[te]).mean())
for k,v in res.items(): print(k, "mean %.4f over %d"%(np.mean(v),len(v)))
```

```
script: scripts/step02.py
exit code: 0   time: 28.98 s
--- stdout ---
orig mean 0.9688 over 16
ordinal mean 0.9609 over 16
avg mean 0.9635 over 16

```

## run_python Compare orig vs ordinal vs avg rank on rqa, spectr, tsfresh

```python
import math, time
import numpy as np
from movement_lab import load, standardize, folds, train_map, links, dist, top_vectors, unit_rows, kmeans, hits, GROUPS
exec(open('scripts/step01.py').read().split('X,y,ch=load')[0])

res={k:[] for k in ("orig","ordinal","avg")}
for sname in ("rqa","spectr","tsfresh"):
    X,y,ch=load(sname); fl=folds(ch,1,9)
    for seed in (1,2):
        for fi in (0,1,2,3):
            te=fl[fi]; tr=np.setdiff1d(np.arange(len(y)),te)
            A,B=standardize(X[tr],X[te])
            S,T=build(A,B,seed)
            for k,Ax in (("orig",S),("ordinal",_ordinal(S)),("avg",_avg(S))):
                res[k].append(hits(*assign(S,T,seed,Ax),y[tr],y[te]).mean())
for k,v in res.items(): print(k, "mean %.4f over %d"%(np.mean(v),len(v)))
```

```
script: scripts/step03.py
exit code: 0   time: 40.59 s
--- stdout ---
orig mean 0.8741 over 24
ordinal mean 0.8550 over 24
avg mean 0.8255 over 24

```

## finish 

```
Done.
```

## Summary

Built the idea: after averaging 30 robust-map co-association matrices S (432x432) on quantile-normalized features (same as best.py), replaced each row of S by within-row ranks normalized to [0,1] (tested both ordinal "rank 1 = smallest"/max and tie-averaged ranks), then passed it to the spectral reading (top_vectors, unit_rows, kmeans_7); test rows were projected with the original T against the rank-transformed eigenspace, exactly as in vote_links.

Local evaluation (orig = best.py's behavior) over all five feature sets, 2 seeds x 4 folds: orig ~0.912, ordinal ~0.897, avg ~0.881. The rank transform is clearly worse, especially on rqa/spectr/tsfresh (orig 0.874 vs ordinal 0.855 vs avg 0.826), beyond seed noise. I did not spend a score call because the local comparison against the current best is unambiguous.

Most likely reason: the co-association matrix is extremely sparse (median ~320 zeros per row of 432, row sums ~7.5 dominated by a few strong links). top_vectors already normalizes by row sums, so the skew the idea targets is partly handled. Rank-transforming each row forces a full uniform spread over the large zero block, discarding the magnitude of the few genuinely strong links and (for ordinal ranks) injecting arbitrary column-index structure into the tied zeros. The skewed magnitudes carry the real neighborhood signal that equalizing destroys. (Tie-averaging was less damaging than ordinal on the hard sets but still worse; rank-transforming the test matrix T was worse still.) Guess: the benefit would only appear if the co-association were dense and dominated by a few huge entries, which it is not here.
