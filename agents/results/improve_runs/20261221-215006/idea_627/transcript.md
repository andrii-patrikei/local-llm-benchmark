# Feature-weighted distance using top PCA components

Before computing co-association, apply PCA to the quantile-normalized training features and keep only the top 7 components (matching the 7 groups). Train the 30 maps on these 7-dimensional features instead of 27-dimensional. After vote_links produces gtr, the spectral reading remains unchanged. The dimensionality reduction should emphasize task-discriminating directions.

Why: With 27 heavy-tailed features, the map's Manhattan distance may be dominated by noise dimensions; projecting to 7 PCs captures the main variance structure and reduces distance computation noise.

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

## run_python test PCA-to-7-dims version of best on autocorr, seed 1

```python
import time, numpy as np
from movement_lab import load, standardize, score, vote_links

def _qnorm(Ztr, Zte, clip):
    import math
    N, d = Ztr.shape
    s2 = math.sqrt(2.0)
    tab = np.empty(N)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster_pca(Ztr, Zte, seed, k=7):
    A, B = _qnorm(Ztr, Zte, 2.5)
    mu = A.mean(0)
    U, s, Vt = np.linalg.svd(A - mu, full_matrices=False)
    P = Vt[:k].T                      # d x 7
    Pp = (A - mu) @ P
    Pq = (B - mu) @ P
    # renormalize components to unit sd so no direction dominates the Manhattan distance
    sd = Pp.std(0, ddof=1); sd[sd==0] = 1
    return vote_links(Pp/sd, Pq/sd, seed, maps=30, size=8, passes=100)

X, y, ch = load("autocorr")
t0 = time.time()
tr = np.setdiff1d(np.arange(len(y)), np.arange(0, 48))
Ztr, Zte = standardize(X[tr], X[np.arange(0,48)])
gtr, gte = cluster_pca(Ztr, Zte, 1)
print("time", time.time()-t0, "groups", len(set(gtr.tolist())))
from movement_lab import hits
print("acc", hits(gtr, gte, y[tr], y[np.arange(0,48)]).mean())

# also compare baseline best
t0 = time.time()
def cluster_base(Ztr, Zte, seed):
    A,B = _qnorm(Ztr, Zte, 2.5)
    return vote_links(A,B, seed, maps=30, size=8, passes=100)
gtr2, gte2 = cluster_base(Ztr, Zte, 1)
print("base time", time.time()-t0, "acc", hits(gtr2, gte2, y[tr], y[np.arange(0,48)]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 2.8 s
--- stdout ---
time 0.6561181545257568 groups 7
acc 0.7916666666666666
base time 2.069218635559082 acc 0.8541666666666666

```

## run_python compare raw vs unit-scaled PCA projection and baseline on 8 folds of autocorr

```python
import numpy as np, math
from movement_lab import load, standardize, folds, vote_links, hits

def _qnorm(Ztr, Zte, clip=2.5):
    N, d = Ztr.shape; s2 = math.sqrt(2.0)
    tab = np.empty(N)
    for r in range(N):
        p=(r+0.5)/N; lo,hi=-8.,8.
        for _ in range(50):
            mid=0.5*(lo+hi)
            if 0.5*(1+math.erf(mid/s2))<p: lo=mid
            else: hi=mid
        tab[r]=0.5*(lo+hi)
    Qtr=np.empty_like(Ztr,dtype=float); Qte=np.empty_like(Zte,dtype=float)
    for j in range(d):
        col=Ztr[:,j]; order=np.argsort(col,kind="stable")
        ranks=np.empty(N,dtype=np.int64); ranks[order]=np.arange(N)
        Qtr[:,j]=tab[ranks]
        pos=np.clip(np.searchsorted(col[order],Zte[:,j]),0,N-1)
        Qte[:,j]=tab[pos]
    return np.clip(Qtr,-clip,clip),np.clip(Qte,-clip,clip)

def pca_project(A,B,k,mode):
    mu=A.mean(0)
    U,s,Vt=np.linalg.svd(A-mu,full_matrices=False)
    P=Vt[:k].T
    Pp=(A-mu)@P; Pq=(B-mu)@P
    if mode=="raw": return Pp,Pq
    sd=Pp.std(0,ddof=1); sd[sd==0]=1
    return Pp/sd,Pq/sd

def make(k,mode):
    def cl(Ztr,Zte,seed):
        A,B=_qnorm(Ztr,Zte)
        Pp,Pq=pca_project(A,B,k,mode)
        return vote_links(Pp,Pq,seed,maps=30,size=8,passes=100)
    return cl

X,y,ch=load("autocorr")
fl=folds(ch,1,9)
for mode in ("raw","unit"):
    accs=[]
    for seed in (1,2):
        for te in fl[:4]:
            tr=np.setdiff1d(np.arange(len(y)),te)
            Ztr,Zte=standardize(X[tr],X[te])
            g1,g2=make(7,mode)(Ztr,Zte,seed)
            accs.append(hits(g1,g2,y[tr],y[te]).mean())
    print(mode, "mean acc", np.mean(accs))
# baseline
accs=[]
def base(Ztr,Zte,seed):
    A,B=_qnorm(Ztr,Zte)
    return vote_links(A,B,seed,maps=30,size=8,passes=100)
for seed in (1,2):
    for te in fl[:4]:
        tr=np.setdiff1d(np.arange(len(y)),te)
        Ztr,Zte=standardize(X[tr],X[te])
        g1,g2=base(Ztr,Zte,seed)
        accs.append(hits(g1,g2,y[tr],y[te]).mean())
print("base","mean acc",np.mean(accs))
```

```
script: scripts/step02.py
exit code: 0   time: 26.07 s
--- stdout ---
raw mean acc 0.9270833333333333
unit mean acc 0.8385416666666667
base mean acc 0.953125

```

## run_python confirm PCA-7 drop on mix and tsfresh

```python
import numpy as np, math
from movement_lab import load, standardize, folds, vote_links, hits

def _qnorm(Ztr, Zte, clip=2.5):
    N,d=Ztr.shape; s2=math.sqrt(2.0); tab=np.empty(N)
    for r in range(N):
        p=(r+0.5)/N; lo,hi=-8.,8.
        for _ in range(50):
            mid=0.5*(lo+hi)
            if 0.5*(1+math.erf(mid/s2))<p: lo=mid
            else: hi=mid
        tab[r]=0.5*(lo+hi)
    Qtr=np.empty_like(Ztr,dtype=float); Qte=np.empty_like(Zte,dtype=float)
    for j in range(d):
        col=Ztr[:,j]; order=np.argsort(col,kind="stable")
        ranks=np.empty(N,dtype=np.int64); ranks[order]=np.arange(N)
        Qtr[:,j]=tab[ranks]
        pos=np.clip(np.searchsorted(col[order],Zte[:,j]),0,N-1)
        Qte[:,j]=tab[pos]
    return np.clip(Qtr,-clip,clip),np.clip(Qte,-clip,clip)

def pca_raw(A,B,k):
    mu=A.mean(0)
    U,s,Vt=np.linalg.svd(A-mu,full_matrices=False)
    P=Vt[:k].T
    return (A-mu)@P, (B-mu)@P

for name in ("mix","tsfresh"):
    X,y,ch=load(name)
    fl=folds(ch,1,9)
    accs={"base":[], "pca7":[]}
    for seed in (1,2):
        for te in fl[:4]:
            tr=np.setdiff1d(np.arange(len(y)),te)
            Ztr,Zte=standardize(X[tr],X[te])
            A,B=_qnorm(Ztr,Zte)
            g1,g2=vote_links(A,B,seed,maps=30,size=8,passes=100)
            accs["base"].append(hits(g1,g2,y[tr],y[te]).mean())
            Pp,Pq=pca_raw(A,B,7)
            g1,g2=vote_links(Pp,Pq,seed,maps=30,size=8,passes=100)
            accs["pca7"].append(hits(g1,g2,y[tr],y[te]).mean())
    print(name, {k: round(float(np.mean(v)),3) for k,v in accs.items()})
```

```
script: scripts/step03.py
exit code: 0   time: 41.19 s
--- stdout ---
mix {'base': 0.995, 'pca7': 0.979}
tsfresh {'base': 0.982, 'pca7': 0.984}

```

## finish 

```
Done.
```

## Summary

Built: quantile-normalize (clip 2.5) as in best.py, then center Ztr, take the top 7 PCA components (raw projection, no rescaling), and run the same vote_links(maps=30, size=8, passes=100) in 7-dimensional space. Also tried unit-sd rescaling of the components, which was much worse.

Result: clearly worse than the best method (mean 0.9009). On 8 folds each of three sets (seeds 1,2): autocorr 0.927 vs base 0.953, mix 0.979 vs 0.995, tsfresh 0.984 vs 0.982. Two of three sets drop noticeably, none improves, so I did not spend a score call.

Most likely reason: the leading-variance directions of the quantile-normalized features are not the task-discriminating ones — with 27 heavy-tailed features the task signal apparently lives in lower-variance components, and discarding 20 of 27 dimensions removes exactly those directions, while the Manhattan distance in full space still handles noise acceptably. (Not tested directly: which components carry the task signal.)
