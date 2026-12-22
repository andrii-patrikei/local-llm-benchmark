# Consensus-weighted majority for test assignment

Instead of relying solely on vote_links' single consensus reading, extract the averaged co-association matrix C (432×432) from vote_links. For each test row, compute its similarity to all training rows using the same normalized co-association. Then do a 7-class majority vote: for each candidate group g (from gtr), sum the co-association values between the test row and all training rows in group g, weighted by how confident each training row is in its assignment (measured by its mean co-association to its own group minus mean to all other groups). Assign the test row to the group with the highest confidence-weighted sum.

Why: The current test placement uses a spectral projection which can blur boundaries between tasks. A confidence-weighted vote uses the raw co-association mass and down-weights ambiguous training rows, potentially correcting boundary errors.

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

## run_python time one map loop and check confidence-weighted vote on one fold

```python
import time, numpy as np
from movement_lab import load, standardize, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, folds

def qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    # rank-based normal quantile transform, clipped
    from scipy_free import *  # placeholder - no scipy; do simple erf-free approx via inverse normal
    return None

# quick: time one vote-like loop with 30 maps size 8 passes 100 on one fold
X, y, child = load("autocorr")
tr = np.setdiff1d(np.arange(len(y)), folds(child,1,k=9)[0])
Ztr, Zte = standardize(X[tr], X[te])
t0=time.time()
maps=30; size=8; passes=100
N=len(Ztr)
S=np.zeros((N,N)); T=np.zeros((len(Zte),N))
for i in range(maps):
    W=train_map(Ztr,1000*1+i,size,passes=passes)
    a,b=dist(Ztr,W).argmin(1),dist(Zte,W).argmin(1)
    C=links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
    d=np.sqrt(np.maximum(C.sum(1),1))
    Q=C/d[:,None]/d
    S+=Q[np.ix_(a,a)]/maps
    T+=Q[np.ix_(b,a)]/maps
print("loop time", time.time()-t0)
w,U,dd=top_vectors(S,GROUPS)
lab,centres=kmeans(unit_rows(U),GROUPS,1)
print("train labels counts", np.bincount(lab,minlength=7))
# confidence
conf=np.zeros(N)
for g in range(7):
    m=lab==g
    own=S[np.ix_(m,m)].mean(1)
    oth=S[m][:,~m].mean(1)
    conf[m]=np.maximum(own-oth,0)
print("conf stats", conf.min(), conf.mean(), conf.max())
M=conf[:,None]*(lab[:,None]==np.arange(7))
scores=T@M
gte=scores.argmax(1)
print("test group counts", np.bincount(gte,minlength=7))
print("zeros T rows", int((T.sum(1)==0).sum()))
from movement_lab import hits, name_groups
print("acc", hits(lab,gte,y[tr],y[te]))
```

```
script: scripts/step01.py
exit code: 1   time: 0.04 s
--- stdout ---

--- stderr ---
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_564/scripts/step01.py", line 7
    from scipy_free import *  # placeholder - no scipy; do simple erf-free approx via inverse normal
                           ^
SyntaxError: import * only allowed at module level

```

## run_python time loop and compare confidence-weighted vote vs spectral assignment on one fold

```python
import time, numpy as np
from movement_lab import load, standardize, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, folds, hits

X, y, child = load("autocorr")
te = folds(child,1,k=9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0=time.time()
maps=30; size=8; passes=100
N=len(Ztr)
S=np.zeros((N,N)); T=np.zeros((len(Zte),N))
for i in range(maps):
    W=train_map(Ztr,1000*1+i,size,passes=passes)
    a,b=dist(Ztr,W).argmin(1),dist(Zte,W).argmin(1)
    C=links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
    d=np.sqrt(np.maximum(C.sum(1),1))
    Q=C/d[:,None]/d
    S+=Q[np.ix_(a,a)]/maps
    T+=Q[np.ix_(b,a)]/maps
print("loop time", time.time()-t0)
w,U,dd=top_vectors(S,GROUPS)
lab,centres=kmeans(unit_rows(U),GROUPS,1)
print("train label counts", np.bincount(lab,minlength=7))
conf=np.zeros(N)
for g in range(7):
    m=lab==g
    own=S[np.ix_(m,m)].mean(1)
    oth=S[m][:,~m].mean(1)
    conf[m]=np.maximum(own-oth,0)
print("conf min/mean/max", conf.min(), conf.mean(), conf.max())
M=conf[:,None]*(lab[:,None]==np.arange(7))
scores=T@M
gte=scores.argmax(1)
print("test group counts", np.bincount(gte,minlength=7))
print("zero T rows", int((T.sum(1)==0).sum()))
# baseline: vote_links spectral test assignment
V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/dd @ U / w)
gte2=((V[:,None]-centres[None])**2).sum(2).argmin(1)
print("acc weighted vote", hits(lab,gte,y[tr],y[te]), " spectral baseline", hits(lab,gte2,y[tr],y[te]))
```

```
script: scripts/step02.py
exit code: 0   time: 2.15 s
--- stdout ---
loop time 2.0350544452667236
train label counts [48 47 38 67 48 80 56]
conf min/mean/max 0.023849772990334958 0.12525431927665542 0.2707584923079178
test group counts [ 6  6  5  8  6 10  7]
zero T rows 0
acc weighted vote [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False]  spectral baseline [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False]

```

## run_python compare weighted vote vs spectral vs plain vote on several folds

```python
import numpy as np
from movement_lab import load, standardize, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, folds, hits

def run(setname, seed, fold):
    X, y, child = load(setname)
    te = folds(child, seed, k=9)[fold]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    N=len(Ztr); maps=30; size=8; passes=100
    S=np.zeros((N,N)); T=np.zeros((len(Zte),N))
    for i in range(maps):
        W=train_map(Ztr,1000*seed+i,size,passes=passes)
        a,b=dist(Ztr,W).argmin(1),dist(Zte,W).argmin(1)
        C=links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/maps; T+=Q[np.ix_(b,a)]/maps
    w,U,dd=top_vectors(S,GROUPS)
    lab,centres=kmeans(unit_rows(U),GROUPS,seed)
    conf=np.zeros(N)
    for g in range(7):
        m=lab==g
        conf[m]=np.maximum(S[np.ix_(m,m)].mean(1)-S[m][:,~m].mean(1),0)
    M=conf[:,None]*(lab[:,None]==np.arange(7))
    gte=(T@M).argmax(1)
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/dd @ U / w)
    gte2=((V[:,None]-centres[None])**2).sum(2).argmin(1)
    a1=hits(lab,gte,y[tr],y[te]).mean(); a2=hits(lab,gte2,y[tr],y[te]).mean()
    # also plain (unweighted) co-association vote for reference
    gte3=(T@(lab[:,None]==np.arange(7))).argmax(1)
    a3=hits(lab,gte3,y[tr],y[te]).mean()
    print(setname, seed, fold, "weighted %.3f  spectral %.3f  plain %.3f"%(a1,a2,a3))

run("autocorr",1,2); run("autocorr",1,3); run("mix",1,0); run("rqa",1,0)
```

```
script: scripts/step03.py
exit code: 0   time: 7.37 s
--- stdout ---
autocorr 1 2 weighted 0.958  spectral 0.958  plain 0.958
autocorr 1 3 weighted 0.979  spectral 0.979  plain 0.958
mix 1 0 weighted 1.000  spectral 1.000  plain 1.000
rqa 1 0 weighted 0.625  spectral 0.646  plain 0.625

```

## run_python more folds to compare weighted vote vs spectral

```python
import numpy as np
from movement_lab import load, standardize, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, folds, hits

def run(setname, seed, fold):
    X, y, child = load(setname)
    te = folds(child, seed, k=9)[fold]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    N=len(Ztr); maps=30; size=8; passes=100
    S=np.zeros((N,N)); T=np.zeros((len(Zte),N))
    for i in range(maps):
        W=train_map(Ztr,1000*seed+i,size,passes=passes)
        a,b=dist(Ztr,W).argmin(1),dist(Zte,W).argmin(1)
        C=links(Ztr,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/maps; T+=Q[np.ix_(b,a)]/maps
    w,U,dd=top_vectors(S,GROUPS)
    lab,centres=kmeans(unit_rows(U),GROUPS,seed)
    conf=np.zeros(N)
    for g in range(7):
        m=lab==g
        conf[m]=np.maximum(S[np.ix_(m,m)].mean(1)-S[m][:,~m].mean(1),0)
    M=conf[:,None]*(lab[:,None]==np.arange(7))
    gte=(T@M).argmax(1)
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/dd @ U / w)
    gte2=((V[:,None]-centres[None])**2).sum(2).argmin(1)
    return hits(lab,gte,y[tr],y[te]).mean(), hits(lab,gte2,y[tr],y[te]).mean()

tot_w=tot_s=0; n=0
for s in ("autocorr","spectr","tsfresh"):
    for f in (0,1,2):
        a1,a2=run(s,1,f); tot_w+=a1; tot_s+=a2; n+=1
        print(s,f,"weighted %.3f spectral %.3f"%(a1,a2))
print("means: weighted %.4f spectral %.4f over %d folds"%(tot_w/n,tot_s/n,n))
```

```
script: scripts/step04.py
exit code: 0   time: 16.46 s
--- stdout ---
autocorr 0 weighted 0.938 spectral 0.938
autocorr 1 weighted 0.938 spectral 0.938
autocorr 2 weighted 0.958 spectral 0.958
spectr 0 weighted 1.000 spectral 1.000
spectr 1 weighted 0.979 spectral 0.979
spectr 2 weighted 1.000 spectral 1.000
tsfresh 0 weighted 0.979 spectral 0.979
tsfresh 1 weighted 0.979 spectral 0.958
tsfresh 2 weighted 0.958 spectral 0.958
means: weighted 0.9699 spectral 0.9676 over 9 folds

```

## run_python write candidate file

```python
code = '''import math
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


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, maps, size, passes = len(Ztr), 30, 8, 100
    S = np.zeros((N, N))
    T = np.zeros((len(Zte), N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # training groups: spectral reading of the co-association matrix (as in vote_links)
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    # confidence of each training row in its own group
    conf = np.zeros(N)
    for g in range(GROUPS):
        m = lab == g
        if m.any():
            conf[m] = np.maximum(S[np.ix_(m, m)].mean(1) - S[m][:, ~m].mean(1), 0.0)
    M = conf[:, None] * (lab[:, None] == np.arange(GROUPS))
    scores = T @ M
    gte = scores.argmax(1)
    # fallback for a test row with no co-association mass: spectral nearest centre
    dead = T.sum(1) <= 0
    if dead.any():
        V = unit_rows(T[dead] / np.sqrt(np.maximum(T[dead].sum(1), 1e-12))[:, None] / dd @ U / w)
        gte[dead] = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte
'''
open("candidate.py","w").write(code)
print("written", len(code))
```

```
script: scripts/step05.py
exit code: 0   time: 0.03 s
--- stdout ---
written 2419

```

## score confidence-weighted co-association majority vote for test rows instead of spectral nearest-centre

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


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, maps, size, passes = len(Ztr), 30, 8, 100
    S = np.zeros((N, N))
    T = np.zeros((len(Zte), N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    conf = np.zeros(N)
    for g in range(GROUPS):
        m = lab == g
        if m.any():
            conf[m] = np.maximum(S[np.ix_(m, m)].mean(1) - S[m][:, ~m].mean(1), 0.0)
    M = conf[:, None] * (lab[:, None] == np.arange(GROUPS))
    scores = T @ M
    gte = scores.argmax(1)
    dead = T.sum(1) <= 0
    if dead.any():
        V = unit_rows(T[dead] / np.sqrt(np.maximum(T[dead].sum(1), 1e-12))[:, None] / dd @ U / w)
        gte[dead] = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte
```

```
mean 0.9032, best so far 0.9009 on the same seeds: +0.0023 (standard error 0.0012; children better / worse: 9 / 4)
  rqa       0.6551  (+0.0012)
  autocorr  0.9062  (+0.0069)
  spectr    0.9896  (+0.0000)
  mix       0.9873  (-0.0012)
  tsfresh   0.9780  (+0.0046)
time 29.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: kept best.py's rank-normalized features and the 30-map robust voting ensemble (size 8, 100 passes), kept the spectral reading for the training groups, but replaced the test assignment: each test row's co-association mass T (test-node vs training-node) is summed per candidate group with each training row weighted by its confidence (mean co-association to its own group minus mean to other groups, clipped at 0); argmax decides the group, with a spectral nearest-centre fallback for rows with zero mass.

Scores (all five sets, same seeds as best): mean 0.9032 vs 0.9009 (+0.0023, se 0.0012; 9 children better, 4 worse). Gains mostly on autocorr (+0.0069) and tsfresh (+0.0046); rqa +0.0012, spectr 0.0000, mix -0.0012.

Likely reason: the raw co-association vote is less prone to the spectral projection blurring task boundaries than the nearest-centre reading, and down-weighting ambiguous training rows corrects a few boundary errors. The gain is small (about 2 se) — a modest improvement, not decisive. Pre-fold experiments (9 folds across three sets) showed a near-tie (0.9699 vs 0.9676), so the true effect is likely small; whether it holds on the held-out children is untested (guess).
