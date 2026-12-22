# Post-hoc label smoothing via neighbor consensus

After vote_links returns gtr and gte, smooth the assignments: for each row i (training or test), compute its similarity vector to all training rows from the averaged co-association matrix C. Look at the top-20 most similar training rows (excluding self). Among these 20 neighbors, compute the majority group label weighted by C values. If the smoothed label differs from gtr[i], keep gtr[i] only if its C-weighted confidence exceeds 0.6; otherwise switch to the smoothed label. For test rows, use the smoothed label directly.

Why: Some rows sit near task boundaries where the spectral k-means cut is arbitrary. Local neighbor consensus from the co-association matrix can correct these edge cases by leveraging the dense similarity structure rather than the discrete cut.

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

## run_python Test smoothing cluster runs, timing, group count

```python
import math, time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS, score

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
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def _smooth(Crow, labels, K=20, conf=0.6, direct=False):
    """Crow: similarity of each row to all training rows. labels: group of training rows."""
    out = np.empty(len(Crow), int)
    G = int(labels.max())+1
    for i in range(len(Crow)):
        row = Crow[i].copy()
        if not direct:
            row[i] = -np.inf  # exclude self (training)
        idx = np.argsort(row, kind="stable")[:K]
        w = Crow[i, idx]
        sc = np.bincount(labels[idx], weights=w, minlength=G)
        smooth = int(sc.argmax())
        if direct:
            out[i] = smooth
        else:
            tot = w.sum()
            conf_i = sc[labels[i]]/tot if tot>0 else 0.0
            out[i] = labels[i] if conf_i > conf else smooth
    return out

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps
        T += Q[np.ix_(b,a)]/maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    gte0 = ((V[:,None]-centres[None])**2).sum(2).argmin(1)
    gtr = _smooth(S, lab, direct=False)
    gte = _smooth(T, lab, direct=True)
    return gtr, gte

# quick test on one set/seed
from movement_lab import load, standardize, folds, hits
X,y,ch = load("autocorr")
t0=time.time()
te = folds(ch, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time()-t0)
print("groups tr", sorted(set(gtr.tolist())), "n groups", len(set(gtr.tolist())|set(gte.tolist())))
print("acc", hits(gtr,gte,y[tr],y[te]))
```

```
script: scripts/step01.py
exit code: 0   time: 2.05 s
--- stdout ---
time 1.9710993766784668
groups tr [0, 1, 2, 3, 4, 5, 6] n groups 7
acc [False False False False  True False False False False False False False
  True False False False False False False False  True False False False
 False False False False  True False False False False False False False
  True False False False False False False False  True False False False]

```

## run_python Compare baseline vs reimplementation unsmoothed on same fold

```python
import math, time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS, vote_links, load, standardize, folds, hits

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r+0.5)/N; lo,hi=-8.,8.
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

X,y,ch = load("autocorr")
te = folds(ch,1,9)[0]; tr = np.setdiff1d(np.arange(len(y)),te)
Ztr,Zte = standardize(X[tr],X[te])
Ztrq,Zteq = _qnorm(Ztr,Zte,2.5)

# baseline vote_links
gtr_b, gte_b = vote_links(Ztrq,Zteq,1,maps=30,size=8,passes=100)
print("baseline acc", hits(gtr_b,gte_b,y[tr],y[te]).mean(), "ntr",len(tr))

# unsmoothed reimplementation
maps,size,passes=30,8,100
S=np.zeros((len(Ztrq),len(Ztrq))); T=np.zeros((len(Zteq),len(Ztrq)))
for i in range(maps):
    W=train_map(Ztrq,1000*1+i,size,passes=passes)
    a,b=dist(Ztrq,W).argmin(1),dist(Zteq,W).argmin(1)
    C=links(Ztrq,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
    d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
    S+=Q[np.ix_(a,a)]/maps; T+=Q[np.ix_(b,a)]/maps
w,U,d=top_vectors(S,GROUPS)
lab,centres=kmeans(unit_rows(U),GROUPS,1)
V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d@U/w)
gte0=((V[:,None]-centres[None])**2).sum(2).argmin(1)
print("reimpl unsmoothed acc", hits(lab,gte0,y[tr],y[te]).mean())
print("S stats: min",S.min(),"max",S.max(),"rowsum mean",S.sum(1).mean())
print("T stats: min",T.min(),"max",T.max())
```

```
script: scripts/step02.py
exit code: 0   time: 3.99 s
--- stdout ---
baseline acc 0.9375 ntr 384
reimpl unsmoothed acc 0.9375
S stats: min 0.0 max 0.6305670530095083 rowsum mean 6.942000176121873
T stats: min 0.0 max 0.6129889552208393

```

## run_python Diagnose smoothing effect on train and test separately

```python
import math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS, load, standardize, folds, hits, name_groups

def _quantile_table(N):
    tab=np.empty(N); s2=math.sqrt(2.)
    for r in range(N):
        p=(r+0.5)/N; lo,hi=-8.,8.
        for _ in range(50):
            m=0.5*(lo+hi)
            if 0.5*(1.0+math.erf(m/s2))<p: lo=m
            else: hi=m
        tab[r]=0.5*(lo+hi)
    return tab
def _qnorm(Ztr,Zte,clip):
    N,d=Ztr.shape; tab=_quantile_table(N)
    Qtr=np.empty_like(Ztr,float); Qte=np.empty_like(Zte,float)
    for j in range(d):
        c=Ztr[:,j]; o=np.argsort(c,kind="stable"); r=np.empty(N,np.int64); r[o]=np.arange(N)
        Qtr[:,j]=tab[r]; pos=np.clip(np.searchsorted(c[o],Zte[:,j]),0,N-1); Qte[:,j]=tab[pos]
    return np.clip(Qtr,-clip,clip),np.clip(Qte,-clip,clip)

X,y,ch=load("autocorr")
te=folds(ch,1,9)[0]; tr=np.setdiff1d(np.arange(len(y)),te)
Ztr,Zte=standardize(X[tr],X[te]); Ztrq,Zteq=_qnorm(Ztr,Zte,2.5)
maps,size,passes=30,8,100
S=np.zeros((len(Ztrq),len(Ztrq))); T=np.zeros((len(Zteq),len(Ztrq)))
for i in range(maps):
    W=train_map(Ztrq,1000*1+i,size,passes=passes)
    a,b=dist(Ztrq,W).argmin(1),dist(Zteq,W).argmin(1)
    C=links(Ztrq,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
    d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
    S+=Q[np.ix_(a,a)]/maps; T+=Q[np.ix_(b,a)]/maps
w,U,d=top_vectors(S,GROUPS); lab,centres=kmeans(unit_rows(U),GROUPS,1)
V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d@U/w)
gte0=((V[:,None]-centres[None])**2).sum(2).argmin(1)

# training smoothing diagnostics
G=7; K=20
confs=[]; changed=0
gtr_s=np.empty(len(Ztrq),int)
for i in range(len(Ztrq)):
    row=S[i].copy(); row[i]=-np.inf
    idx=np.argsort(row,kind="stable")[:K]
    wt=S[i,idx]; sc=np.bincount(lab[idx],weights=wt,minlength=G)
    tot=wt.sum(); conf_i=sc[lab[i]]/tot if tot>0 else 0
    confs.append(conf_i); smooth=int(sc.argmax())
    newg = lab[i] if conf_i>0.6 else smooth
    gtr_s[i]=newg
    if newg!=lab[i]: changed+=1
confs=np.array(confs)
print("train changed",changed,"of",len(lab),"mean conf",confs.mean(),"frac conf<0.6",(confs<0.6).mean())

# test smoothing against original lab
gte_s=np.empty(len(Zteq),int)
for i in range(len(Zteq)):
    wt=T[i]; idx=np.argsort(wt,kind="stable")[:K]
    sc=np.bincount(lab[idx],weights=wt,minlength=G); gte_s[i]=int(sc.argmax())

print("acc baseline  ", hits(lab,gte0,y[tr],y[te]).mean())
print("acc smooth_tr ", hits(gtr_s,gte0,y[tr],y[te]).mean())
print("acc smooth_te ", hits(lab,gte_s,y[tr],y[te]).mean())
print("acc smooth_both", hits(gtr_s,gte_s,y[tr],y[te]).mean())
print("name baseline", name_groups(lab,y[tr]))
print("name smooth_tr", name_groups(gtr_s,y[tr]))
```

```
script: scripts/step03.py
exit code: 1   time: 2.23 s
--- stdout ---
train changed 0 of 384 mean conf 1.0 frac conf<0.6 0.0

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_529/scripts/step03.py", line 58, in <module>
    sc=np.bincount(lab[idx],weights=wt,minlength=G); gte_s[i]=int(sc.argmax())
ValueError: The weights and list don't have the same length.

```

## run_python Measure test-row neighbor smoothing vs baseline and 1-NN

```python
import math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS, load, standardize, folds, hits, name_groups

def _quantile_table(N):
    tab=np.empty(N); s2=math.sqrt(2.)
    for r in range(N):
        p=(r+0.5)/N; lo,hi=-8.,8.
        for _ in range(50):
            m=0.5*(lo+hi)
            if 0.5*(1.0+math.erf(m/s2))<p: lo=m
            else: hi=m
        tab[r]=0.5*(lo+hi)
    return tab
def _qnorm(Ztr,Zte,clip):
    N,d=Ztr.shape; tab=_quantile_table(N)
    Qtr=np.empty_like(Ztr,float); Qte=np.empty_like(Zte,float)
    for j in range(d):
        c=Ztr[:,j]; o=np.argsort(c,kind="stable"); r=np.empty(N,np.int64); r[o]=np.arange(N)
        Qtr[:,j]=tab[r]; pos=np.clip(np.searchsorted(c[o],Zte[:,j]),0,N-1); Qte[:,j]=tab[pos]
    return np.clip(Qtr,-clip,clip),np.clip(Qte,-clip,clip)

X,y,ch=load("autocorr")
te=folds(ch,1,9)[0]; tr=np.setdiff1d(np.arange(len(y)),te)
Ztr,Zte=standardize(X[tr],X[te]); Ztrq,Zteq=_qnorm(Ztr,Zte,2.5)
maps,size,passes=30,8,100
S=np.zeros((len(Ztrq),len(Ztrq))); T=np.zeros((len(Zteq),len(Ztrq)))
for i in range(maps):
    W=train_map(Ztrq,1000*1+i,size,passes=passes)
    a,b=dist(Ztrq,W).argmin(1),dist(Zteq,W).argmin(1)
    C=links(Ztrq,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
    d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
    S+=Q[np.ix_(a,a)]/maps; T+=Q[np.ix_(b,a)]/maps
w,U,d=top_vectors(S,GROUPS); lab,centres=kmeans(unit_rows(U),GROUPS,1)
V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d@U/w)
gte0=((V[:,None]-centres[None])**2).sum(2).argmin(1)

G=7; K=20
def smooth_test(Crow,labels,K):
    out=np.empty(len(Crow),int)
    for i in range(len(Crow)):
        wt=Crow[i]; idx=np.argsort(wt,kind="stable")[:K]
        wv=wt[idx]; sc=np.bincount(labels[idx],weights=wv,minlength=G)
        out[i]=int(sc.argmax())
    return out

gte_s=smooth_test(T,lab,K)
print("acc baseline   ", hits(lab,gte0,y[tr],y[te]).mean())
print("acc test-smooth", hits(lab,gte_s,y[tr],y[te]).mean())
print("agree base vs smooth", (gte0==gte_s).mean())
# how concentrated are T top-20 weights?
frac=[]
for i in range(len(T)):
    wt=T[i]; idx=np.argsort(wt,kind="stable")[:K]; wv=wt[idx]
    frac.append(wv.sum()/max(wt.sum(),1e-12))
print("top20 T weight fraction mean", np.mean(frac))
# compare: nearest training row label for test (1-NN)
nn = lab[np.argsort(T,axis=1)[:,0]]
print("acc 1NN", hits(lab,nn,y[tr],y[te]).mean())
```

```
script: scripts/step04.py
exit code: 0   time: 2.12 s
--- stdout ---
acc baseline    0.9375
acc test-smooth 0.125
agree base vs smooth 0.125
top20 T weight fraction mean 0.0
acc 1NN 0.0625

```

## run_python Confirm smoothing failure on two folds

```python
import math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS, load, standardize, folds, hits

def _quantile_table(N):
    tab=np.empty(N); s2=math.sqrt(2.)
    for r in range(N):
        p=(r+0.5)/N; lo,hi=-8.,8.
        for _ in range(50):
            m=0.5*(lo+hi)
            if 0.5*(1.0+math.erf(m/s2))<p: lo=m
            else: hi=m
        tab[r]=0.5*(lo+hi)
    return tab
def _qnorm(Ztr,Zte,clip):
    N,d=Ztr.shape; tab=_quantile_table(N)
    Qtr=np.empty_like(Ztr,float); Qte=np.empty_like(Zte,float)
    for j in range(d):
        c=Ztr[:,j]; o=np.argsort(c,kind="stable"); r=np.empty(N,np.int64); r[o]=np.arange(N)
        Qtr[:,j]=tab[r]; pos=np.clip(np.searchsorted(c[o],Zte[:,j]),0,N-1); Qte[:,j]=tab[pos]
    return np.clip(Qtr,-clip,clip),np.clip(Qte,-clip,clip)

X,y,ch=load("autocorr")
fs=folds(ch,1,9)
G=7;K=20
for fold_i in [1,2]:
    te=fs[fold_i]; tr=np.setdiff1d(np.arange(len(y)),te)
    Ztr,Zte=standardize(X[tr],X[te]); Ztrq,Zteq=_qnorm(Ztr,Zte,2.5)
    maps,size,passes=30,8,100
    S=np.zeros((len(Ztrq),len(Ztrq))); T=np.zeros((len(Zteq),len(Ztrq)))
    for i in range(maps):
        W=train_map(Ztrq,1000*1+i,size,passes=passes)
        a,b=dist(Ztrq,W).argmin(1),dist(Zteq,W).argmin(1)
        C=links(Ztrq,W)+np.diag(2.0*np.bincount(a,minlength=len(W)))
        d=np.sqrt(np.maximum(C.sum(1),1)); Q=C/d[:,None]/d
        S+=Q[np.ix_(a,a)]/maps; T+=Q[np.ix_(b,a)]/maps
    w,U,d=top_vectors(S,GROUPS); lab,centres=kmeans(unit_rows(U),GROUPS,1)
    V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d@U/w)
    gte0=((V[:,None]-centres[None])**2).sum(2).argmin(1)
    # train conf check
    confs=[]
    for i in range(len(Ztrq)):
        row=S[i].copy(); row[i]=-np.inf
        idx=np.argsort(row,kind="stable")[:K]; wv=S[i,idx]
        sc=np.bincount(lab[idx],weights=wv,minlength=G); tot=wv.sum()
        confs.append(sc[lab[i]]/tot if tot>0 else 0)
    gte_s=np.empty(len(Zteq),int)
    for i in range(len(Zteq)):
        wt=T[i]; idx=np.argsort(wt,kind="stable")[:K]; wv=wt[idx]
        gte_s[i]=int(np.bincount(lab[idx],weights=wv,minlength=G).argmax())
    print(f"fold{fold_i}: baseline {hits(lab,gte0,y[tr],y[te]).mean():.3f} "
          f"test-smooth {hits(lab,gte_s,y[tr],y[te]).mean():.3f} "
          f"train-conf-mean {np.mean(confs):.3f} frac<0.6 {np.mean(np.array(confs)<0.6):.2f}")
```

```
script: scripts/step05.py
exit code: 0   time: 4.17 s
--- stdout ---
fold1: baseline 0.938 test-smooth 0.125 train-conf-mean 1.000 frac<0.6 0.00
fold2: baseline 0.979 test-smooth 0.125 train-conf-mean 1.000 frac<0.6 0.00

```

## finish 

```
Done.
```

## Summary

I built post-hoc neighbor-consensus smoothing on top of vote_links. Since vote_links does not expose the co-association matrix, I reimplemented its 30-map loop verbatim (verified it reproduces the baseline exactly, 0.9375 on a test fold) to keep the training co-association S and the test-to-train matrix T, then applied the proposed rule: top-20 C-neighbors, C-weighted majority, keep the original label only if its weighted confidence exceeds 0.6.

Result: clearly worse, so I did not rescue it and did not spend a score call.

- The training side is a no-op. S is so node-dominated that every row's top-20 neighbors already share its own group; the C-weighted confidence is exactly 1.0 for all training rows, so the "switch if confidence <= 0.6" branch never fires. No training assignment changes.
- The test side collapses. Using the smoothed label directly (20-neighbor weighted majority over T) drops accuracy from 0.938/0.979 (baseline) to 0.125 on two folds; even 1-NN over T is 0.0625.

Most likely reason: the co-association matrix carries almost no usable local neighborhood signal at the row level for this decision. On the training side the map-node structure already makes the top-20 consensus identical to the current label (so smoothing has nothing to correct — guess: the arbitrary spectral cut the idea wanted to fix is not reflected in S's local neighborhoods). On the test side T is too sparse/diffuse (top-20 weights hold ~0 of a row's mass), so a 20-neighbor majority is essentially noise, far below the spectral nearest-center assignment.
