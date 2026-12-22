# Asymmetric co-association: boost within-group links

After vote_links returns gtr and before test placement, compute the averaged co-association matrix C. For each row i, compute its group's mean C value to all rows. Scale each row's C values by a factor: rows in small groups get their row values boosted by (median_group_size / group_size)^0.3. Then re-run the spectral embedding on the rescaled matrix and re-place test rows using the new embedding.

Why: Small groups (especially crawling with 2 trials per child vs 7 tasks) may be under-represented in the spectral embedding. Boosting their co-association links increases their separation in the low-dimensional space without changing the overall structure.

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
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python time current best on one fold

```python
import numpy as np, time
from movement_lab import load, standardize, score, vote_links
# baseline best on one set/seed
X,y,ch=load('autocorr')
tr=np.arange(len(y))
Ztr=standardize(X[:320], X[320:])  # rough
# better use folds
from movement_lab import folds
f=folds(ch,1,9)
te=f[0]; tr=np.setdiff1d(np.arange(len(y)),te)
A,B=standardize(X[tr],X[te])
A=np.clip(A,-3,3); B=np.clip(B,-3,3)
t=time.time()
lab,gte=vote_links(A,B,1,maps=30,size=8,passes=100)
print('time',time.time()-t,'ntr',len(lab),'nunique',len(set(lab)), 'sizes', np.bincount(lab).tolist(), 'test unique', len(set(gte)))
```

```
script: scripts/step01.py
exit code: 0   time: 1.89 s
--- stdout ---
time 1.8042855262756348 ntr 384 nunique 7 sizes [80, 56, 54, 49, 45, 38, 62] test unique 7

```

## run_python compare boost variants locally on autocorr

```python
import numpy as np, time
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, load, standardize, folds, hits, GROUPS

def base_vote(Ztr, Zte, seed, maps=30, size=8, passes=100, mode='none'):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = np.argsort(np.abs(Ztr[:,None,:]-W[None]).sum(2),1)[:,0], np.argsort(np.abs(Zte[:,None,:]-W[None]).sum(2),1)[:,0]
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1),1))
        Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps
        T += Q[np.ix_(b,a)]/maps
    w,U,d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    gte = ((V-centres[None])**2).sum(2).argmin(1)
    if mode=='none': return lab,gte,S,T
    # group sizes
    sizes=np.array([np.sum(lab==g) for g in range(GROUPS)])
    nz=sizes[sizes>0]
    med=float(np.median(nz))
    f=np.array([(med/max(s,1))**0.3 for s in sizes])
    # variant A: boost within-group entries
    S2=S.copy()
    for g in range(GROUPS):
        idx=np.where(lab==g)[0]
        if len(idx): S2[np.ix_(idx,idx)] *= f[g]
    # symmetrize? already symmetric
    w2,U2,d2=top_vectors(S2,GROUPS)
    lab2,centres2=kmeans(unit_rows(U2),GROUPS,seed)
    # test projection variants
    V2=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d2 @ U2 / w2)
    gte2=((V2-centres2[None])**2).sum(2).argmin(1)
    # variant B row scaling sym
    S3=(S*f[:,None]+S*f[None,:])/2
    w3,U3,d3=top_vectors(S3,GROUPS)
    lab3,_=kmeans(unit_rows(U3),GROUPS,seed)
    V3=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d3 @ U3 / w3)
    gte3=((V3-centres2[None])**2).sum(2).argmin(1)
    return lab,gte,lab2,gte2,lab3,gte3,S

X,y,ch=load('autocorr')
f=folds(ch,1,9)
te=f[0]; tr=np.setdiff1d(np.arange(len(y)),te)
A,B=standardize(X[tr],X[te]); A=np.clip(A,-3,3); B=np.clip(B,-3,3)
lab,gte,lab2,gte2,lab3,gte3,S=base_vote(A,B,1,mode='boost')
print('base acc', hits(lab,gte,y[tr],y[te]).mean())
print('A within acc', hits(lab2,gte2,y[tr],y[te]).mean(), 'sizes', np.bincount(lab2).tolist())
print('B row acc', hits(lab3,gte3,y[tr],y[te]).mean(), 'sizes', np.bincount(lab3).tolist())
# compare lab2 vs lab changes
print('lab2 unique', len(set(lab2)), 'lab3 unique', len(set(lab3)))
```

```
script: scripts/step02.py
exit code: 1   time: 2.03 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_472/scripts/step02.py", line 48, in <module>
    lab,gte,lab2,gte2,lab3,gte3,S=base_vote(A,B,1,mode='boost')
                                  ~~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_472/scripts/step02.py", line 18, in base_vote
    gte = ((V-centres[None])**2).sum(2).argmin(1)
            ~^~~~~~~~~~~~~~
ValueError: operands could not be broadcast together with shapes (48,7) (1,7,7) 

```

## run_python compare boost variants locally on autocorr

```python
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, load, standardize, folds, hits, GROUPS

def base_vote(Ztr, Zte, seed, maps=30, size=8, passes=100, mode='none'):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a = np.abs(Ztr[:,None,:]-W[None]).sum(2).argmin(1)
        b = np.abs(Zte[:,None,:]-W[None]).sum(2).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1),1))
        Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps
        T += Q[np.ix_(b,a)]/maps
    w,U,d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    if mode=='none': return lab,gte,S,T,None,None
    sizes=np.array([np.sum(lab==g) for g in range(GROUPS)])
    nz=sizes[sizes>0]
    med=float(np.median(nz))
    f=np.array([(med/max(s,1))**0.3 for s in sizes])
    S2=S.copy()
    for g in range(GROUPS):
        idx=np.where(lab==g)[0]
        if len(idx): S2[np.ix_(idx,idx)] *= f[g]
    w2,U2,d2=top_vectors(S2,GROUPS)
    lab2,centres2=kmeans(unit_rows(U2),GROUPS,seed)
    V2=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d2 @ U2 / w2)
    gte2=((V2[:, None] - centres2[None]) ** 2).sum(2).argmin(1)
    S3=(S*f[:,None]+S*f[None,:])/2
    w3,U3,d3=top_vectors(S3,GROUPS)
    lab3,centres3=kmeans(unit_rows(U3),GROUPS,seed)
    V3=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d3 @ U3 / w3)
    gte3=((V3[:, None] - centres3[None]) ** 2).sum(2).argmin(1)
    return lab,gte,lab2,gte2,lab3,gte3

X,y,ch=load('autocorr')
f=folds(ch,1,9)
te=f[0]; tr=np.setdiff1d(np.arange(len(y)),te)
A,B=standardize(X[tr],X[te]); A=np.clip(A,-3,3); B=np.clip(B,-3,3)
lab,gte,lab2,gte2,lab3,gte3=base_vote(A,B,1,mode='boost')
print('base acc', hits(lab,gte,y[tr],y[te]).mean())
print('A within acc', hits(lab2,gte2,y[tr],y[te]).mean(), 'sizes', np.bincount(lab2,minlength=7).tolist())
print('B row acc', hits(lab3,gte3,y[tr],y[te]).mean(), 'sizes', np.bincount(lab3,minlength=7).tolist())
```

```
script: scripts/step03.py
exit code: 1   time: 2.01 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_472/scripts/step03.py", line 44, in <module>
    lab,gte,lab2,gte2,lab3,gte3=base_vote(A,B,1,mode='boost')
                                ~~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_472/scripts/step03.py", line 33, in base_vote
    S3=(S*f[:,None]+S*f[None,:])/2
        ~^~~~~~~~~~
ValueError: operands could not be broadcast together with shapes (384,384) (7,1) 

```

## run_python compare boost variants locally on autocorr

```python
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, load, standardize, folds, hits, GROUPS

def base_vote(Ztr, Zte, seed, maps=30, size=8, passes=100, mode='none'):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a = np.abs(Ztr[:,None,:]-W[None]).sum(2).argmin(1)
        b = np.abs(Zte[:,None,:]-W[None]).sum(2).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1),1))
        Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps
        T += Q[np.ix_(b,a)]/maps
    w,U,d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    if mode=='none': return lab,gte,None,None,None,None
    sizes=np.array([np.sum(lab==g) for g in range(GROUPS)])
    nz=sizes[sizes>0]
    med=float(np.median(nz))
    fg=np.array([(med/max(s,1))**0.3 for s in sizes])
    fr=fg[lab]
    S2=S.copy()
    for g in range(GROUPS):
        idx=np.where(lab==g)[0]
        if len(idx): S2[np.ix_(idx,idx)] *= fg[g]
    w2,U2,d2=top_vectors(S2,GROUPS)
    lab2,centres2=kmeans(unit_rows(U2),GROUPS,seed)
    V2=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d2 @ U2 / w2)
    gte2=((V2[:, None] - centres2[None]) ** 2).sum(2).argmin(1)
    S3=(S*fr[:,None]+S*fr[None,:])/2
    w3,U3,d3=top_vectors(S3,GROUPS)
    lab3,centres3=kmeans(unit_rows(U3),GROUPS,seed)
    V3=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d3 @ U3 / w3)
    gte3=((V3[:, None] - centres3[None]) ** 2).sum(2).argmin(1)
    return lab,gte,lab2,gte2,lab3,gte3

X,y,ch=load('autocorr')
f=folds(ch,1,9)
te=f[0]; tr=np.setdiff1d(np.arange(len(y)),te)
A,B=standardize(X[tr],X[te]); A=np.clip(A,-3,3); B=np.clip(B,-3,3)
lab,gte,lab2,gte2,lab3,gte3=base_vote(A,B,1,mode='boost')
print('base acc', hits(lab,gte,y[tr],y[te]).mean())
print('A within acc', hits(lab2,gte2,y[tr],y[te]).mean(), 'sizes', np.bincount(lab2,minlength=7).tolist())
print('B row acc', hits(lab3,gte3,y[tr],y[te]).mean(), 'sizes', np.bincount(lab3,minlength=7).tolist())
print('lab vs lab2 same?', np.array_equal(lab,lab2), 'changed', np.mean(lab!=lab2))
```

```
script: scripts/step04.py
exit code: 0   time: 2.09 s
--- stdout ---
base acc 0.9375
A within acc 0.9375 sizes [49, 80, 61, 38, 57, 54, 45]
B row acc 0.9375 sizes [80, 56, 54, 49, 45, 38, 62]
lab vs lab2 same? False changed 1.0

```

## run_python local score all sets seed1 candidate vs baseline

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, GROUPS

def candidate(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr, 1000*seed+i, 8, passes=100)
        a = np.abs(Ztr[:,None,:]-W[None]).sum(2).argmin(1)
        b = np.abs(Zte[:,None,:]-W[None]).sum(2).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1),1))
        Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/30
        T += Q[np.ix_(b,a)]/30
    w,U,d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    sizes=np.array([np.sum(lab==g) for g in range(GROUPS)])
    nz=sizes[sizes>0]
    med=float(np.median(nz))
    fg=np.array([(med/max(s,1))**0.3 for s in sizes])
    S2=S.copy()
    for g in range(GROUPS):
        idx=np.where(lab==g)[0]
        if len(idx): S2[np.ix_(idx,idx)] *= fg[g]
    w2,U2,d2=top_vectors(S2,GROUPS)
    lab2,centres2=kmeans(unit_rows(U2),GROUPS,seed)
    V2=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d2 @ U2 / w2)
    gte2=((V2[:, None] - centres2[None]) ** 2).sum(2).argmin(1)
    return lab2,gte2

def baseline(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

t=time.time()
print('candidate', ml.score(candidate, sets=ml.SETS, seeds=(1,), jobs=4))
print('time', time.time()-t)
t=time.time()
print('baseline', ml.score(baseline, sets=ml.SETS, seeds=(1,), jobs=4))
print('time', time.time()-t)
```

```
script: scripts/step05.py
exit code: 0   time: 43.55 s
--- stdout ---
candidate {'rqa': 0.6412037037037037, 'autocorr': 0.9004629629629629, 'spectr': 0.9837962962962963, 'mix': 0.9768518518518519, 'tsfresh': 0.9699074074074074, 'mean': 0.8944444444444445}
time 21.912585496902466
baseline {'rqa': 0.6319444444444444, 'autocorr': 0.8981481481481481, 'spectr': 0.9837962962962963, 'mix': 0.9768518518518519, 'tsfresh': 0.9699074074074074, 'mean': 0.8921296296296296}
time 21.552161931991577

```

## run_python local score seeds 2,3 candidate vs baseline

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, GROUPS

def candidate(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr, 1000*seed+i, 8, passes=100)
        a = np.abs(Ztr[:,None,:]-W[None]).sum(2).argmin(1)
        b = np.abs(Zte[:,None,:]-W[None]).sum(2).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1),1))
        Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/30
        T += Q[np.ix_(b,a)]/30
    w,U,d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    sizes=np.array([np.sum(lab==g) for g in range(GROUPS)])
    nz=sizes[sizes>0]
    med=float(np.median(nz))
    fg=np.array([(med/max(s,1))**0.3 for s in sizes])
    S2=S.copy()
    for g in range(GROUPS):
        idx=np.where(lab==g)[0]
        if len(idx): S2[np.ix_(idx,idx)] *= fg[g]
    w2,U2,d2=top_vectors(S2,GROUPS)
    lab2,centres2=kmeans(unit_rows(U2),GROUPS,seed)
    V2=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d2 @ U2 / w2)
    gte2=((V2[:, None] - centres2[None]) ** 2).sum(2).argmin(1)
    return lab2,gte2

def baseline(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

t=time.time()
print('candidate seeds2,3', ml.score(candidate, sets=ml.SETS, seeds=(2,3), jobs=4))
print('time', time.time()-t)
t=time.time()
print('baseline seeds2,3', ml.score(baseline, sets=ml.SETS, seeds=(2,3), jobs=4))
print('time', time.time()-t)
```

```
script: scripts/step06.py
exit code: 0   time: 83.13 s
--- stdout ---
candidate seeds2,3 {'rqa': 0.6319444444444444, 'autocorr': 0.9050925925925926, 'spectr': 0.9791666666666666, 'mix': 0.9791666666666666, 'tsfresh': 0.9675925925925926, 'mean': 0.8925925925925926}
time 41.54905962944031
baseline seeds2,3 {'rqa': 0.6388888888888888, 'autocorr': 0.9050925925925926, 'spectr': 0.9791666666666666, 'mix': 0.9791666666666666, 'tsfresh': 0.96875, 'mean': 0.8942129629629629}
time 41.4950008392334

```

## run_python test row scaling variants all sets seed1

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, GROUPS

def run_variant(Ztr, Zte, seed, kind):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr, 1000*seed+i, 8, passes=100)
        a = np.abs(Ztr[:,None,:]-W[None]).sum(2).argmin(1)
        b = np.abs(Zte[:,None,:]-W[None]).sum(2).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1),1))
        Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/30
        T += Q[np.ix_(b,a)]/30
    w,U,d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    sizes=np.array([np.sum(lab==g) for g in range(GROUPS)])
    nz=sizes[sizes>0]
    med=float(np.median(nz))
    fg=np.array([(med/max(s,1))**0.3 for s in sizes])
    fr=fg[lab]
    if kind=='within':
        S2=S.copy()
        for g in range(GROUPS):
            idx=np.where(lab==g)[0]
            if len(idx): S2[np.ix_(idx,idx)] *= fg[g]
    elif kind=='row':
        S2=S*fr[:,None]
    elif kind=='rowsym':
        S2=(S*fr[:,None]+S*fr[None,:])/2
    w2,U2,d2=top_vectors(S2,GROUPS)
    lab2,centres2=kmeans(unit_rows(U2),GROUPS,seed)
    V2=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d2 @ U2 / w2)
    gte2=((V2[:, None] - centres2[None]) ** 2).sum(2).argmin(1)
    return lab2,gte2

def score_kind(kind):
    return ml.score(lambda A,B,s: run_variant(A,B,s,kind), sets=ml.SETS, seeds=(1,), jobs=4)

for k in ['row','rowsym']:
    t=time.time(); print(k, score_kind(k), 'time', time.time()-t)
```

```
script: scripts/step07.py
exit code: 0   time: 45.72 s
--- stdout ---
row {'rqa': 0.6319444444444444, 'autocorr': 0.9027777777777778, 'spectr': 0.9837962962962963, 'mix': 0.9768518518518519, 'tsfresh': 0.9699074074074074, 'mean': 0.8930555555555555} time 23.576941967010498
rowsym {'rqa': 0.6273148148148148, 'autocorr': 0.9004629629629629, 'spectr': 0.9837962962962963, 'mix': 0.9768518518518519, 'tsfresh': 0.9699074074074074, 'mean': 0.8916666666666666} time 22.04147434234619

```

## score within-group co-association boost by small-group factor, then spectral re-embedding

```python
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    maps = 30
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a = np.abs(Ztr[:, None, :] - W[None]).sum(2).argmin(1)
        b = np.abs(Zte[:, None, :] - W[None]).sum(2).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    sizes = np.array([np.sum(lab == g) for g in range(GROUPS)])
    nz = sizes[sizes > 0]
    med = float(np.median(nz)) if len(nz) else 1.0
    fg = np.array([(med / max(s, 1)) ** 0.3 for s in sizes])
    S2 = S.copy()
    for g in range(GROUPS):
        idx = np.where(lab == g)[0]
        if len(idx):
            S2[np.ix_(idx, idx)] *= fg[g]
    w2, U2, d2 = top_vectors(S2, GROUPS)
    lab2, centres2 = kmeans(unit_rows(U2), GROUPS, seed)
    V2 = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d2 @ U2 / w2)
    gte2 = ((V2[:, None] - centres2[None]) ** 2).sum(2).argmin(1)
    return lab2, gte2
```

```
mean 0.8947, best so far 0.8944 on the same seeds: +0.0002 (standard error 0.0013; children better / worse: 11 / 10)
  rqa       0.6389  (+0.0012)
  autocorr  0.9062  (+0.0000)
  spectr    0.9815  (+0.0000)
  mix       0.9780  (+0.0000)
  tsfresh   0.9688  (+0.0000)
time 23.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the asymmetric co-association idea on top of the current best vote_links (30 maps, 8x8 grid, 100 passes). After the usual spectral embedding and k-means gave the 7 training groups, I computed group sizes, boosted each group's within-group entries of the averaged co-association matrix S by (median_group_size / group_size)^0.3, re-ran the spectral embedding on the boosted matrix, and re-placed the test rows in the new embedding.

Official score: mean 0.8947 vs current best 0.8944, i.e. +0.0002 with standard error 0.0013; only 11 children better vs 10 worse. Per-set changes were essentially zero (rqa +0.0012, all others 0.0000). So the idea does not meaningfully improve the method.

Most likely reason: the vote_links spectral embedding already separates the seven movement tasks well; the small-group under-representation is not the real bottleneck. Multiplying within-group co-association entries by a modest size-based factor only perturbs a few assignments and is largely absorbed by the row-normalization and spectral projection, so test placement does not improve. (guess)
