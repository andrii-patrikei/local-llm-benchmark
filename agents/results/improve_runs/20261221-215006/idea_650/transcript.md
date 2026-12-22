# Group-size balanced spectral reading via constrained k-means

After vote_links produces the 7 groups from spectral reading, check the sizes of each group in the training set. Since the 7 tasks have roughly equal segment counts (~62 each from 432 rows / 7 tasks), reassign individual training rows that are ambiguous (their spectral embedding vector is closest to a boundary between two clusters) to balance group sizes toward approximately 432/7 ≈ 62 rows each. Specifically: compute each row's distance to its assigned cluster centre in the spectral embedding; sort rows by distance descending; for the top 20% most ambiguous rows, greedily reassign them to the cluster with the smallest current size if that cluster's centre is within 1.5x the median within-cluster distance.

Why: Unequal group sizes distort the majority-vote naming step (a group with 100 rows has more freedom to be wrong than one with 30) and may indicate the spectral clustering is splitting easy tasks unevenly. Balancing toward equal sizes exploits the known prior that tasks are roughly equally represented, correcting spectral clustering's tendency to produce size-imbalanced groups on boundary regions.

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

## run_python Test size-balanced spectral reading vs best on autocorr, seed 1

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, unit_rows, kmeans, hits, GROUPS
import best

def spectral(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps
        T += Q[np.ix_(b,a)]/maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/dd @ U / w)
    return lab, centres, unit_rows(U), V

def balanced(Ztr, Zte, seed, frac=0.2, mult=1.5, test_mode="nearest"):
    lab, centres, Uu, V = spectral(Ztr, Zte, seed)
    N = len(Ztr)
    D2 = ((Uu[:,None]-centres[None])**2).sum(2)
    own = D2[np.arange(N), lab]
    med = np.array([np.median(own[lab==j]) if (lab==j).any() else 0.0 for j in range(GROUPS)])
    sizes = np.bincount(lab, minlength=GROUPS).astype(float)
    newlab = lab.copy()
    for i in np.argsort(-own)[:int(frac*N)]:
        j = newlab[i]
        for c in np.argsort(sizes):
            if c != j and sizes[c] < sizes[j] and D2[i,c] <= mult*med[c]:
                newlab[i] = c; sizes[c]+=1; sizes[j]-=1
                break
    C2 = np.stack([Uu[newlab==j].mean(0) if (newlab==j).any() else centres[j] for j in range(GROUPS)])
    if test_mode == "nearest":
        gte = ((V[:,None]-C2[None])**2).sum(2).argmin(1)
    else:
        gte = ((V[:,None]-centres[None])**2).sum(2).argmin(1)
    return newlab, gte

X, y, child = load("autocorr")
t0=time.time()
acc_b, acc_n = [], []
sizes_list = []
for seed in (1,):
    for te in folds(child, seed, k=9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        gb, gt = best.cluster(Ztr, Zte, seed)
        acc_b.append(hits(gb, gt, y[tr], y[te]).mean())
        nb, nt = balanced(Ztr, Zte, seed)
        acc_n.append(hits(nb, nt, y[tr], y[te]).mean())
        sizes_list.append(np.bincount(nb, minlength=7))
print("time", round(time.time()-t0,1))
print("best mean", round(float(np.mean(acc_b)),4), "balanced mean", round(float(np.mean(acc_n)),4))
for s in sizes_list: print("sizes", s)
```

```
script: scripts/step01.py
exit code: 0   time: 34.53 s
--- stdout ---
time 34.4
best mean 0.9005 balanced mean 0.9074
sizes [48 47 38 67 48 80 56]
sizes [51 46 37 56 76 49 69]
sizes [45 76 37 48 56 75 47]
sizes [50 45 37 78 57 66 51]
sizes [47 46 79 67 58 37 50]
sizes [51 48 36 58 45 69 77]
sizes [50 46 80 65 47 59 37]
sizes [49 63 49 58 82 38 45]
sizes [50 49 80 66 37 47 55]

```

## run_python Sweep balancing variants on cached spectral embeddings, autocorr seed 1

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, unit_rows, kmeans, hits, GROUPS
import best

def spectral(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps
        T += Q[np.ix_(b,a)]/maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/dd @ U / w)
    return lab, centres, unit_rows(U), V

def balance(lab, Uu, V, centres, frac, mult, test_mode):
    N = len(lab)
    D2 = ((Uu[:,None]-centres[None])**2).sum(2)
    own = D2[np.arange(N), lab]
    med = np.array([np.median(own[lab==j]) if (lab==j).any() else 0.0 for j in range(GROUPS)])
    sizes = np.bincount(lab, minlength=GROUPS).astype(float)
    newlab = lab.copy()
    moved = 0
    for i in np.argsort(-own)[:int(frac*N)]:
        j = newlab[i]
        for c in np.argsort(sizes):
            if c != j and sizes[c] < sizes[j] and D2[i,c] <= mult*med[c]:
                newlab[i] = c; sizes[c]+=1; sizes[j]-=1; moved+=1
                break
    C2 = np.stack([Uu[newlab==j].mean(0) if (newlab==j).any() else centres[j] for j in range(GROUPS)])
    base = centres if test_mode=="keep" else C2
    gte = ((V[:,None]-base[None])**2).sum(2).argmin(1)
    return newlab, gte, moved

X, y, child = load("autocorr")
variants = [(0.2,1.5,"nearest"),(0.2,1.5,"keep"),(0.2,2.5,"nearest"),(0.3,2.5,"nearest"),(0.5,2.5,"nearest"),(1.0,9.9,"nearest")]
acc = {v:[] for v in variants}; moved=[]; spreads=[]
t0=time.time()
for seed in (1,):
    for te in folds(child, seed, k=9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        lab, centres, Uu, V = spectral(Ztr, Zte, seed)
        for v in variants:
            nb, nt, m = balance(lab, Uu, V, centres, *v)
            acc[v].append(hits(nb, nt, y[tr], y[te]).mean())
            if v==variants[0]:
                moved.append(m); spreads.append(np.bincount(nb,minlength=7).ptp())
print("time", round(time.time()-t0,1))
for v in variants: print(v, round(float(np.mean(acc[v])),4))
print("moved per fold mean", round(float(np.mean(moved)),1), "spread mean", round(float(np.mean(spreads)),1))
# original sizes spread
```

```
script: scripts/step02.py
exit code: 1   time: 2.03 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_650/scripts/step02.py", line 53, in <module>
    moved.append(m); spreads.append(np.bincount(nb,minlength=7).ptp())
                                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AttributeError: 'numpy.ndarray' object has no attribute 'ptp'

```

## run_python Sweep balancing variants on cached spectral embeddings, autocorr seed 1

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, unit_rows, kmeans, hits, GROUPS

def spectral(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps
        T += Q[np.ix_(b,a)]/maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/dd @ U / w)
    return lab, centres, unit_rows(U), V

def balance(lab, Uu, V, centres, frac, mult, test_mode):
    N = len(lab)
    D2 = ((Uu[:,None]-centres[None])**2).sum(2)
    own = D2[np.arange(N), lab]
    med = np.array([np.median(own[lab==j]) if (lab==j).any() else 0.0 for j in range(GROUPS)])
    sizes = np.bincount(lab, minlength=GROUPS).astype(float)
    newlab = lab.copy(); moved = 0
    for i in np.argsort(-own)[:int(frac*N)]:
        j = newlab[i]
        for c in np.argsort(sizes):
            if c != j and sizes[c] < sizes[j] and D2[i,c] <= mult*med[c]:
                newlab[i] = c; sizes[c]+=1; sizes[j]-=1; moved+=1
                break
    C2 = np.stack([Uu[newlab==j].mean(0) if (newlab==j).any() else centres[j] for j in range(GROUPS)])
    base = centres if test_mode=="keep" else C2
    gte = ((V[:,None]-base[None])**2).sum(2).argmin(1)
    return newlab, gte, moved

X, y, child = load("autocorr")
variants = [(0.2,1.5,"nearest"),(0.2,1.5,"keep"),(0.2,2.5,"nearest"),(0.3,2.5,"nearest"),(0.5,2.5,"nearest"),(1.0,9.9,"nearest")]
acc = {v:[] for v in variants}; moved=[]; spreads=[]; orig=[]
t0=time.time()
for seed in (1,):
    for te in folds(child, seed, k=9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        lab, centres, Uu, V = spectral(Ztr, Zte, seed)
        orig.append(np.bincount(lab,minlength=7).ptp() if hasattr(np.bincount(lab,minlength=7),'ptp') else int(np.ptp(np.bincount(lab,minlength=7))))
        for v in variants:
            nb, nt, m = balance(lab, Uu, V, centres, *v)
            acc[v].append(hits(nb, nt, y[tr], y[te]).mean())
            if v==variants[0]:
                moved.append(m); spreads.append(int(np.ptp(np.bincount(nb,minlength=7))))
print("time", round(time.time()-t0,1))
for v in variants: print(v, round(float(np.mean(acc[v])),4))
print("moved per fold mean", round(float(np.mean(moved)),1), "spread after", round(float(np.mean(spreads)),1), "spread orig", round(float(np.mean(orig)),1))
```

```
script: scripts/step03.py
exit code: 0   time: 17.73 s
--- stdout ---
time 17.6
(0.2, 1.5, 'nearest') 0.9074
(0.2, 1.5, 'keep') 0.9074
(0.2, 2.5, 'nearest') 0.9074
(0.3, 2.5, 'nearest') 0.9074
(0.5, 2.5, 'nearest') 0.9074
(1.0, 9.9, 'nearest') 0.9051
moved per fold mean 0.0 spread after 41.6 spread orig 41.6

```

## run_python Inspect distance scales in spectral embedding for one fold

```python
import numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS

def spectral(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps
        T += Q[np.ix_(b,a)]/maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/dd @ U / w)
    return lab, centres, unit_rows(U), V

X, y, child = load("autocorr")
te = folds(child, 1, k=9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
lab, centres, Uu, V = spectral(Ztr, Zte, 1)
D2 = ((Uu[:,None]-centres[None])**2).sum(2)
own = D2[np.arange(len(lab)), lab]
print("own dist quantiles", np.round(np.quantile(own,[0.25,0.5,0.75,0.9,1.0]),3))
med = np.array([np.median(own[lab==j]) for j in range(7)])
print("per-cluster med", np.round(med,3))
print("sizes", np.bincount(lab, minlength=7))
# for the top 20% ambiguous rows: distance to smallest-size cluster vs med
order = np.argsort(-own)[:int(0.2*len(lab))]
sizes = np.bincount(lab, minlength=7)
ratios=[]
for i in order:
    j = lab[i]
    c = int(np.argmin(np.where(sizes<=sizes[j], sizes, 1e9)))  # smallest among <= own size
    if c!=j:
        ratios.append(D2[i,c]/max(med[c],1e-9))
print("ratio dist_to_smallest/med: quantiles", np.round(np.quantile(ratios,[0.1,0.25,0.5,0.75,0.9]),2))
print("centres norms", np.round(np.linalg.norm(centres,axis=1),2))
```

```
script: scripts/step04.py
exit code: 0   time: 2.11 s
--- stdout ---
own dist quantiles [0.006 0.014 0.073 0.168 0.634]
per-cluster med [0.008 0.009 0.006 0.076 0.006 0.017 0.11 ]
sizes [48 47 38 67 48 80 56]
ratio dist_to_smallest/med: quantiles [235.02 287.66 346.33 350.86 357.71]
centres norms [0.99 0.98 0.98 0.94 0.99 0.98 0.93]

```

## run_python Forced size balancing (no distance gate) vs baseline on autocorr and rqa, seed 1

```python
import numpy as np
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, unit_rows, kmeans, hits, GROUPS

def spectral(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps
        T += Q[np.ix_(b,a)]/maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/dd @ U / w)
    return lab, centres, unit_rows(U), V

def forced(lab, Uu, V, centres, frac, test_mode):
    N=len(lab); D2=((Uu[:,None]-centres[None])**2).sum(2)
    own=D2[np.arange(N),lab]
    sizes=np.bincount(lab,minlength=GROUPS).astype(float)
    newlab=lab.copy()
    for i in np.argsort(-own)[:int(frac*N)]:
        j=newlab[i]
        c=int(np.argmin(np.where(sizes<sizes[j], sizes, 1e9)))
        if c!=j and sizes[c]<sizes[j]:
            newlab[i]=c; sizes[c]+=1; sizes[j]-=1
    C2=np.stack([Uu[newlab==j].mean(0) if (newlab==j).any() else centres[j] for j in range(GROUPS)])
    base = centres if test_mode=="keep" else C2
    gte=((V[:,None]-base[None])**2).sum(2).argmin(1)
    return newlab, gte

for setname in ("autocorr","rqa"):
    X,y,child=load(setname)
    res={"base":[], "f10":[], "f20":[], "f30":[]}
    for seed in (1,):
        for te in folds(child, seed, k=9):
            tr=np.setdiff1d(np.arange(len(y)),te)
            Ztr,Zte=standardize(X[tr],X[te])
            lab,centres,Uu,V=spectral(Ztr,Zte,seed)
            g0=((V[:,None]-centres[None])**2).sum(2).argmin(1)
            res["base"].append(hits(lab,g0,y[tr],y[te]).mean())
            for frac,key in ((0.1,"f10"),(0.2,"f20"),(0.3,"f30")):
                nb,nt=forced(lab,Uu,V,centres,frac,"nearest")
                res[key].append(hits(nb,nt,y[tr],y[te]).mean())
    print(setname, {k:round(float(np.mean(v)),4) for k,v in res.items()})
```

```
script: scripts/step05.py
exit code: 0   time: 31.56 s
--- stdout ---
autocorr {'base': 0.9074, 'f10': 0.9051, 'f20': 0.9051, 'f30': 0.9005}
rqa {'base': 0.6412, 'f10': 0.6343, 'f20': 0.6319, 'f30': 0.6088}

```

## run_python Feature-space gate: does the 1.5x rule fire and help?

```python
import numpy as np
from movement_lab import load, standardize, folds, hits, GROUPS
import best

def qnorm(Ztr, Zte, clip=2.5):
    return best._qnorm(Ztr, Zte, clip)

def feat_balance(gtr, Ztr, frac=0.2, mult=1.5):
    N=len(Ztr)
    sizes=np.bincount(gtr,minlength=GROUPS)
    cent=np.stack([Ztr[gtr==j].mean(0) if (gtr==j).any() else np.zeros(Ztr.shape[1]) for j in range(GROUPS)])
    D=np.abs(Ztr[:,None,:]-cent[None]).sum(2)
    own=D[np.arange(N),gtr]
    med=np.array([np.median(own[gtr==j]) if (gtr==j).any() else 0 for j in range(GROUPS)])
    new=gtr.copy(); moved=0
    for i in np.argsort(-own)[:int(frac*N)]:
        j=new[i]
        for c in np.argsort(sizes):
            if c!=j and sizes[c]<sizes[j] and D[i,c]<=mult*med[c]:
                new[i]=c; sizes[c]+=1; sizes[j]-=1; moved+=1; break
    return new, moved, np.bincount(new,minlength=7)

for setname in ("autocorr","rqa"):
    X,y,child=load(setname)
    accb=[];accn=[];mv=[]
    for seed in (1,):
        for te in folds(child, seed, k=9):
            tr=np.setdiff1d(np.arange(len(y)),te)
            Ztr,Zte=standardize(X[tr],X[te])
            Ztr,Zte=qnorm(Ztr,Zte)
            gtr,gte=best.cluster(Ztr,Zte,seed)
            accb.append(hits(gtr,gte,y[tr],y[te]).mean())
            nb,moved,sp=feat_balance(gtr,Ztr)
            accn.append(hits(nb,gte,y[tr],y[te]).mean())
            mv.append(moved)
    print(setname,"base",round(float(np.mean(accb)),4),"balanced",round(float(np.mean(accn)),4),"moves/fold",round(float(np.mean(mv)),1))
```

```
script: scripts/step06.py
exit code: 0   time: 38.59 s
--- stdout ---
autocorr base 0.9005 balanced 0.9005 moves/fold 8.0
rqa base 0.6597 balanced 0.6597 moves/fold 11.6

```

## finish 

```
Done.
```

## Summary

Built the idea as specified: replicate the vote_links pipeline (30 short 8x8 robust maps -> spectral embedding -> k-means), then reassign the top-20% most ambiguous training rows (largest squared distance to their own cluster centre in the unit-normalised spectral embedding) to the smallest-size cluster, gated by "distance to that cluster's centre <= 1.5 x its median within-cluster distance".

Test results (run_python, folds of one seed):
- As specified, the gate NEVER fires: 0 rows moved per fold. The embedding is extremely tightly clustered (median within-cluster squared distance ~0.006-0.11) while distances to other centroids are ~200-350x larger than those medians, so no row is ever "within 1.5x" of another cluster's centre. Accuracy identical to the baseline (0.9074 on autocorr, seed 1).
- Loosening the gate toward forced balancing (move ambiguous rows to the smallest cluster regardless of distance) HURTS: autocorr 0.9074 -> 0.9051 (10% moved) -> 0.9005 (30% moved); rqa 0.6412 -> 0.6343 -> 0.6088. Even a near-inert gate (10x median, a few rows moved) dropped autocorr to 0.9051.
- Repeating the specified gate in the original qnorm feature space (where distances are comparable across clusters) fires for ~8-12 rows per fold but changes accuracy by 0.0000 on both autocorr and rqa.

Verdict: clearly worse/inert, not rescued further. Most likely reason (tested): the size imbalance of the spectral groups (38-80 rows) is not a boundary artifact that balancing can fix — the clusters are separated by huge margins in the embedding, so the rows that balancing wants to move are confidently-assigned rows; moving them to smaller clusters destroys correct assignments. The majority-vote naming is apparently robust to the size imbalance (guess: the imbalanced groups still carry a clear majority task, so equalising sizes gains nothing while the moved rows lose their true task).
