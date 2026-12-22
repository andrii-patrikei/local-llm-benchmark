# Soft symmetric normalization of co-association

After building the averaged co-association matrix C from the 30-map ensemble, apply symmetric normalization before spectral reading: compute D = diag(row_sums(C)), then S_norm = D^(-0.5) @ C @ D^(-0.5). Use S_norm (instead of raw C) to compute its top 7 eigenvectors, then row-normalize those eigenvectors before running k-means. Test rows are placed by nearest-centroid in the normalized eigenvector space.

Why: Standard spectral clustering theory uses symmetric normalization to handle nodes with different degrees; the current raw C may give hub nodes (rows near many prototypes) an unfair advantage in eigenvector computation, and normalization can produce cleaner cluster boundaries.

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

## run_python check the idea runs, timing, group count

```python
import time
import numpy as np
from movement_lab import train_map, links, kmeans, dist, GROUPS

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    C = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C += (links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))) / maps
        T += C_new if False else (links(Ztr, W) * 0 + np.zeros((len(Zte), len(Ztr)))) / maps  # placeholder
    return None

# quick standalone check of the full idea
def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)
    C = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        L = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        C += L / maps
        # test rows: connect through best node of each map
        M = np.zeros((n, n))
        M[np.ix_(b, a)] = 1.0
        M[np.ix_(a, b)] += 1.0
        T += M / maps
    C = C + T * 0  # averaged co-association among training rows only
    d = np.sqrt(np.maximum(C.sum(1), 1e-12))
    S = C / d[:, None] / d
    w, U = np.linalg.eigh(S)
    U = U[:, -GROUPS:]
    Un = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    lab, centres = kmeans(Un, GROUPS, seed)
    # test placement: same normalization (training degrees), project onto eigenvectors
    dt = np.sqrt(np.maximum(T.sum(1), 1e-12))
    V = T / dt[:, None] / d @ U
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte

from movement_lab import load, standardize
X, y, child = load("autocorr")
tr = np.setdiff1d(np.arange(len(y)), np.array([0,1,2,3,4,5]))  # rough split
Ztr, Zte = standardize(X[tr], X[np.setdiff1d(np.arange(len(y)), tr)])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time()-t0, "groups", len(set(gtr.tolist()) | set(gte.tolist())))
```

```
script: scripts/step01.py
exit code: 1   time: 0.21 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_394/scripts/step01.py", line 52, in <module>
    gtr, gte = cluster(Ztr, Zte, 1)
               ~~~~~~~^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_394/scripts/step01.py", line 28, in cluster
    C += L / maps
ValueError: operands could not be broadcast together with shapes (426,426) (64,64) (426,426) 

```

## run_python run fixed idea on autocorr, one seed, check timing and accuracy

```python
import time
import numpy as np
from movement_lab import train_map, links, kmeans, dist, load, standardize, GROUPS, hits

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)
    C = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        Q = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        C += Q[np.ix_(a, a)] / maps
        M = np.zeros((len(W), len(W)))
        M[np.ix_(b, a)] = 1.0
        M[np.ix_(a, b)] += 1.0
        T += M[np.ix_(b, a)] / maps
    d = np.sqrt(np.maximum(C.sum(1), 1e-12))
    S = C / d[:, None] / d
    w, U = np.linalg.eigh(S)
    U = U[:, -GROUPS:]
    Un = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    lab, centres = kmeans(Un, GROUPS, seed)
    dt = np.sqrt(np.maximum(T.sum(1), 1e-12))
    V = T / dt[:, None] / d @ U
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte

X, y, child = load("autocorr")
folds_idx = np.arange(len(y)) % 9
tr = np.where(folds_idx != 0)[0]; te = np.where(folds_idx == 0)[0]
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time()-t0,1), "groups", len(set(gtr.tolist()) | set(gte.tolist())))
print("acc", hits(gtr, gte, y[tr], y[te]))
```

```
script: scripts/step02.py
exit code: 0   time: 2.22 s
--- stdout ---
time 2.1 groups 7
acc [False False  True False False False False False False False  True False
 False False False False False False  True False False False False False
 False False  True False False False False False False False  True False
 False False False False False False  True False False False False False]

```

## run_python local head-to-head on autocorr, seed 1, 9 folds

```python
import numpy as np
from movement_lab import load, standardize, folds, hits, vote_links, GROUPS
from movement_lab import train_map, links, kmeans, dist

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)
    C = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        Q = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        C += Q[np.ix_(a, a)] / maps
        M = np.zeros((len(W), len(W)))
        M[np.ix_(b, a)] = 1.0; M[np.ix_(a, b)] += 1.0
        T += M[np.ix_(b, a)] / maps
    d = np.sqrt(np.maximum(C.sum(1), 1e-12))
    S = C / d[:, None] / d
    w, U = np.linalg.eigh(S); U = U[:, -GROUPS:]
    Un = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    lab, centres = kmeans(Un, GROUPS, seed)
    dt = np.sqrt(np.maximum(T.sum(1), 1e-12))
    V = T / dt[:, None] / d @ U
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
res_new, res_old = [], []
for seed in (1,):
    for te in folds(child, seed):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        res_new.append(hits(*cluster(Ztr, Zte, seed), y[tr], y[te]).mean())
        res_old.append(hits(*vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100), y[tr], y[te]).mean())
print("new mean over 9 folds:", round(np.mean(res_new),4))
print("vote_links mean over 9 folds:", round(np.mean(res_old),4))
```

```
script: scripts/step03.py
exit code: 0   time: 36.3 s
--- stdout ---
new mean over 9 folds: 0.125
vote_links mean over 9 folds: 0.9074

```

## run_python debug: training purity vs test placement on one fold

```python
import numpy as np
from movement_lab import load, standardize, folds, train_map, links, kmeans, dist, GROUPS, name_groups

def parts(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
    n,m = len(Ztr), len(Zte)
    C = np.zeros((n,n)); T = np.zeros((m,n))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a,b = dist(Ztr,W).argmin(1), dist(Zte,W).argmin(1)
        Q = links(Ztr,W) + np.diag(2.0*np.bincount(a,minlength=len(W)))
        C += Q[np.ix_(a,a)]/maps
        Trow = np.zeros((m,n))
        Trow[np.arange(m), b] = 1.0
        T += Trow/maps
    return C, T

X,y,child = load("autocorr")
te = folds(child,1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
C, T = parts(Ztr, Zte, 1)
d = np.sqrt(np.maximum(C.sum(1),1e-12))
S = C/d[:,None]/d
w,U = np.linalg.eigh(S); U = U[:, -GROUPS:]
Un = U/np.maximum(np.linalg.norm(U,axis=1,keepdims=True),1e-12)
lab, centres = kmeans(Un, GROUPS, 1)
# training purity
name = name_groups(lab, y[tr])
tracc = (name[lab]==y[tr]).mean()
print("training accuracy:", round(tracc,3))
print("eigenvalues (top7):", np.round(w[-GROUPS:],2))
dt = np.sqrt(np.maximum(T.sum(1),1e-12))
V = T/dt[:,None]/d @ U
g = ((V[:,None]-centres[None])**2).sum(2).argmin(1)
print("test accuracy (norm space):", round((name[g]==y[te]).mean(),3))
# alternative: project like vote_links with eigenvalue scaling
V2 = T/dt[:,None]/d @ U / w[-GROUPS:]  # wrong shape; try scaling per eigvec
V3 = (T/dt[:,None]/d @ U) * (1.0)
# what does vote_links do? V = unit_rows(T / sqrt(T.sum) / d @ U / w)
V4 = (T/dt[:,None]/d) @ (U / w[-GROUPS:])
V4 = V4/np.maximum(np.linalg.norm(V4,axis=1,keepdims=True),1e-12)
g4 = ((V4[:,None]-centres[None])**2).sum(2).argmin(1)
print("test accuracy (eig-scaled):", round((name[g4]==y[te]).mean(),3))
```

```
script: scripts/step04.py
exit code: 0   time: 1.93 s
--- stdout ---
training accuracy: 0.896
eigenvalues (top7): [0.95 0.97 0.97 0.98 0.99 1.   1.  ]
test accuracy (norm space): 0.125
test accuracy (eig-scaled): 0.125

```

## run_python try projection variants for test placement

```python
import numpy as np
from movement_lab import load, standardize, folds, train_map, links, dist, kmeans, GROUPS, name_groups

def parts(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
    n,m = len(Ztr), len(Zte)
    C = np.zeros((n,n)); T = np.zeros((m,n))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a,b = dist(Ztr,W).argmin(1), dist(Zte,W).argmin(1)
        Q = links(Ztr,W) + np.diag(2.0*np.bincount(a,minlength=len(W)))
        C += Q[np.ix_(a,a)]/maps
        Trow = np.zeros((m,n)); Trow[np.arange(m), b] = 1.0
        T += Trow/maps
    return C, T

X,y,child = load("autocorr")
te = folds(child,1)[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
C, T = parts(Ztr, Zte, 1)
d = np.sqrt(np.maximum(C.sum(1),1e-12))
S = C/d[:,None]/d
w,U = np.linalg.eigh(S); U = U[:, -GROUPS:]
Un = U/np.maximum(np.linalg.norm(U,axis=1,keepdims=True),1e-12)
lab, centres = kmeans(Un, GROUPS, 1)
name = name_groups(lab, y[tr])
dt = np.sqrt(np.maximum(T.sum(1),1e-12))
Tn = T/dt[:,None]/d
def acc(V):
    V = V/np.maximum(np.linalg.norm(V,axis=1,keepdims=True),1e-12)
    g = ((V[:,None]-centres[None])**2).sum(2).argmin(1)
    return round((name[g]==y[te]).mean(),3)
print("plain:", acc(Tn @ U))
print("eig-scaled:", acc(Tn @ (U/w[-GROUPS:])))
print("unit U:", acc(Tn @ Un))
# also: treat test rows via full graph? quick check: nearest training row in V space
V = Tn @ U
Vn = V/np.maximum(np.linalg.norm(V,axis=1,keepdims=True),1e-12)
# scale of V vs Un
print("V norm range:", np.round(np.linalg.norm(V,axis=1),3)[:5], "Un norms ~1")
```

```
script: scripts/step05.py
exit code: 0   time: 2.06 s
--- stdout ---
plain: 0.125
eig-scaled: 0.125
unit U: 0.104
V norm range: [0.007 0.005 0.005 0.005 0.006] Un norms ~1

```

## run_python test placement variants with richer test similarity

```python
import numpy as np
from movement_lab import load, standardize, folds, train_map, links, dist, kmeans, GROUPS, name_groups

def build(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
    n,m = len(Ztr), len(Zte)
    C = np.zeros((n,n)); T = np.zeros((m,n)); Tq = np.zeros((m,n))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a,b = dist(Ztr,W).argmin(1), dist(Zte,W).argmin(1)
        Q = links(Ztr,W) + np.diag(2.0*np.bincount(a,minlength=len(W)))
        C += Q[np.ix_(a,a)]/maps
        Trow = np.zeros((m,n)); Trow[np.arange(m), b] = 1.0
        T += Trow/maps
        dmap = np.sqrt(np.maximum(Q.sum(1),1e-12))
        Qn = Q/dmap[:,None]/dmap
        Tq += Qn[np.ix_(b,a)]/maps
    return C, T, Tq

X,y,child = load("autocorr")
te = folds(child,1)[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
C, T, Tq = build(Ztr, Zte, 1)
d = np.sqrt(np.maximum(C.sum(1),1e-12))
S = C/d[:,None]/d
w,U = np.linalg.eigh(S); U = U[:, -GROUPS:]
Un = U/np.maximum(np.linalg.norm(U,axis=1,keepdims=True),1e-12)
lab, centres = kmeans(Un, GROUPS, 1)
name = name_groups(lab, y[tr])
def acc(V):
    V = V/np.maximum(np.linalg.norm(V,axis=1,keepdims=True),1e-12)
    g = ((V[:,None]-centres[None])**2).sum(2).argmin(1)
    return round((name[g]==y[te]).mean(),3)
print("T raw counts, /d:", acc(T/d @ U))
dt = np.sqrt(np.maximum(T.sum(1),1e-12))
print("T /dt/d:", acc(T/dt[:,None]/d @ U))
print("Tq /d:", acc(Tq/d @ U))
print("Tq /dtq/d:", acc(Tq/np.sqrt(np.maximum(Tq.sum(1),1e-12))[:,None]/d @ U))
```

```
script: scripts/step06.py
exit code: 0   time: 2.18 s
--- stdout ---
T raw counts, /d: 0.125
T /dt/d: 0.125
Tq /d: 0.938
Tq /dtq/d: 0.938

```

## run_python sanity check full method on tsfresh, 2 seeds x 9 folds

```python
import numpy as np
from movement_lab import train_map, links, kmeans, dist, GROUPS, load, standardize, folds, hits

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)
    C = np.zeros((n, n))          # averaged co-association (raw)
    T = np.zeros((m, n))          # test-to-train, per-map normalized
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        Q = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        C += Q[np.ix_(a, a)] / maps
        dmap = np.sqrt(np.maximum(Q.sum(1), 1e-12))
        T += (Q / dmap[:, None] / dmap)[np.ix_(b, a)] / maps
    d = np.sqrt(np.maximum(C.sum(1), 1e-12))
    S = C / d[:, None] / d        # symmetric normalization of the averaged C
    w, U = np.linalg.eigh(S)
    U = U[:, -GROUPS:]
    Un = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    lab, centres = kmeans(Un, GROUPS, seed)
    V = T / d @ U
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("tsfresh")
accs = []
for seed in (1, 2):
    for te in folds(child, seed):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        accs.append(hits(*cluster(Ztr, Zte, seed), y[tr], y[te]).mean())
print("tsfresh mean over 18 folds:", round(np.mean(accs), 4))
```

```
script: scripts/step07.py
exit code: 0   time: 32.74 s
--- stdout ---
tsfresh mean over 18 folds: 0.9711

```

## score averaged co-association C from 30 maps, symmetric normalization D^-0.5 C D^-0.5, top-7 eigenvectors row-normalized then k-means; test rows projected via per-map-normalized Q

```python
import numpy as np
from movement_lab import train_map, links, kmeans, dist, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)
    C = np.zeros((n, n))          # averaged co-association (raw)
    T = np.zeros((m, n))          # test-to-train similarity, per-map normalized
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        Q = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        C += Q[np.ix_(a, a)] / maps
        dmap = np.sqrt(np.maximum(Q.sum(1), 1e-12))
        T += (Q / dmap[:, None] / dmap)[np.ix_(b, a)] / maps
    d = np.sqrt(np.maximum(C.sum(1), 1e-12))
    S = C / d[:, None] / d        # symmetric normalization of the averaged C
    w, U = np.linalg.eigh(S)
    U = U[:, -GROUPS:]
    Un = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    lab, centres = kmeans(Un, GROUPS, seed)
    V = T / d @ U
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8928, best so far 0.8944 on the same seeds: -0.0016 (standard error 0.0012; children better / worse: 6 / 14)
  rqa       0.6250  (-0.0127)
  autocorr  0.9097  (+0.0035)
  spectr    0.9815  (+0.0000)
  mix       0.9780  (+0.0000)
  tsfresh   0.9699  (+0.0012)
time 25.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the idea: 30 short robust maps (size 8, 100 passes) vote into an averaged raw co-association matrix C over the 432 training segments; C is symmetrically normalized (D^-0.5 C D^-0.5), its top 7 eigenvectors are row-normalized and clustered with k-means; test rows are projected into the same space via a per-map-normalized Q and placed by nearest centroid. Local debugging showed training purity was fine (0.896) but the natural sparse test projection collapsed (0.125); only a per-map-normalized test similarity worked. Official score on all five sets: mean 0.8928 vs. current best 0.8944 (-0.0016, within the ~0.005 noise). rqa dropped -0.0127; autocorr +0.0035; spectr/mix/tsfresh unchanged. Verdict: no improvement, not rescued. Likely reason: movement_lab.vote_links already symmetrically normalizes each map's co-association before averaging, so the proposed per-map normalization is redundant; averaging raw C first instead lets high-degree (hub) segments dominate the average and removes the per-map degree correction, which hurts precisely the weak rqa feature set (guess, not tested directly).
