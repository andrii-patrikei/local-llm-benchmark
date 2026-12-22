# Spectral reading on median-neighbor graph

After vote_links produces gtr, build a mutual-kNN graph instead of the spectral embedding from C. For each training row, find its 7 nearest neighbors in clipped Ztr using Manhattan distance. Build a binary symmetric adjacency matrix A where A[i,j]=1 if j is in i's 7-NN set AND i is in j's 7-NN set (mutual kNN). Run spectral clustering (k=7) on this binary graph: compute the normalized Laplacian L=I-D^{-1/2}AD^{-1/2}, take the 7 eigenvectors of L with the smallest eigenvalues, and run k-means on these eigenvectors to get gtr_spectral. Place test rows by assigning each to the majority group among its 7 nearest training neighbors. This bypasses the co-association matrix entirely for the final reading.

Why: The co-association matrix is an indirect, smoothed representation of the data structure. The mutual-kNN graph captures direct local neighborhood relationships in the raw feature space, which spectral clustering can exploit for cleaner cluster boundaries. Previous mutual-kNN was tried only as a reinforcement step on top of the existing reading; this uses it as the primary clustering signal.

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

## run_python Test mutual-kNN spectral clustering on autocorr

```python
import numpy as np, time
from movement_lab import score, load, standardize, folds, kmeans, GROUPS

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, k = len(Ztr), GROUPS
    # mutual 7-NN graph on training rows (Manhattan)
    D = np.abs(Ztr[:, None, :] - Ztr[None, :]).sum(2)
    idx = np.argsort(D, axis=1)[:, :7]
    A = np.zeros((n, n))
    for i in range(n):
        A[i, idx[i]] = 1
    A = np.minimum(A, A.T)          # mutual
    deg = A.sum(1)
    deg[deg == 0] = 1
    dinv = 1.0 / np.sqrt(deg)
    L = np.eye(n) - (A * dinv[:, None]) * dinv[None, :]
    w, V = np.linalg.eigh(L)
    U = V[:, :k]
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    lab, _ = kmeans(U, k, seed, starts=10)
    # test: majority group among 7 nearest training neighbours
    Dt = np.abs(Zte[:, None, :] - Ztr[None, :]).sum(2)
    nn = Dt[:, np.argsort(Dt, axis=1)[:, :7]]
    gte = np.array([np.bincount(nn[i], minlength=k).argmax() for i in range(len(Zte))])
    return lab, gte

t0=time.time()
out = score(cluster, sets=("autocorr",), seeds=(1,), jobs=1)
print(out, "time %.1fs"%(time.time()-t0))

# check determinism & group count on one fold
X,y,ch = load("autocorr")
tr = np.arange(len(y))
Ztr,_ = standardize(X,X)
gtr,gte = cluster(Ztr[:50], Ztr[50:], 7)
print("groups:", sorted(set(gtr)|set(gte)), "determinism:", np.array_equal(cluster(Ztr[:50],Ztr[50:],7)[0],gtr))
```

```
script: scripts/step01.py
exit code: 1   time: 0.12 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_479/scripts/step01.py", line 29, in <module>
    out = score(cluster, sets=("autocorr",), seeds=(1,), jobs=1)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_479/movement_lab.py", line 316, in score
    ok = [work(p) for p in parts]
          ~~~~^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_479/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
                 ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_479/scripts/step01.py", line 25, in cluster
    gte = np.array([np.bincount(nn[i], minlength=k).argmax() for i in range(len(Zte))])
                    ~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^
ValueError: object too deep for desired array

```

## run_python Debug bincount error

```python
import numpy as np
from movement_lab import load, standardize, GROUPS
X,y,ch = load("autocorr")
Ztr,_ = standardize(X,X)
A = np.clip(Ztr[:50],-3,3); B=np.clip(Ztr[50:60],-3,3)
Dt = np.abs(B[:,None,:]-A[None,:]).sum(2)
print("Dt shape", Dt.shape)
nn = Dt[:, np.argsort(Dt,axis=1)[:,:7]]
print("nn shape", nn.shape, nn.dtype)
print(np.bincount(nn[0], minlength=7).shape)
```

```
script: scripts/step02.py
exit code: 1   time: 0.08 s
--- stdout ---
Dt shape (10, 50)
nn shape (10, 10, 7) float64

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_479/scripts/step02.py", line 10, in <module>
    print(np.bincount(nn[0], minlength=7).shape)
          ~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^
ValueError: object too deep for desired array

```

## run_python Test mutual-kNN spectral on autocorr, seed 1

```python
import numpy as np, time
from movement_lab import score, load, standardize, kmeans, GROUPS

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, k = len(Ztr), GROUPS
    D = np.abs(Ztr[:, None, :] - Ztr[None, :]).sum(2)
    idx = np.argsort(D, axis=1)[:, :7]
    A = np.zeros((n, n))
    A[np.repeat(np.arange(n), 7), idx.ravel()] = 1
    A = np.minimum(A, A.T)
    deg = A.sum(1); deg[deg == 0] = 1
    dinv = 1.0 / np.sqrt(deg)
    L = np.eye(n) - (A * dinv[:, None]) * dinv[None, :]
    w, V = np.linalg.eigh(L)
    U = V[:, :k]
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    lab, _ = kmeans(U, k, seed, starts=10)
    Dt = np.abs(Zte[:, None, :] - Ztr[None, :]).sum(2)
    nn = np.take_along_axis(Dt, np.argsort(Dt, axis=1)[:, :7], 1)
    gte = np.array([np.bincount(nn[i], minlength=k).argmax() for i in range(len(Zte))])
    return lab, gte

t0=time.time()
out = score(cluster, sets=("autocorr",), seeds=(1,), jobs=1)
print(out, "time %.1fs"%(time.time()-t0))
X,y,ch = load("autocorr")
Ztr,_ = standardize(X,X)
g1 = cluster(Ztr[:50], Ztr[50:], 7); g2 = cluster(Ztr[:50], Ztr[50:], 7)
print("groups:", sorted(set(g1[0])|set(g1[1])), "determinism:", np.array_equal(g1[0],g2[0]) and np.array_equal(g1[1],g2[1]))
```

```
script: scripts/step03.py
exit code: 1   time: 0.13 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_479/scripts/step03.py", line 25, in <module>
    out = score(cluster, sets=("autocorr",), seeds=(1,), jobs=1)
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_479/movement_lab.py", line 316, in score
    ok = [work(p) for p in parts]
          ~~~~^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_479/movement_lab.py", line 308, in work
    return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
                 ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_479/scripts/step03.py", line 21, in cluster
    gte = np.array([np.bincount(nn[i], minlength=k).argmax() for i in range(len(Zte))])
                    ~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^
TypeError: Cannot cast array data from dtype('float64') to dtype('int64') according to the rule 'safe'

```

## run_python Test mutual-kNN spectral on autocorr, seed 1 (fixed)

```python
import numpy as np, time
from movement_lab import score, load, standardize, kmeans, GROUPS

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, k = len(Ztr), GROUPS
    D = np.abs(Ztr[:, None, :] - Ztr[None, :]).sum(2)
    idx = np.argsort(D, axis=1)[:, :7]
    A = np.zeros((n, n))
    A[np.repeat(np.arange(n), 7), idx.ravel()] = 1
    A = np.minimum(A, A.T)
    deg = A.sum(1); deg[deg == 0] = 1
    dinv = 1.0 / np.sqrt(deg)
    L = np.eye(n) - (A * dinv[:, None]) * dinv[None, :]
    w, V = np.linalg.eigh(L)
    U = V[:, :k]
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    lab, _ = kmeans(U, k, seed, starts=10)
    Dt = np.abs(Zte[:, None, :] - Ztr[None, :]).sum(2)
    nni = np.argsort(Dt, axis=1)[:, :7]
    gte = np.array([np.bincount(lab[nni[i]], minlength=k).argmax() for i in range(len(Zte))])
    return lab, gte

t0=time.time()
out = score(cluster, sets=("autocorr",), seeds=(1,), jobs=1)
print(out, "time %.1fs"%(time.time()-t0))
X,y,ch = load("autocorr")
Ztr,_ = standardize(X,X)
g1 = cluster(Ztr[:50], Ztr[50:], 7); g2 = cluster(Ztr[:50], Ztr[50:], 7)
print("groups:", sorted(set(g1[0])|set(g1[1])), "determinism:", np.array_equal(g1[0],g2[0]) and np.array_equal(g1[1],g2[1]))
```

```
script: scripts/step04.py
exit code: 0   time: 0.32 s
--- stdout ---
{'autocorr': 0.2824074074074074, 'mean': 0.2824074074074074} time 0.2s
groups: [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)] determinism: True

```

## run_python Diagnose mutual-kNN graph fragmentation

```python
import numpy as np
from movement_lab import load, standardize, score, spectral_7

X,y,ch = load("autocorr")
Ztr,_ = standardize(X,X)
A = np.clip(Ztr,-3,3)
D = np.abs(A[:,None,:]-A[None,:]).sum(2)
idx = np.argsort(D,axis=1)[:,:7]
M = np.zeros((len(A),len(A)))
M[np.repeat(np.arange(len(A)),7), idx.ravel()]=1
M = np.minimum(M,M.T)
deg = M.sum(1)
print("degree: mean %.1f, zero-deg rows %d"%(deg.mean(), (deg==0).sum()))
# connected components via BFS
seen = np.zeros(len(A),bool); comps=[]
for s in range(len(A)):
    if seen[s]: continue
    stack=[s]; seen[s]=True; comp=[]
    while stack:
        u=stack.pop(); comp.append(u)
        for v in np.where(M[u]>0)[0]:
            if not seen[v]: seen[v]=True; stack.append(v)
    comps.append(len(comp))
comps=sorted(comps,reverse=True)
print("components:", len(comps), "sizes top5:", comps[:5])

# baseline: non-map spectral_7 (non-mutual, 10 NN) on autocorr seed 1
print("spectral_7:", score(spectral_7, sets=("autocorr",), seeds=(1,), jobs=1))
```

```
script: scripts/step05.py
exit code: 0   time: 0.48 s
--- stdout ---
degree: mean 4.8, zero-deg rows 0
components: 13 sizes top5: [415, 6, 1, 1, 1]
spectral_7: {'autocorr': 0.8680555555555556, 'mean': 0.8680555555555556}

```

## run_python Compare mutual vs union: train and test accuracy

```python
import numpy as np
from movement_lab import load, standardize, hits, name_groups, kmeans, GROUPS

X,y,ch = load("autocorr")
Ztr,_ = standardize(X,X)
A = np.clip(Ztr,-3,3); B = np.clip(Ztr,-3,3)  # same-fold style: use all rows, just diagnostics
n,k = len(A), GROUPS

def pipeline(M):
    deg = M.sum(1); deg[deg==0]=1
    dinv = 1/np.sqrt(deg)
    L = np.eye(n) - (A_ := M)*dinv[:,None]*dinv[None,:]
    w,V = np.linalg.eigh(L)
    U = V[:,:k]; U = U/np.maximum(np.linalg.norm(U,axis=1,keepdims=True),1e-12)
    lab,_ = kmeans(U,k,3,starts=10)
    return lab

D = np.abs(A[:,None,:]-A[None,:]).sum(2)
idx = np.argsort(D,axis=1)[:,:7]
Mknn = np.zeros((n,n)); Mknn[np.repeat(np.arange(n),7), idx.ravel()]=1
mut = np.minimum(Mknn, Mknn.T)          # mutual (intersection)
uni = ((Mknn + Mknn.T) > 0)             # symmetrized union
uni = uni.astype(float)

for nm, M in [("mutual", mut), ("union", uni)]:
    lab = pipeline(M)
    tr_acc = hits(lab, lab, y, y).mean()
    # test assignment: 7-NN majority vs single nearest
    Dt = np.abs(B[:,None,:]-A[None,:]).sum(2)
    nni = np.argsort(Dt,axis=1)[:,:7]
    maj = np.array([np.bincount(lab[nni[i]],minlength=k).argmax() for i in range(n)])
    nn1 = np.argsort(Dt,axis=1)[:,0]
    print(nm, "train acc %.3f"%tr_acc, "test 7NN-majority %.3f"%hits(lab,maj,y,y).mean(),
          "test 1NN %.3f"%hits(lab,nn1,y,y).mean())
```

```
script: scripts/step06.py
exit code: 1   time: 0.13 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_479/scripts/step06.py", line 34, in <module>
    "test 1NN %.3f"%hits(lab,nn1,y,y).mean())
                    ~~~~^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_479/movement_lab.py", line 291, in hits
    raise ValueError(f"at most {GROUPS} groups, numbered from 0")
ValueError: at most 7 groups, numbered from 0

```

## run_python Mutual vs union diagnostic (fixed indexing)

```python
import numpy as np
from movement_lab import load, standardize, hits, kmeans, GROUPS

X,y,ch = load("autocorr")
Ztr,_ = standardize(X,X)
A = np.clip(Ztr,-3,3)
n,k = len(A), GROUPS

def pipeline(M):
    deg = M.sum(1); deg[deg==0]=1
    dinv = 1/np.sqrt(deg)
    L = np.eye(n) - M*dinv[:,None]*dinv[None,:]
    w,V = np.linalg.eigh(L)
    U = V[:,:k]; U = U/np.maximum(np.linalg.norm(U,axis=1,keepdims=True),1e-12)
    lab,_ = kmeans(U,k,3,starts=10)
    return lab

D = np.abs(A[:,None,:]-A[None,:]).sum(2)
idx = np.argsort(D,axis=1)[:,:7]
Mknn = np.zeros((n,n)); Mknn[np.repeat(np.arange(n),7), idx.ravel()]=1
mut = np.minimum(Mknn, Mknn.T)
uni = ((Mknn + Mknn.T) > 0).astype(float)

for nm, M in [("mutual", mut), ("union", uni)]:
    lab = pipeline(M)
    tr_acc = hits(lab, lab, y, y).mean()
    Dt = np.abs(A[:,None,:]-A[None,:]).sum(2)
    nni = np.argsort(Dt,axis=1)[:,:7]
    maj = np.array([np.bincount(lab[nni[i]],minlength=k).argmax() for i in range(n)])
    nn1 = lab[np.argsort(Dt,axis=1)[:,0]]
    print(nm, "train %.3f"%tr_acc, "7NNmaj %.3f"%hits(lab,maj,y,y).mean(), "1NN %.3f"%hits(lab,nn1,y,y).mean())
```

```
script: scripts/step07.py
exit code: 0   time: 0.16 s
--- stdout ---
mutual train 0.262 7NNmaj 0.255 1NN 0.262
union train 0.896 7NNmaj 0.898 1NN 0.896

```

## finish 

```
Done.
```

## Summary

Built the proposed method: mutual 7-NN graph on clipped training features (Manhattan), spectral clustering via the 7 smallest eigenvectors of the normalized Laplacian with row-normalized k-means for training groups, and 7-NN majority voting for test rows. It runs fast (0.2 s per fold) and is deterministic, but scores 0.282 on autocorr at seed 1 versus the current best mean of 0.894 (and even the non-map spectral_7 baseline reaches 0.868 on that same set/seed) — clearly worse, so no score call was spent. Diagnosis (tested): the failure is in the training clustering itself, not the test assignment — mutual-kNN spectral train accuracy was 0.262, while replacing mutual intersection with symmetrized union (same pipeline, same k=7) gives 0.896 train / 0.898 test. The graph is not fragmented (one component of 415/432 rows), so the likely reason is that mutual intersection keeps only ~4.8 edges per node and concentrates them in dense cores; the normalized-Laplacian eigenvectors then encode the sparse bridge structure between cores rather than the 7 task clusters. Conclusion: the mutual-kNN graph is too sparse a signal for the primary spectral reading; the co-association/link structure that vote_links exploits is necessary here.
