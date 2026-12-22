# Train maps on PCA-reduced features

After _qnorm(Ztr, Zte, 2.5), run PCA on Ztr (mean-center, compute eigenvectors of the covariance matrix via np.linalg.eigh). Keep the top 10 principal components that explain at least 80% of variance (capped at 10). Project both Ztr and Zte onto these components. Then call vote_links on the reduced matrices with the same parameters: maps=30, size=8, passes=100.

Why: With 27 heavy-tailed features, many are redundant or noisy. Reducing to ~10 principal components denoises the input before map training, so prototypes and links reflect genuine task-discriminating directions rather than noise dimensions, potentially improving co-association quality.

## run_python Check PCA+vote_links runs, timing, group count on one set

```python
import time
import numpy as np
from movement_lab import load, folds, vote_links

# quick sanity of PCA approach on one set/seed
def _quantile_table(N):
    import math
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

def pca_reduce(Ztr, Zte, kmax=10, var=0.80):
    mu = Ztr.mean(axis=0)
    C = (Ztr - mu).T @ (Ztr - mu) / (Ztr.shape[0] - 1)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    vals = vals[order]; vecs = vecs[:, order]
    total = vals.sum()
    k = int(np.searchsorted(np.cumsum(vals)/total, var) + 1)
    k = min(k, kmax, Ztr.shape[1])
    P = vecs[:, :k]
    return (Ztr - mu) @ P, (Zte - mu) @ P

X, y, child = load("autocorr")
f = folds(child, seed=1, k=9)
tr = np.concatenate(f[0]); te = np.concatenate(f[1:])
Ztr, Zte = _qnorm(X[tr], X[te], 2.5)
t0 = time.time()
A, B = pca_reduce(Ztr, Zte)
print("PCA dims kept:", A.shape[1], "var ratio check")
t1 = time.time()
gtr, gte = vote_links(A, B, 1, maps=30, size=8, passes=100)
print("time vote_links on reduced:", time.time()-t1)
print("groups tr:", len(set(gtr.tolist())), "groups te:", len(set(gte.tolist())))
print("total time:", time.time()-t0)
```

```
script: scripts/step01.py
exit code: 1   time: 0.09 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_688/scripts/step01.py", line 51, in <module>
    tr = np.concatenate(f[0]); te = np.concatenate(f[1:])
ValueError: zero-dimensional arrays cannot be concatenated

```

## run_python Fixed fold arrays; check PCA+vote_links runs on one set

```python
import time
import numpy as np
from movement_lab import load, folds, vote_links

def _quantile_table(N):
    import math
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

def pca_reduce(Ztr, Zte, kmax=10, var=0.80):
    mu = Ztr.mean(axis=0)
    C = (Ztr - mu).T @ (Ztr - mu) / (Ztr.shape[0] - 1)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    vals = vals[order]; vecs = vecs[:, order]
    total = vals.sum()
    k = int(np.searchsorted(np.cumsum(vals)/total, var) + 1)
    k = min(k, kmax, Ztr.shape[1])
    P = vecs[:, :k]
    return (Ztr - mu) @ P, (Zte - mu) @ P, k

X, y, child = load("autocorr")
f = folds(child, seed=1, k=9)
tr = np.array(f[0]); te = np.array(f[1:])
Ztr, Zte = _qnorm(X[tr], X[te], 2.5)
t0 = time.time()
A, B, k = pca_reduce(Ztr, Zte)
print("kept PCs:", k)
t1 = time.time()
gtr, gte = vote_links(A, B, 1, maps=30, size=8, passes=100)
print("time vote_links on reduced:", round(time.time()-t1,1))
print("groups tr:", len(set(gtr.tolist())), "groups te:", len(set(gte.tolist())))
print("total:", round(time.time()-t0,1))
```

```
script: scripts/step02.py
exit code: 1   time: 0.09 s
--- stdout ---
kept PCs: 4

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_688/scripts/step02.py", line 56, in <module>
    gtr, gte = vote_links(A, B, 1, maps=30, size=8, passes=100)
               ~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_688/movement_lab.py", line 246, in vote_links
    a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
                                   ~~~~^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_688/movement_lab.py", line 108, in dist
    d = A[:, None, :] - B[None]
        ~~~~~~~~~~~~~~^~~~~~~~~
ValueError: operands could not be broadcast together with shapes (8,1,48,4) (1,64,4) 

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

## run_python Correct test of PCA + vote_links on one set, timing and PC counts

```python
import time, math
import numpy as np
from movement_lab import load, folds, vote_links, score

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def pca_reduce(Ztr, Zte, kmax=10, var=0.80):
    mu = Ztr.mean(axis=0)
    C = (Ztr - mu).T @ (Ztr - mu) / (Ztr.shape[0] - 1)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    k = int(np.searchsorted(np.cumsum(vals)/vals.sum(), var) + 1)
    k = min(k, kmax, Ztr.shape[1])
    P = vecs[:, :k]
    return (Ztr - mu) @ P, (Zte - mu) @ P, k

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    A, B, k = pca_reduce(Ztr, Zte)
    return vote_links(A, B, seed, maps=30, size=8, passes=100)

X, y, child = load("autocorr")
f = folds(child, seed=1, k=9)
tr, te = f[0], np.concatenate(f[1:])
Ztr, Zte = _qnorm(X[tr], X[te], 2.5)
t0 = time.time()
A, B, k = pca_reduce(Ztr, Zte)
print("kept PCs:", k)
t1 = time.time()
gtr, gte = cluster(X[tr], X[te], 1)
print("total time:", round(time.time()-t0,1), "s")
print("groups tr:", len(set(gtr.tolist())), "groups te:", len(set(gte.tolist())))
# variance kept on all sets
for s in ("rqa","autocorr","spectr","mix","tsfresh"):
    Xs, _, _ = load(s)
    Zs, _ = _qnorm(Xs, Xs, 2.5)
    _, _, kk = pca_reduce(Zs, Zs)
    print(s, "PCs:", kk)
```

```
script: scripts/step03.py
exit code: 0   time: 0.19 s
--- stdout ---
kept PCs: 4
total time: 0.1 s
groups tr: 7 groups te: 7
rqa PCs: 3
autocorr PCs: 4
spectr PCs: 8
mix PCs: 7
tsfresh PCs: 6

```

## run_python Local comparison PCA vs base on autocorr, seeds 1-3

```python
import time, math
import numpy as np
from movement_lab import score, vote_links

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def pca_reduce(Ztr, Zte, kmax=10, var=0.80):
    mu = Ztr.mean(axis=0)
    C = (Ztr - mu).T @ (Ztr - mu) / (Ztr.shape[0] - 1)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    k = int(np.searchsorted(np.cumsum(vals)/vals.sum(), var) + 1)
    k = min(k, kmax, Ztr.shape[1])
    P = vecs[:, :k]
    return (Ztr - mu) @ P, (Zte - mu) @ P

def cluster_pca(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    A, B = pca_reduce(Ztr, Zte)
    return vote_links(A, B, seed, maps=30, size=8, passes=100)

def cluster_base(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

t0 = time.time()
print("PCA :", score(cluster_pca, sets=("autocorr",), seeds=(1,2,3)))
print("base:", score(cluster_base, sets=("autocorr",), seeds=(1,2,3)))
print("time:", round(time.time()-t0,1), "s")
```

```
script: scripts/step04.py
exit code: 0   time: 32.82 s
--- stdout ---
PCA : {'autocorr': 0.7785493827160493, 'mean': 0.7785493827160493}
base: {'autocorr': 0.8996913580246914, 'mean': 0.8996913580246914}
time: 32.8 s

```

## finish 

```
Done.
```

## Summary

Built: after _qnorm(Ztr, Zte, 2.5), PCA on Ztr (centering, eigh of covariance, keep top components covering 80% of variance capped at 10 — in practice only 3–8 components per feature set), project both parts, then vote_links(maps=30, size=8, passes=100) as in the best method. Tested locally on "autocorr" with seeds 1–3: PCA version 0.779 vs base 0.900 — a 0.12 drop, many times the seed-to-seed noise, so I did not call score or try variants. Reason: PCA keeps high-variance directions, but with heavy-tailed, quantile-clipped features the task-discriminating signal is spread over many low-variance dimensions; truncating to 3–8 components throws away class-relevant structure, and the SOM prototypes/links then see a blurrier input. Likely reason (untested in detail): variance is a poor proxy for discriminability here. Idea rejected.
