# Remove degree before spectral reading

After vote_links produces the averaged co-association matrix C, normalize by degree instead of sqrt-degree: compute Q[i,j] = C[i,j] / (row_sum[i] + row_sum[j] + 1), where row_sum[i] is the sum of C[i,:]. Then unit-normalize rows of Q and run the existing 7-cluster spectral reading on this Q.

Why: The current top_vectors normalization lets high-degree rows dominate the embedding. Dividing by total pair mass downweights popular nodes and may make the eigenvectors reflect relative co-association rather than row size.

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

## run_python list working folder

```python
import os
for f in os.listdir('.'):
    print(f)
```

```
script: scripts/step01.py
exit code: 0   time: 0.03 s
--- stdout ---
scripts
som_core.py
libsom_core.so
movement_lab.py
movement_dev.npz
tmp
transcript.md
best.py

```

## run_python time current best on one set/seed

```python
import time, numpy as np
import movement_lab as ml

# time current best cluster on one set, one seed
X, y, child = ml.load("autocorr")
names = list(dict.fromkeys(child))
folds = ml.folds(child, 0, k=9)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
import best
t0 = time.time()
gtr, gte = best.cluster(Ztr, Zte, 0)
print("time", time.time()-t0, "groups", len(set(gtr)|set(gte)))
print("acc", ml.hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step02.py
exit code: 0   time: 2.1 s
--- stdout ---
time 2.004657506942749 groups 7
acc 0.9583333333333334

```

## run_python test new degree-normalized spectral reading locally

```python
import math, time
import numpy as np
from movement_lab import train_map, links, dist, kmeans, GROUPS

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

def _unit(U):
    return U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)

def cluster_new(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    C = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        L = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        C += L[np.ix_(a, a)] / maps
        T += L[np.ix_(b, a)] / maps
    rs = C.sum(1)
    Q = C / (rs[:, None] + rs[None, :] + 1.0)
    Q = _unit(Q)
    w, U = np.linalg.eigh(Q)
    w, U = w[-GROUPS:], U[:, -GROUPS:]
    lab, centres = kmeans(_unit(U), GROUPS, seed)
    Tn = T / (rs[None, :] + 1.0)
    Tn = _unit(Tn)
    V = _unit(Tn @ U / np.maximum(w, 1e-9))
    return lab, ((V[:, None] - centres[None])**2).sum(2).argmin(1)

import movement_lab as ml, best
t0=time.time()
for s in ("autocorr","spectr"):
    for seed in range(5):
        r = ml.score(cluster_new, sets=(s,), seeds=(seed,), jobs=8)
        print(s, seed, round(r[s],4))
print("total time", time.time()-t0)
```

```
script: scripts/step03.py
exit code: 0   time: 40.36 s
--- stdout ---
autocorr 0 0.9074
autocorr 1 0.9074
autocorr 2 0.9005
autocorr 3 0.9074
autocorr 4 0.9097
spectr 0 0.9884
spectr 1 0.9907
spectr 2 0.9884
spectr 3 0.9861
spectr 4 0.9884
total time 40.27023434638977

```

## run_python current best on same sets/seeds

```python
import time
import movement_lab as ml, best
t0=time.time()
for s in ("autocorr","spectr"):
    vals=[]
    for seed in range(5):
        r = ml.score(best.cluster, sets=(s,), seeds=(seed,), jobs=8)
        vals.append(r[s])
    print(s, [round(v,4) for v in vals], "mean", round(sum(vals)/5,4))
print("total time", time.time()-t0)
```

```
script: scripts/step04.py
exit code: 0   time: 40.85 s
--- stdout ---
autocorr [0.8935, 0.9005, 0.8935, 0.9051, 0.9005] mean 0.8986
spectr [0.9861, 0.9907, 0.9884, 0.9838, 0.9861] mean 0.987
total time 40.76580286026001

```

## score degree-normalized co-association Q=C/(ri+rj+1) + spectral reading instead of sqrt-degree top_vectors

```python
import math
import numpy as np
from movement_lab import train_map, links, dist, kmeans, GROUPS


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


def _unit(U):
    return U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    C = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        L = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        C += L[np.ix_(a, a)] / maps
        T += L[np.ix_(b, a)] / maps
    rs = C.sum(1)
    Q = C / (rs[:, None] + rs[None, :] + 1.0)
    Q = _unit(Q)
    w, U = np.linalg.eigh(Q)
    w, U = w[-GROUPS:], U[:, -GROUPS:]
    lab, centres = kmeans(_unit(U), GROUPS, seed)
    Tn = _unit(T / (rs[None, :] + 1.0))
    V = _unit(Tn @ U / np.maximum(w, 1e-9))
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8995, best so far 0.9009 on the same seeds: -0.0014 (standard error 0.0016; children better / worse: 10 / 13)
  rqa       0.6505  (-0.0035)
  autocorr  0.9005  (+0.0012)
  spectr    0.9896  (+0.0000)
  mix       0.9896  (+0.0012)
  tsfresh   0.9676  (-0.0058)
time 26.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: kept the best method's quantile-normalized 30-map vote but changed the reading step. Instead of the sqrt-degree normalized co-association fed to top_vectors, I accumulated the raw node-link co-association C over the 30 maps, normalized Q[i,j] = C[i,j]/(row_sum[i]+row_sum[j]+1) (total pair mass, not sqrt-degree), unit-normalized rows of Q, took the top-7 eigenvectors directly, and ran the 7-cluster k-means spectral reading; test rows were projected with the same total-mass normalization using training row sums only (so a test row's group depends only on itself). Local check on autocorr/spectr over 5 seeds looked mildly positive (autocorr +0.008), but the full five-set score said mean 0.8995 vs best 0.9009, i.e. -0.0014 with standard error 0.0016 — no reliable gain; tsfresh lost 0.0058 while rqa/autocorr/mix stayed within noise. Most likely reason: the sqrt-degree normalization already prevents high-degree rows from dominating, so dividing by total pair mass mainly rescales each row and leaves the eigenvectors (hence the 7 clusters) essentially unchanged — the spectral reading was not the bottleneck. (guess: the small tsfresh loss comes from slightly different eigenvector scaling altering the k-means initialization basin.) Conclusion: the idea is a wash and was not kept.
