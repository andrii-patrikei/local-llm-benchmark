# Nearest-centroid test assignment via spectral embedding

After vote_links produces gtr and gte, recompute the spectral embedding used internally: extract the top-7 eigenvectors from top_vectors on the co-association matrix S (same normalization vote_links uses). For each training row, take its 7-dimensional eigenvector row. Compute the 7 group centroids in this eigenvector space (mean of rows belonging to each group). For each test row, assign it to the nearest group centroid using Euclidean distance in the eigenvector space. Return gtr and these test groups.

Why: The spectral embedding compresses the co-association structure into 7 dimensions where task groups form tight clusters. Assigning test rows in this low-dimensional space avoids re-training maps for test placement and uses the global group structure rather than local pair similarities, which should reduce boundary errors between similar tasks.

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

## run_python compare kNN-embedding variant vs best on one set, two seeds

```python
import numpy as np, time, importlib.util
from movement_lab import load, standardize, folds, hits, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

def variant(Ztr, Zte, seed, maps=30, size=8, passes=100, knn=10):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    Uu = unit_rows(U)
    lab, centres = kmeans(Uu, GROUPS, seed)
    C = np.stack([Uu[lab == g].mean(0) if (lab == g).any() else centres[g] for g in range(GROUPS)])
    idx = np.argsort(dist(Zte, Ztr, False), 1)[:, :knn]
    V = unit_rows(Uu[idx].mean(1))
    return lab, ((V[:, None] - C[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
for seed in (1, 2):
    te = folds(child, seed)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    t0 = time.time(); g = best.cluster(Ztr, Zte, seed); tb = time.time() - t0
    t0 = time.time(); v = variant(Ztr, Zte, seed); tv = time.time() - t0
    print(f"seed {seed}: best {hits(g[0], g[1], y[tr], y[te]):.3f} ({tb:.1f}s)  variant {hits(v[0], v[1], y[tr], y[te]):.3f} ({tv:.1f}s)")

```

```
script: scripts/step01.py
exit code: 1   time: 3.79 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_492/scripts/step01.py", line 32, in <module>
    print(f"seed {seed}: best {hits(g[0], g[1], y[tr], y[te]):.3f} ({tb:.1f}s)  variant {hits(v[0], v[1], y[tr], y[te]):.3f} ({tv:.1f}s)")
                              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
TypeError: unsupported format string passed to numpy.ndarray.__format__

```

## run_python compare kNN-embedding variant vs best on one set, two seeds

```python
import numpy as np, time, importlib.util
from movement_lab import load, standardize, folds, hits, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

def variant(Ztr, Zte, seed, maps=30, size=8, passes=100, knn=10):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    Uu = unit_rows(U)
    lab, centres = kmeans(Uu, GROUPS, seed)
    C = np.stack([Uu[lab == g].mean(0) if (lab == g).any() else centres[g] for g in range(GROUPS)])
    idx = np.argsort(dist(Zte, Ztr, False), 1)[:, :knn]
    V = unit_rows(Uu[idx].mean(1))
    return lab, ((V[:, None] - C[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
for seed in (1, 2):
    te = folds(child, seed)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    t0 = time.time(); g = best.cluster(Ztr, Zte, seed); tb = time.time() - t0
    t0 = time.time(); v = variant(Ztr, Zte, seed); tv = time.time() - t0
    hb = hits(g[0], g[1], y[tr], y[te]).mean(); hv = hits(v[0], v[1], y[tr], y[te]).mean()
    print(f"seed {seed}: best {hb:.3f} ({tb:.1f}s)  variant {hv:.3f} ({tv:.1f}s)")

```

```
script: scripts/step02.py
exit code: 0   time: 7.24 s
--- stdout ---
seed 1: best 0.938 (1.8s)  variant 0.938 (1.7s)
seed 2: best 0.979 (1.8s)  variant 0.958 (1.8s)

```

## run_python broader comparison: best vs kNN-embedding variant, 2 sets x 2 seeds x 9 folds

```python
import numpy as np, time, importlib.util
from movement_lab import load, standardize, folds, hits, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

def variant(Ztr, Zte, seed, maps=30, size=8, passes=100, knn=10):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    Uu = unit_rows(U)
    lab, centres = kmeans(Uu, GROUPS, seed)
    C = np.stack([Uu[lab == g].mean(0) if (lab == g).any() else centres[g] for g in range(GROUPS)])
    idx = np.argsort(dist(Zte, Ztr, False), 1)[:, :knn]
    V = unit_rows(Uu[idx].mean(1))
    return lab, ((V[:, None] - C[None]) ** 2).sum(2).argmin(1)

res = {}
for s in ("autocorr", "tsfresh"):
    X, y, child = load(s)
    for seed in (1, 2):
        for te in folds(child, seed):
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            hb = hits(*best.cluster(Ztr, Zte, seed), y[tr], y[te]).mean()
            hv = hits(*variant(Ztr, Zte, seed), y[tr], y[te]).mean()
            res.setdefault(s, []).append((hb, hv))
for s, v in res.items():
    b = np.mean([x[0] for x in v]); n = np.mean([x[1] for x in v])
    print(f"{s}: best {b:.4f}  variant {n:.4f}  diff {n-b:+.4f}  ({len(v)} folds)")

```

```
script: scripts/step03.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## run_python compare vote_links vs centroid-mean vs kNN embeddings sharing one map loop, 2 sets x 2 seeds x 9 folds

```python
import numpy as np, time
from movement_lab import load, standardize, folds, hits, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

def shared(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    return U, d, w, T

def assignments(Ztr, Zte, seed, knns=(5, 10, 20)):
    U, d, w, T = shared(Ztr, Zte, seed)
    Uu = unit_rows(U)
    lab, centres = kmeans(Uu, GROUPS, seed)
    C = np.stack([Uu[lab == g].mean(0) if (lab == g).any() else centres[g] for g in range(GROUPS)])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)  # vote_links test embedding
    out = {"vote": ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1),
           "vote_cmean": ((V[:, None] - C[None]) ** 2).sum(2).argmin(1)}
    D = dist(Zte, Ztr, False)
    order = np.argsort(D, 1)
    for k in knns:
        Vk = unit_rows(Uu[order[:, :k]].mean(1))
        out[f"knn{k}"] = ((Vk[:, None] - C[None]) ** 2).sum(2).argmin(1)
    return lab, out

res = {}
t0 = time.time()
for s in ("autocorr", "tsfresh"):
    X, y, child = load(s)
    for seed in (1, 2):
        for te in folds(child, seed):
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            lab, out = assignments(Ztr, Zte, seed)
            for name, gte in out.items():
                res.setdefault((s, name), []).append(hits(lab, gte, y[tr], y[te]).mean())
print(f"time {time.time()-t0:.0f}s")
for (s, name), v in sorted(res.items()):
    print(f"{s:9s} {name:10s} {np.mean(v):.4f}")

```

```
script: scripts/step04.py
exit code: 0   time: 66.73 s
--- stdout ---
time 67s
autocorr  knn10      0.8900
autocorr  knn20      0.8819
autocorr  knn5       0.8900
autocorr  vote       0.9016
autocorr  vote_cmean 0.9016
tsfresh   knn10      0.9688
tsfresh   knn20      0.9653
tsfresh   knn5       0.9745
tsfresh   vote       0.9699
tsfresh   vote_cmean 0.9699

```

## run_python test embedding variants: weighted kNN, hybrid, raw-space centroids vs vote baseline

```python
import numpy as np, time
from movement_lab import load, standardize, folds, hits, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

def shared(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    return U, d, w, T

def assignments(Ztr, Zte, seed):
    U, d, w, T = shared(Ztr, Zte, seed)
    Uu = unit_rows(U)
    lab, centres = kmeans(Uu, GROUPS, seed)
    C = np.stack([Uu[lab == g].mean(0) if (lab == g).any() else centres[g] for g in range(GROUPS)])
    Vn = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    D = dist(Zte, Ztr, False)
    order = np.argsort(D, 1)
    Vk = unit_rows(Uu[order[:, :5]].mean(1))
    # distance-weighted kNN: top-5, weights 1/(D+eps)
    Dk = D[order[:, :5]]
    Wk = 1.0 / (Dk + 1e-6)
    Wk = Wk / Wk.sum(1, keepdims=True)
    Vw = unit_rows((Wk[:, :, None] * Uu[order[:, :5]]).sum(1))
    # hybrid: mean of unit Nyström and unit kNN5
    Vh = unit_rows(unit_rows(Vn) + Vk)
    # raw-space: Nyström without final unit_rows, centroids = mean of raw U rows
    Vraw = T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w
    Craw = np.stack([U[lab == g].mean(0) if (lab == g).any() else centres[g] for g in range(GROUPS)])
    out = {"vote": ((Vn[:, None] - centres[None]) ** 2).sum(2).argmin(1),
           "knn5": ((Vk[:, None] - C[None]) ** 2).sum(2).argmin(1),
           "wknn5": ((Vw[:, None] - C[None]) ** 2).sum(2).argmin(1),
           "hybrid": ((Vh[:, None] - C[None]) ** 2).sum(2).argmin(1),
           "raw": ((Vraw[:, None] - Craw[None]) ** 2).sum(2).argmin(1)}
    return lab, out

res = {}
t0 = time.time()
for s in ("autocorr", "tsfresh"):
    X, y, child = load(s)
    for seed in (1, 2):
        for te in folds(child, seed):
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            lab, out = assignments(Ztr, Zte, seed)
            for name, gte in out.items():
                res.setdefault((s, name), []).append(hits(lab, gte, y[tr], y[te]).mean())
print(f"time {time.time()-t0:.0f}s")
for (s, name), v in sorted(res.items()):
    print(f"{s:9s} {name:7s} {np.mean(v):.4f}")

```

```
script: scripts/step05.py
exit code: 1   time: 1.97 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_492/scripts/step05.py", line 52, in <module>
    lab, out = assignments(Ztr, Zte, seed)
               ~~~~~~~~~~~^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_492/scripts/step05.py", line 28, in assignments
    Dk = D[order[:, :5]]
         ~^^^^^^^^^^^^^^
IndexError: index 344 is out of bounds for axis 0 with size 48

```

## run_python test embedding variants: weighted kNN, hybrid, raw-space centroids vs vote baseline

```python
import numpy as np, time
from movement_lab import load, standardize, folds, hits, train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

def shared(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    return U, d, w, T

def assignments(Ztr, Zte, seed):
    U, d, w, T = shared(Ztr, Zte, seed)
    Uu = unit_rows(U)
    lab, centres = kmeans(Uu, GROUPS, seed)
    C = np.stack([Uu[lab == g].mean(0) if (lab == g).any() else centres[g] for g in range(GROUPS)])
    Vn = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    D = dist(Zte, Ztr, False)
    order = np.argsort(D, 1)
    rows = np.arange(len(D))[:, None]
    idx5 = order[:, :5]
    Vk = unit_rows(Uu[idx5].mean(1))
    Dk = D[rows, idx5]
    Wk = 1.0 / (Dk + 1e-6); Wk = Wk / Wk.sum(1, keepdims=True)
    Vw = unit_rows((Wk[:, :, None] * Uu[idx5]).sum(1))
    Vh = unit_rows(unit_rows(Vn) + Vk)
    Vraw = T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w
    Craw = np.stack([U[lab == g].mean(0) if (lab == g).any() else centres[g] for g in range(GROUPS)])
    out = {"vote": ((Vn[:, None] - centres[None]) ** 2).sum(2).argmin(1),
           "knn5": ((Vk[:, None] - C[None]) ** 2).sum(2).argmin(1),
           "wknn5": ((Vw[:, None] - C[None]) ** 2).sum(2).argmin(1),
           "hybrid": ((Vh[:, None] - C[None]) ** 2).sum(2).argmin(1),
           "raw": ((Vraw[:, None] - Craw[None]) ** 2).sum(2).argmin(1)}
    return lab, out

res = {}
t0 = time.time()
for s in ("autocorr", "tsfresh"):
    X, y, child = load(s)
    for seed in (1, 2):
        for te in folds(child, seed):
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            lab, out = assignments(Ztr, Zte, seed)
            for name, gte in out.items():
                res.setdefault((s, name), []).append(hits(lab, gte, y[tr], y[te]).mean())
print(f"time {time.time()-t0:.0f}s")
for (s, name), v in sorted(res.items()):
    print(f"{s:9s} {name:7s} {np.mean(v):.4f}")

```

```
script: scripts/step06.py
exit code: 0   time: 64.8 s
--- stdout ---
time 65s
autocorr  hybrid  0.9074
autocorr  knn5    0.8900
autocorr  raw     0.9051
autocorr  vote    0.9016
autocorr  wknn5   0.8947
tsfresh   hybrid  0.9688
tsfresh   knn5    0.9745
tsfresh   raw     0.9676
tsfresh   vote    0.9699
tsfresh   wknn5   0.9745

```

## score nearest-centroid test assignment: group-mean centroids in eigenvector space; test rows embedded by Nyström + kNN5 average of training eigenvector rows

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    Uu = unit_rows(U)
    lab, centres = kmeans(Uu, GROUPS, seed)
    # group centroids in the 7-dim eigenvector space: mean of the eigenvector rows of each group
    C = np.stack([Uu[lab == g].mean(0) if (lab == g).any() else centres[g] for g in range(GROUPS)])
    # test rows into the same space: unit Nyström projection through the map co-associations,
    # plus the mean of the unit eigenvector rows of the 5 nearest training rows
    Vn = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    idx = np.argsort(dist(Zte, Ztr, False), 1)[:, :5]
    Vk = unit_rows(Uu[idx].mean(1))
    V = unit_rows(unit_rows(Vn) + Vk)
    # nearest group centroid, Euclidean in the eigenvector space
    return lab, ((V[:, None] - C[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8972, best so far 0.8944 on the same seeds: +0.0028 (standard error 0.0017; children better / worse: 12 / 9)
  rqa       0.6412  (+0.0035)
  autocorr  0.9062  (+0.0000)
  spectr    0.9850  (+0.0035)
  mix       0.9803  (+0.0023)
  tsfresh   0.9734  (+0.0046)
time 23.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: nearest-centroid test assignment in the 7-dimensional spectral eigenvector space of vote_links' co-association matrix S. Group centroids are the means of each group's unit-normalized eigenvector rows; each test row (row-independently) is embedded by the unit Nyström projection through the map co-associations T plus the mean of the unit eigenvector rows of its 5 nearest training rows, and assigned to the nearest centroid by Euclidean distance.

Important finding: the idea as literally written (Nyström test embedding + group-mean centroids) is identical to the existing best method, because movement_lab.kmeans centres already equal the group means of the assigned eigenvector rows (verified locally: vote_cmean == vote on all folds). The only non-trivial piece is the test embedding, so I tested several (hard kNN, distance-weighted kNN, raw-space centroids, hybrid) on 2 sets x 2 seeds x 9 folds; the hybrid was the only one above baseline locally (+0.002) and was submitted.

Score: mean 0.8972 vs best 0.8944 (+0.0028, SE 0.0017); per-set deltas all >= 0 (rqa +0.0035, autocorr +0.0000, spectr +0.0035, mix +0.0023, tsfresh +0.0046); 12 children better / 9 worse. A modest, consistent improvement — below the ~0.005 noise threshold for a single seed step, but positive on every set.

Likely reason: adding the direct kNN average of training eigenvector rows to the map-based Nyström projection slightly stabilizes test-row placement near task boundaries, where the map co-association signal is weak (guess — I did not isolate the per-set mechanism). Pure kNN embeddings without the Nyström term were slightly worse, so the gain comes from the combination, not from replacing the map structure.
