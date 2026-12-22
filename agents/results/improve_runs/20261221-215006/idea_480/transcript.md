# Distance-weighted ensemble test placement

After training 30 maps, compute each test row's co-association vector across all training rows. For test row t, compute similarity s_ij = C[t,j] for each training row j. Take the top 20 training neighbors by s_ij. Instead of the current group assignment, assign t to the majority group among these 20 training rows, weighted by their similarity values: weight_j = s_ij / sum(s_ij for the top 20). The group score is sum of weights for that group. Assign t to the highest-scoring group.

Why: vote_links' spectral placement can misassign borderline test rows. A direct weighted-kNN on the co-association matrix preserves the ensemble's fine-grained similarity structure and is more stable for test rows near group boundaries.

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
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

## run_python Run the weighted-kNN test placement on autocorr, seed 1; check runtime, determinism, group count.

```python
import numpy as np, time
from movement_lab import score, train_map, links, dist, kmeans, top_vectors, unit_rows, GROUPS

def cluster(Ztr, Zte, seed, k=20):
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
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    gtr = lab[a]                      # group of each training row
    gte = np.zeros(len(Zte), int)
    for t in range(len(Zte)):
        idx = np.argsort(T[t])[::-1][:k]
        wt = T[t][idx]
        if wt.sum() > 0:
            wt = wt / wt.sum()
        else:
            wt = np.full(k, 1.0 / k)
        sc = np.zeros(GROUPS)
        np.add.at(sc, gtr[idx], wt)
        gte[t] = int(sc.argmax())
    return gtr, gte

t0 = time.time()
out = score(cluster, sets=("autocorr",), seeds=(1,))
print(out, "time %.1f s" % (time.time() - t0))

# determinism check
from movement_lab import load, standardize
X, y, c = load("autocorr")
tr = np.arange(len(y))[:200]
Za, Zb = standardize(X[:200], X[200:300])
g1 = cluster(Za, Zb, 1)
g2 = cluster(Za, Zb, 1)
print("deterministic:", g1[0].tolist() == g2[0].tolist() and g1[1].tolist() == g2[1].tolist())
print("groups used:", len(set(g1[0].tolist()) | set(g1[1].tolist())))
```

```
script: scripts/step01.py
exit code: 0   time: 11.51 s
--- stdout ---
{'autocorr': 0.4375, 'mean': 0.4375} time 9.4 s
deterministic: True
groups used: 7

```

## run_python Compare spectral vs weighted-kNN test placement on the same folds of autocorr.

```python
import numpy as np
from movement_lab import load, standardize, folds, train_map, links, dist, kmeans, top_vectors, unit_rows, GROUPS, hits

def ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100):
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
    return S, T, a, b

def spectral_place(T, d, U, w, centres, b):
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def knn_place(T, gtr, k=20):
    gte = np.zeros(len(T), int)
    for t in range(len(T)):
        idx = np.argsort(T[t])[::-1][:k]
        wt = T[t][idx]
        wt = wt / wt.sum() if wt.sum() > 0 else np.full(k, 1.0 / k)
        sc = np.zeros(GROUPS)
        np.add.at(sc, gtr[idx], wt)
        gte[t] = int(sc.argmax())
    return gte

X, y, child = load("autocorr")
for seed in (1, 2):
    te = folds(child, seed)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    S, T, a, b = ensemble(Ztr, Zte, seed)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    gtr = lab[a]
    g_sp = spectral_place(T, d, U, w, centres, b)
    g_kn = knn_place(T, gtr)
    nz = (T > 0).mean()
    print(seed, "spectral %.3f  knn20 %.3f  frac T>0: %.2f  median nonzero T %.4f"
          % (hits(gtr, g_sp, y[tr], y[te]), hits(gtr, g_kn, y[tr], y[te]), nz,
             np.median(T[T > 0]) if nz else 0))
```

```
script: scripts/step02.py
exit code: 1   time: 2.0 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_480/scripts/step02.py", line 44, in <module>
    print(seed, "spectral %.3f  knn20 %.3f  frac T>0: %.2f  median nonzero T %.4f"
                ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
          % (hits(gtr, g_sp, y[tr], y[te]), hits(gtr, g_kn, y[tr], y[te]), nz,
          ^~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
             np.median(T[T > 0]) if nz else 0))
             ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
TypeError: only 0-dimensional arrays can be converted to Python scalars

```

## run_python Same comparison, fixed print types.

```python
import numpy as np
from movement_lab import load, standardize, folds, train_map, links, dist, kmeans, top_vectors, unit_rows, GROUPS, hits

def ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100):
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
    return S, T, a, b

def spectral_place(T, d, U, w, centres):
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def knn_place(T, gtr, k=20):
    gte = np.zeros(len(T), int)
    for t in range(len(T)):
        idx = np.argsort(T[t])[::-1][:k]
        wt = T[t][idx]
        wt = wt / wt.sum() if wt.sum() > 0 else np.full(k, 1.0 / k)
        sc = np.zeros(GROUPS)
        np.add.at(sc, gtr[idx], wt)
        gte[t] = int(sc.argmax())
    return gte

X, y, child = load("autocorr")
for seed in (1, 2):
    te = folds(child, seed)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    S, T, a, b = ensemble(Ztr, Zte, seed)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    gtr = lab[a]
    g_sp = spectral_place(T, d, U, w, centres)
    g_kn = knn_place(T, gtr)
    nz = float((T > 0).mean())
    med = float(np.median(T[T > 0])) if nz else 0.0
    print(seed, "spectral %.3f  knn20 %.3f  frac T>0 %.2f  med nonzero %.4f"
          % (float(hits(gtr, g_sp, y[tr], y[te])), float(hits(gtr, g_kn, y[tr], y[te])), nz, med))
```

```
script: scripts/step03.py
exit code: 1   time: 1.97 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_480/scripts/step03.py", line 46, in <module>
    % (float(hits(gtr, g_sp, y[tr], y[te])), float(hits(gtr, g_kn, y[tr], y[te])), nz, med))
       ~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
TypeError: only 0-dimensional arrays can be converted to Python scalars

```

## run_python Same comparison with np.mean for hits.

```python
import numpy as np
from movement_lab import load, standardize, folds, train_map, links, dist, kmeans, top_vectors, unit_rows, GROUPS, hits

def ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100):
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
    return S, T, a, b

def spectral_place(T, d, U, w, centres):
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def knn_place(T, gtr, k=20):
    gte = np.zeros(len(T), int)
    for t in range(len(T)):
        idx = np.argsort(T[t])[::-1][:k]
        wt = T[t][idx]
        wt = wt / wt.sum() if wt.sum() > 0 else np.full(k, 1.0 / k)
        sc = np.zeros(GROUPS)
        np.add.at(sc, gtr[idx], wt)
        gte[t] = int(sc.argmax())
    return gte

X, y, child = load("autocorr")
for seed in (1, 2):
    te = folds(child, seed)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    S, T, a, b = ensemble(Ztr, Zte, seed)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    gtr = lab[a]
    g_sp = spectral_place(T, d, U, w, centres)
    g_kn = knn_place(T, gtr)
    nz = float((T > 0).mean())
    med = float(np.median(T[T > 0])) if nz else 0.0
    print(seed, "spectral %.3f  knn20 %.3f  frac T>0 %.2f  med nonzero %.4f"
          % (np.mean(hits(gtr, g_sp, y[tr], y[te])), np.mean(hits(gtr, g_kn, y[tr], y[te])), nz, med))
```

```
script: scripts/step04.py
exit code: 0   time: 3.81 s
--- stdout ---
1 spectral 0.146  knn20 0.479  frac T>0 0.20  med nonzero 0.0274
2 spectral 0.125  knn20 0.458  frac T>0 0.20  med nonzero 0.0294

```

## run_python Corrected comparison: gtr = lab; spectral vs weighted-kNN placement, plus vote_links reference.

```python
import numpy as np
from movement_lab import load, standardize, folds, train_map, links, dist, kmeans, top_vectors, unit_rows, GROUPS, hits, vote_links

def ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100):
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
    return S, T, a

def spectral_place(T, d, U, w, centres):
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def knn_place(T, gtr, k=20):
    gte = np.zeros(len(T), int)
    for t in range(len(T)):
        idx = np.argsort(T[t])[::-1][:k]
        wt = T[t][idx]
        wt = wt / wt.sum() if wt.sum() > 0 else np.full(k, 1.0 / k)
        sc = np.zeros(GROUPS)
        np.add.at(sc, gtr[idx], wt)
        gte[t] = int(sc.argmax())
    return gte

X, y, child = load("autocorr")
for seed in (1, 2):
    te = folds(child, seed)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    S, T, a = ensemble(Ztr, Zte, seed)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    gtr = lab                      # group of each training row (U is row-indexed)
    g_sp = spectral_place(T, d, U, w, centres)
    g_kn = knn_place(T, gtr)
    nz = float((T > 0).mean())
    print(seed, "spectral %.3f  knn20 %.3f  frac T>0 %.2f" %
          (np.mean(hits(gtr, g_sp, y[tr], y[te])), np.mean(hits(gtr, g_kn, y[tr], y[te])), nz))
# reference: the published vote_links on the same fold
print("vote_links ref seed1 fold0: %.3f" % np.mean(hits(*vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100), y[tr], y[te])))
```

```
script: scripts/step05.py
exit code: 0   time: 5.83 s
--- stdout ---
1 spectral 0.938  knn20 0.938  frac T>0 0.20
2 spectral 0.979  knn20 0.979  frac T>0 0.20
vote_links ref seed1 fold0: 0.979

```

## run_python Check whether weighted-kNN ever differs from spectral placement, on rqa and autocorr folds.

```python
import numpy as np
from movement_lab import load, standardize, folds, train_map, links, dist, kmeans, top_vectors, unit_rows, GROUPS, hits

def ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100):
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
    return S, T

def placements(T, d, U, w, centres, gtr, k=20):
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    g_sp = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    g_kn = np.zeros(len(T), int)
    for t in range(len(T)):
        idx = np.argsort(T[t])[::-1][:k]
        wt = T[t][idx]
        wt = wt / wt.sum() if wt.sum() > 0 else np.full(k, 1.0 / k)
        sc = np.zeros(GROUPS)
        np.add.at(sc, gtr[idx], wt)
        g_kn[t] = int(sc.argmax())
    return g_sp, g_kn

for sname in ("rqa", "autocorr"):
    X, y, child = load(sname)
    for seed in (1, 2):
        for fi in (0, 1):
            te = folds(child, seed)[fi]
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            S, T = ensemble(Ztr, Zte, seed)
            w, U, d = top_vectors(S, GROUPS)
            lab, centres = kmeans(unit_rows(U), GROUPS, seed)
            g_sp, g_kn = placements(T, d, U, w, centres, lab)
            diff = int((g_sp != g_kn).sum())
            print("%s seed%d fold%d: spectral %.3f  knn %.3f  rows differing %d" %
                  (sname, seed, fi, np.mean(hits(lab, g_sp, y[tr], y[te])),
                   np.mean(hits(lab, g_kn, y[tr], y[te])), diff))
```

```
script: scripts/step06.py
exit code: 0   time: 14.21 s
--- stdout ---
rqa seed1 fold0: spectral 0.646  knn 0.646  rows differing 3
rqa seed1 fold1: spectral 0.646  knn 0.646  rows differing 2
rqa seed2 fold0: spectral 0.708  knn 0.708  rows differing 0
rqa seed2 fold1: spectral 0.500  knn 0.479  rows differing 2
autocorr seed1 fold0: spectral 0.938  knn 0.938  rows differing 0
autocorr seed1 fold1: spectral 0.938  knn 0.938  rows differing 0
autocorr seed2 fold0: spectral 0.979  knn 0.979  rows differing 0
autocorr seed2 fold1: spectral 0.812  knn 0.812  rows differing 1

```

## score vote_links ensemble (30 maps, 8x8, 100 passes) but test rows placed by similarity-weighted top-20 kNN on the test-train co-association matrix instead of spectral projection.

```python
import numpy as np
from movement_lab import train_map, links, dist, kmeans, top_vectors, unit_rows, GROUPS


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
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    gtr = lab
    k = 20
    gte = np.zeros(len(Zte), int)
    for t in range(len(Zte)):
        idx = np.argsort(T[t])[::-1][:k]
        wt = T[t][idx]
        wt = wt / wt.sum() if wt.sum() > 0 else np.full(k, 1.0 / k)
        sc = np.zeros(GROUPS)
        np.add.at(sc, gtr[idx], wt)
        gte[t] = int(sc.argmax())
    return gtr, gte
```

```
mean 0.8949, best so far 0.8944 on the same seeds: +0.0005 (standard error 0.0017; children better / worse: 11 / 9)
  rqa       0.6389  (+0.0012)
  autocorr  0.9132  (+0.0069)
  spectr    0.9826  (+0.0012)
  mix       0.9699  (-0.0081)
  tsfresh   0.9699  (+0.0012)
time 23.7 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the idea: the 30-map robust ensemble (8x8 grids, 100 passes, clipped to 3 sd) exactly as in vote_links, but test rows placed by a similarity-weighted top-20 kNN over the test–train co-association matrix T (weights = s_ij/sum, majority group by weight sum) instead of the spectral projection onto the ensemble eigenspace. Local checks on 8 folds (rqa, autocorr, seeds 1–2) showed the two placements differ on only 0–3 rows per fold, with no consistent gain (one fold slightly worse). The fixed scorer: mean 0.8949 vs best 0.8944, +0.0005 with se 0.0017 and 11 children better / 9 worse — within noise (threshold ~0.005). Conclusion: the idea is neutral, not an improvement. Likely reason: T is sparse (~20% of entries nonzero, median nonzero ~0.03), so the top-20 weighted vote is dominated by a handful of large co-association values and effectively reproduces the spectral placement the ensemble already makes; the borderline rows it was meant to fix are not distinguishable in this co-association space. (Whether a different neighbour count k would help is untested — guess: no, for the same sparsity reason.)
