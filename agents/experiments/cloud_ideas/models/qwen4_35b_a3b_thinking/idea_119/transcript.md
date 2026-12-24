# Local majority for test rows

Copy the current vote_links body with maps=20, size=7, passes=200 and clip to [-2,2]. Build S and T exactly as now, then w,U,d=top_vectors(S,7); unit=unit_rows(U); lab,_=kmeans(unit,7,seed); and V=unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U / w). Replace the nearest-centre test rule by a local vote: compute E=((V[:,None]-unit[None])**2).sum(2); for each test row take the 9 smallest E values, use weights 1/(np.sqrt(E_selected)+1e-6), add each weight to the group of the corresponding training row, and return argmax of the seven accumulated weights. Keep lab as the training grouping.

Why: Test segments are assigned on the same spectral sheet as training points, so a crawling segment follows the nearby crawling patch instead of being pulled to a merged centroid. Local weighting also adapts to crowded and empty regions.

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

... [10432 characters cut] ...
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
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

```

## run_python Run local-majority idea on rqa and autocorr, seed 1: check runtime, groups, accuracy

```python
import numpy as np, time
import movement_lab as ml

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = ml.top_vectors(S, 7)
    unit = ml.unit_rows(U)
    lab, _ = ml.kmeans(unit, 7, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    E = ((V[:, None] - unit[None]) ** 2).sum(2)
    idx = np.argpartition(E, 9, axis=1)[:, :9]
    out = np.zeros(len(Zte), int)
    for r in range(len(Zte)):
        sel = idx[r]
        wt = 1.0 / (np.sqrt(E[r, sel]) + 1e-6)
        out[r] = np.bincount(lab[sel], weights=wt, minlength=7).argmax()
    return lab, out

for s in ("rqa", "autocorr"):
    X, y, child = ml.load(s)
    folds = ml.folds(child, 1, 9)
    te = folds[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = ml.standardize(X[tr], X[te])
    t0 = time.time()
    gtr, gte = cluster(Ztr, Zte, 1)
    print(s, "time %.1f" % (time.time()-t0), "n_groups tr", len(set(gtr.tolist())), "te", len(set(gte.tolist())))
    print(" acc", ml.hits(gtr, gte, y[tr], y[te]).mean())
    # compare with nearest-centre rule
    import movement_lab as m2
    print(" best score dict:", ml.score(cluster, sets=(s,), seeds=(1,)))
```

```
script: scripts/step01.py
exit code: 0   time: 3.15 s
--- stdout ---
rqa time 0.3 n_groups tr 7 te 7
 acc 0.7916666666666666
 best score dict: {'rqa': 0.8032407407407407, 'mean': 0.8032407407407407}
autocorr time 0.2 n_groups tr 7 te 7
 acc 0.9791666666666666
 best score dict: {'autocorr': 0.9652777777777778, 'mean': 0.9652777777777778}

```

## run_python Compare local-vote vs current best on all 9 folds of rqa and autocorr, seed 1

```python
import numpy as np
import movement_lab as ml

def base(Ztr, Zte, seed):
    return ml.vote_links(np.clip(Ztr,-2,2), np.clip(Zte,-2,2), seed, maps=20, size=7, passes=200)

def local(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/maps; T += Q[np.ix_(b,a)]/maps
    w, U, d = ml.top_vectors(S, 7); unit = ml.unit_rows(U)
    lab, _ = ml.kmeans(unit, 7, seed)
    V = ml.unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/d @ U/w)
    E = ((V[:,None]-unit[None])**2).sum(2)
    idx = np.argpartition(E, 9, axis=1)[:, :9]
    out = np.zeros(len(Zte), int)
    for r in range(len(Zte)):
        sel = idx[r]; wt = 1.0/(np.sqrt(E[r,sel])+1e-6)
        out[r] = np.bincount(lab[sel], weights=wt, minlength=7).argmax()
    return lab, out

for s in ("rqa","autocorr"):
    X,y,child = ml.load(s)
    for k in range(9):
        te = ml.folds(child, 1, 9)[k]
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr,Zte = ml.standardize(X[tr], X[te])
        h1 = ml.hits(*base(Ztr,Zte,1), y[tr], y[te]).mean()
        h2 = ml.hits(*local(Ztr,Zte,1), y[tr], y[te]).mean()
        print(s, k, "base %.3f local %.3f" % (h1,h2))
```

```
script: scripts/step02.py
exit code: 0   time: 8.95 s
--- stdout ---
rqa 0 base 0.812 local 0.792
rqa 1 base 0.854 local 0.854
rqa 2 base 0.792 local 0.792
rqa 3 base 0.792 local 0.792
rqa 4 base 0.792 local 0.792
rqa 5 base 0.854 local 0.854
rqa 6 base 0.750 local 0.750
rqa 7 base 0.750 local 0.750
rqa 8 base 0.854 local 0.854
autocorr 0 base 0.979 local 0.979
autocorr 1 base 0.938 local 0.938
autocorr 2 base 0.958 local 0.958
autocorr 3 base 1.000 local 1.000
autocorr 4 base 0.979 local 0.979
autocorr 5 base 0.979 local 0.979
autocorr 6 base 0.938 local 0.938
autocorr 7 base 0.938 local 0.938
autocorr 8 base 0.979 local 0.979

```

## score Local majority vote (9 nearest training rows on the spectral sheet, inverse-distance weights) instead of nearest-centre for test rows

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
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
    w, U, d = top_vectors(S, 7)
    unit = unit_rows(U)
    lab, _ = kmeans(unit, 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    E = ((V[:, None] - unit[None]) ** 2).sum(2)
    idx = np.argpartition(E, 9, axis=1)[:, :9]
    out = np.zeros(len(Zte), int)
    for r in range(len(Zte)):
        sel = idx[r]
        wt = 1.0 / (np.sqrt(E[r, sel]) + 1e-6)
        out[r] = np.bincount(lab[sel], weights=wt, minlength=7).argmax()
    return lab, out
```

```
mean 0.8866, best so far 0.8872 on the same seeds: -0.0006 (standard error 0.0009; children better / worse: 3 / 4)
  rqa       0.8096  (-0.0012)
  autocorr  0.9635  (+0.0000)
time 2.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: vote_links body (20 short 7x7 maps, S/T link matrices, top_vectors, k-means) with the nearest-centre test rule replaced by a local majority vote — for each test row, the 9 nearest training rows in the 7-dim spectral embedding (V vs unit(U)), weighted 1/(distance+1e-6), summed per group label. Runs fast (~0.3 s per fold), always 7 groups, deterministic.

Scores: mean 0.8866 vs best 0.8872 (-0.0006, se 0.0009); rqa 0.8096 (-0.0012), autocorr 0.9635 (0.0000). My own fold-by-fold check on rqa/autocorr (seed 1, all 9 folds) showed the local vote changes the answer on only 1 of 18 folds and makes it slightly worse there — a wash, not a gain.

Most likely reason: the spectral sheet is already well separated for these features, so a test row's 9 nearest training rows almost always share one k-means label; the inverse-distance weighting then reproduces exactly the nearest-centre decision. Local weighting only differs where a test row sits between two merged groups, and there the 9-neighbour vote is no more reliable than the centroid (guess: the boundary cases are the genuinely ambiguous crawling/shuttle segments, where neither rule can be right). No improvement, so I did not rescue it with other neighbourhood sizes or kernels.
