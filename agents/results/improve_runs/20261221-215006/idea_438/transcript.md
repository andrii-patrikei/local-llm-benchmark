# Reliability-weighted feature distances

After clipping, score each feature column by how often its values change a row's winning node across the 30 maps: swap that column between two rows and measure winner movement. Use weights proportional to these scores, normalized to sum to one, and compute all final test-to-training Manhattan distances with the weighted feature differences.

Why: The sets include weak features and some columns likely contribute mostly tail noise. Stability under the existing maps supplies a label-free reliability signal, while restricting the change to test distances preserves the successful ensemble.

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

## run_python time one cluster call and check it runs

```python
import time, numpy as np
import movement_lab as ml

def cluster(Ztr, Zte, seed):
    Ztr = np.clip(Ztr, -3, 3)
    Zte = np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, d = Ztr.shape
    S = np.zeros((n, n))
    rel = np.zeros(d)
    rng = np.random.default_rng(seed + 12345)
    sample = 60
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = ml.dist(Ztr, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dd[:, None] / dd
        S += Q[np.ix_(a, a)] / maps
        idx = rng.choice(n, sample, replace=False)
        orig = a[idx]
        for c in range(d):
            partner = rng.integers(0, n, sample)
            Z2 = Ztr[idx].copy()
            Z2[:, c] = Ztr[partner, c]
            b = ml.dist(Z2, W).argmin(1)
            rel[c] += (b != orig).mean() / maps
    w, U, _ = ml.top_vectors(S, ml.GROUPS)
    lab, _ = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    wt = rel / rel.sum()
    D = (np.abs(Zte[:, None, :] - Ztr[None]) * wt).sum(2)
    return lab, lab[D.argmin(1)]

X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1, 9)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time()-t0,1), "groups", len(set(gtr)|set(gte)))
print("acc", ml.hits(gtr, gte, y[tr], y[te]).mean())
print("rel spread", np.round(np.sort(np.sort(np.abs(Ztr).max(0))*0+1),2)[:3])
```

```
script: scripts/step01.py
exit code: 0   time: 2.12 s
--- stdout ---
time 2.0 groups 7
acc 0.8958333333333334
rel spread [1. 1. 1.]

```

## score reliability-weighted Manhattan kNN test assignment on top of the 30-map ensemble

```python
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr = np.clip(Ztr, -3, 3)
    Zte = np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, d = Ztr.shape
    S = np.zeros((n, n))
    rel = np.zeros(d)
    rng = np.random.default_rng(seed + 12345)
    sample = 60
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dd[:, None] / dd
        S += Q[np.ix_(a, a)] / maps
        idx = rng.choice(n, sample, replace=False)
        orig = a[idx]
        for c in range(d):
            partner = rng.integers(0, n, sample)
            Z2 = Ztr[idx].copy()
            Z2[:, c] = Ztr[partner, c]
            b = dist(Z2, W).argmin(1)
            rel[c] += (b != orig).mean() / maps
    w, U, _ = top_vectors(S, GROUPS)
    lab, _ = kmeans(unit_rows(U), GROUPS, seed)
    wt = rel / rel.sum()
    D = (np.abs(Zte[:, None, :] - Ztr[None]) * wt).sum(2)
    return lab, lab[D.argmin(1)]
```

```
mean 0.8870, best so far 0.8944 on the same seeds: -0.0074 (standard error 0.0038; children better / worse: 10 / 27)
  rqa       0.6354  (-0.0023)
  autocorr  0.8924  (-0.0139)
  spectr    0.9722  (-0.0093)
  mix       0.9688  (-0.0093)
  tsfresh   0.9664  (-0.0023)
time 25.3 s. Score calls left: 2.
```

## run_python compare base, unweighted kNN, weighted kNN on two sets

```python
import numpy as np, movement_lab as ml

def base(Ztr, Zte, seed):
    return ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

def parts(Ztr, Zte, seed):
    Ztr = np.clip(Ztr,-3,3); Zte = np.clip(Zte,-3,3)
    n, d = Ztr.shape
    S = np.zeros((n,n)); rel = np.zeros(d)
    rng = np.random.default_rng(seed+12345); sample=60
    for i in range(30):
        W = ml.train_map(Ztr, 1000*seed+i, 8, passes=100)
        a = ml.dist(Ztr, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1),1)); Q = C/dd[:,None]/dd
        S += Q[np.ix_(a,a)]/30
        idx = rng.choice(n, sample, replace=False); orig = a[idx]
        for c in range(d):
            p = rng.integers(0,n,sample); Z2 = Ztr[idx].copy(); Z2[:,c] = Ztr[p,c]
            rel[c] += (ml.dist(Z2,W).argmin(1) != orig).mean()/30
    w,U,_ = ml.top_vectors(S,7); lab,_ = ml.kmeans(ml.unit_rows(U),7,seed)
    return lab, rel

accs = {}
for s in ("autocorr","spectr"):
    X,y,ch = ml.load(s)
    for seed in (1,2):
        for te in ml.folds(ch, seed, 9)[:4]:
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = ml.standardize(X[tr], X[te])
            gtr,gte = base(Ztr,Zte,seed)
            accs.setdefault((s,"base"),[]).append(ml.hits(gtr,gte,y[tr],y[te]).mean())
            lab, rel = parts(Ztr,Zte,seed)
            for name, wt in (("knn_w", rel/rel.sum()), ("knn_plain", np.ones(27)/27)):
                D = (np.abs(Zte[:,None,:]-Ztr[None])*wt).sum(2)
                accs.setdefault((s,name),[]).append(ml.hits(lab, lab[D.argmin(1)], y[tr], y[te]).mean())
for k,v in accs.items(): print(k, round(np.mean(v),4))
```

```
script: scripts/step02.py
exit code: 0   time: 60.94 s
--- stdout ---
('autocorr', 'base') 0.9219
('autocorr', 'knn_w') 0.8984
('autocorr', 'knn_plain') 0.901
('spectr', 'base') 0.9818
('spectr', 'knn_w') 0.9714
('spectr', 'knn_plain') 0.9714

```

## finish 

```
Done.
```

## Summary

Built the reliability-weighted variant: after clipping, rebuilt the same 30 robust maps (size 8, 100 passes), scored each of the 27 columns by how often replacing its value with another row's value changed a sampled row's winning node (60 rows/map, averaged over maps), normalized these change rates to weights, and assigned each test row to the group of its nearest training row under the weighted Manhattan distance (training groups still from the 30-map spectral ensemble). Scored on all five sets: mean 0.8870 vs best 0.8944, i.e. -0.0074 with SE 0.0038 — clearly worse. A follow-up run on two sets showed why: the loss is caused by replacing vote_links' test-side embedding assignment (test rows projected via the T matrix into the spectral space and matched to cluster centres) with a plain nearest-training-row kNN — unweighted kNN was already below the base (0.901 vs 0.922 on autocorr) — while the reliability weighting itself contributed essentially nothing (weighted 0.8984 vs unweighted 0.9010, slightly worse). Most likely reason: the ensemble's shared low-dimensional embedding already denoises heavy-tailed features, so per-column reliability weights carry little extra signal, and single-row kNN in the 27-d feature space is a weaker test assignment than the embedding. (Guess: the winner-change rates are similar across columns because the robust map's clipped pull already limits tail influence.)
