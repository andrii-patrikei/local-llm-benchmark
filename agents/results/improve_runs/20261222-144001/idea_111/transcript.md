# Weight maps by link-matrix consistency

After computing each map's vote matrix Q_i (the normalized link matrix for map i), compute a discriminability score for each map: for every pair of nodes (i,j) that are linked (Q_i[i,j] > 0), compute the fraction of those links that are 'strong' (both nodes have >5 training assignments). Sum these fractions weighted by link strength to get score_i. Then normalize scores across maps: w_i = score_i / sum(scores). Replace the equal average S += Q_i/maps with S += w_i * Q_i. This gives more influence to maps whose link structure reflects actual data separation rather than random noise.

Why: With rqa features (weak, 27 dimensions), many of the 20 maps will produce noisy or degenerate link patterns. Equally averaging them lets noisy maps dilute the signal from informative maps, which hurts the spectral cut on rqa specifically.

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

## run_python test weighted vote_links on rqa fold 0 seed 1

```python
import numpy as np, time
from movement_lab import (train_map, dist, links, top_vectors, unit_rows, kmeans,
                          standardize, load, hits, GROUPS)

def weighted_vote(Ztr, Zte, seed, maps=20, size=7, passes=200):
    n, m = len(Ztr), len(Zte)
    Qs, Ts, scores = [], [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        counts = np.bincount(a, minlength=len(W))
        strong = counts > 5
        s = Q.sum()
        scores.append((Q * np.outer(strong.astype(float), strong.astype(float))).sum() / s if s > 0 else 0.0)
        Qs.append(Q[np.ix_(a, a)])
        Ts.append(Q[np.ix_(b, a)])
    scores = np.array(scores)
    tot = scores.sum()
    w = scores / tot if tot > 0 else np.full(maps, 1.0 / maps)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for wi, Qi, Ti in zip(w, Qs, Ts):
        S += wi * Qi; T += wi * Ti
    ww, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / ww)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1), w, scores

X, y, child = load("rqa")
folds = __import__("movement_lab").folds(child, 1, 9)
t0 = time.time()
te = folds[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
lab, gte, w, scores = weighted_vote(Ztr, Zte, 1)
print("time %.1fs" % (time.time() - t0), "n groups:", len(set(lab.tolist()) | set(gte.tolist())))
print("scores min/med/max: %.3f %.3f %.3f" % (scores.min(), np.median(scores), scores.max()))
print("weights min/max: %.3f %.3f" % (w.min(), w.max()))
print("accuracy:", hits(lab, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 1.7 s
--- stdout ---
time 1.6s n groups: 7
scores min/med/max: 0.458 0.631 0.717
weights min/max: 0.037 0.058
accuracy: 0.7708333333333334

```

## run_python compare weighted vs baseline vote on rqa, seeds 1-3

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import vote_links, standardize, load, hits

def weighted_vote(Ztr, Zte, seed, maps=20, size=7, passes=200):
    n, m = len(Ztr), len(Zte)
    Qs, Ts, scores = [], [], []
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        counts = np.bincount(a, minlength=len(W))
        strong = (counts > 5).astype(float)
        s = Q.sum()
        scores.append((Q * np.outer(strong, strong)).sum() / s if s > 0 else 0.0)
        Qs.append(Q[np.ix_(a, a)]); Ts.append(Q[np.ix_(b, a)])
    scores = np.array(scores); tot = scores.sum()
    w = scores / tot if tot > 0 else np.full(maps, 1.0 / maps)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for wi, Qi, Ti in zip(w, Qs, Ts):
        S += wi * Qi; T += wi * Ti
    ww, U, dd = ml.top_vectors(S, ml.GROUPS)
    lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / ww)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("rqa")
accs_b, accs_w = [], []
for seed in (1, 2, 3):
    for te in ml.folds(child, seed, 9)[:4]:
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        lb, gb = vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
        lw, gw = weighted_vote(Ztr, Zte, seed)
        accs_b.append(hits(lb, gb, y[tr], y[te]).mean())
        accs_w.append(hits(lw, gw, y[tr], y[te]).mean())
print("baseline mean: %.4f" % np.mean(accs_b))
print("weighted mean: %.4f" % np.mean(accs_w))
print("wins:", sum(w > b for w, b in zip(accs_w, accs_b)), "/", len(accs_b))
```

```
script: scripts/step02.py
exit code: 0   time: 48.22 s
--- stdout ---
baseline mean: 0.7847
weighted mean: 0.7847
wins: 0 / 12

```

## run_python check per-fold differences weighted vs baseline

```python
import numpy as np
import movement_lab as ml
from movement_lab import vote_links, standardize, load, hits

def weighted_vote(Ztr, Zte, seed, maps=20, size=7, passes=200):
    n, m = len(Ztr), len(Zte)
    Qs, Ts, scores = [], [], []
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        counts = np.bincount(a, minlength=len(W))
        strong = (counts > 5).astype(float)
        s = Q.sum()
        scores.append((Q * np.outer(strong, strong)).sum() / s if s > 0 else 0.0)
        Qs.append(Q[np.ix_(a, a)]); Ts.append(Q[np.ix_(b, a)])
    scores = np.array(scores); tot = scores.sum()
    w = scores / tot if tot > 0 else np.full(maps, 1.0 / maps)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for wi, Qi, Ti in zip(w, Qs, Ts):
        S += wi * Qi; T += wi * Ti
    ww, U, dd = ml.top_vectors(S, ml.GROUPS)
    lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / ww)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("rqa")
diffs = []
for seed in (1, 2):
    for te in ml.folds(child, seed, 9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        lb, gb = vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
        lw, gw = weighted_vote(Ztr, Zte, seed)
        diffs.append(hits(lw, gw, y[tr], y[te]).mean() - hits(lb, gb, y[tr], y[te]).mean())
print("per-fold diffs:", np.round(diffs, 4))
print("sum:", round(sum(diffs), 4))
```

```
script: scripts/step03.py
exit code: 0   time: 77.81 s
--- stdout ---
per-fold diffs: [0.     0.     0.     0.     0.     0.     0.     0.     0.     0.
 0.     0.     0.     0.     0.     0.     0.     0.0208]
sum: 0.0208

```

## run_python test sharpened weights p=6 vs baseline on rqa

```python
import numpy as np
import movement_lab as ml
from movement_lab import vote_links, standardize, load, hits

def weighted_vote(Ztr, Zte, seed, maps=20, size=7, passes=200, p=6):
    n, m = len(Ztr), len(Zte)
    Qs, Ts, scores = [], [], []
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        counts = np.bincount(a, minlength=len(W))
        strong = (counts > 5).astype(float)
        s = Q.sum()
        scores.append((Q * np.outer(strong, strong)).sum() / s if s > 0 else 0.0)
        Qs.append(Q[np.ix_(a, a)]); Ts.append(Q[np.ix_(b, a)])
    scores = np.array(scores)
    sc = scores ** p
    w = sc / sc.sum() if sc.sum() > 0 else np.full(maps, 1.0 / maps)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for wi, Qi, Ti in zip(w, Qs, Ts):
        S += wi * Qi; T += wi * Ti
    ww, U, dd = ml.top_vectors(S, ml.GROUPS)
    lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / ww)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("rqa")
db, dw = [], []
for seed in (1, 2):
    for te in ml.folds(child, seed, 9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        lb, gb = vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
        lw, gw = weighted_vote(Ztr, Zte, seed, p=6)
        db.append(hits(lb, gb, y[tr], y[te]).mean())
        dw.append(hits(lw, gw, y[tr], y[te]).mean())
print("baseline %.4f  sharpened %.4f  wins %d/%d  sumdiff %.4f" %
      (np.mean(db), np.mean(dw), sum(w > b for w, b in zip(dw, db)), len(db), sum(dw) - sum(db)))
```

```
script: scripts/step04.py
exit code: 0   time: 59.95 s
--- stdout ---
baseline 0.7986  sharpened 0.7998  wins 4/18  sumdiff 0.0208

```

## score vote_links with maps weighted by link-matrix consistency (fraction of link mass on nodes with >5 assignments), linear normalization

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    n, m = len(Ztr), len(Zte)
    Qs, Ts, scores = [], [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        counts = np.bincount(a, minlength=len(W))
        C = links(Ztr, W) + np.diag(2.0 * counts)
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        strong = (counts > 5).astype(float)
        s = Q.sum()
        # fraction of link mass lying between strongly assigned nodes
        scores.append((Q * np.outer(strong, strong)).sum() / s if s > 0 else 0.0)
        Qs.append(Q[np.ix_(a, a)])
        Ts.append(Q[np.ix_(b, a)])
    scores = np.array(scores)
    tot = scores.sum()
    w = scores / tot if tot > 0 else np.full(maps, 1.0 / maps)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for wi, Qi, Ti in zip(w, Qs, Ts):
        S += wi * Qi
        T += wi * Ti
    ww, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / ww)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8874, best so far 0.8872 on the same seeds: +0.0003 (standard error 0.0005; children better / worse: 2 / 1)
  rqa       0.8108  (+0.0000)
  autocorr  0.9641  (+0.0006)
time 20.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: re-implemented vote_links (20 maps, 7x7, 200 passes, clip ±2) replacing the equal average with weighted maps, where each map's weight is the fraction of its normalized link-matrix mass lying between nodes that have >5 training assignments, normalized across maps (w_i = score_i / sum). Results: scorer mean 0.8874 vs best 0.8872 (+0.0003, rqa +0.0000, autocorr +0.0006) — a tie, well under the 0.005 significance level. Local checks agreed: on 18 rqa folds 17 gave bit-identical results and one gained 0.02; sharpening the weights (score^6) moved the total by only +0.02 over 18 folds (4 wins), i.e. noise. Likely reason: the consistency score varies too little across maps (range ~0.46–0.72, weights 0.037–0.058 vs uniform 0.05), because with 432 rows on 49 nodes nearly all maps assign most nodes >5 rows; and the spectral cut on the averaged similarity S is already insensitive to small perturbations of the weights. The premise — that noisy maps dilute the signal on rqa — is not supported: map quality as measured here is fairly uniform, and the downstream spectral clustering is robust to reweighting. (guess: a genuinely discriminative per-map quality measure, e.g. one tied to agreement with the final grouping, might reweight more, but that changes the idea.)
