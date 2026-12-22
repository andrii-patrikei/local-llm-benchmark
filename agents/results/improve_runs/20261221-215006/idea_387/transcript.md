# Normalize spectral embedding rows

Keep the 30-map, 8x8 vote_links ensemble and clipping unchanged, but replace only its final spectral reading: take the seven leading eigenvectors of the averaged training similarity, row-normalize them with unit_rows, run kmeans with k=7, and place test rows using their normalized seven-dimensional embedding and the resulting centres. Use the same map seeds and kmeans seed throughout.

Why: Row normalization removes differences in spectral embedding magnitude that can pull small or outlying segments toward large groups. It directly targets the group-reading step, which established results identify as the main weakness.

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

## run_python compare variant vs baseline on autocorr, seed 1, fold 0

```python
import time, numpy as np
from movement_lab import (load, standardize, train_map, dist, links, top_vectors,
                          unit_rows, kmeans, hits, folds, GROUPS)
from movement_lab import vote_links

def variant(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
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
    # NEW reading: row-normalize both sides, plain projection
    V = unit_rows(unit_rows(T) @ unit_rows(U))
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte

def base(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
A, B = standardize(X[tr], X[te])

t0 = time.time(); g = base(A, B, 1); t1 = time.time()
print("base  acc=%.4f  time=%.1fs  ngroups=%d" % (hits(*g, y[tr], y[te]).mean(), t1-t0, len(set(g[0])|set(g[1]))))
t0 = time.time(); g2 = variant(A, B, 1); t1 = time.time()
print("var   acc=%.4f  time=%.1fs  ngroups=%d" % (hits(*g2, y[tr], y[te]).mean(), t1-t0, len(set(g2[0])|set(g2[1]))))

```

```
script: scripts/step01.py
exit code: 0   time: 3.99 s
--- stdout ---
base  acc=0.9375  time=2.0s  ngroups=7
var   acc=0.9375  time=1.9s  ngroups=7

```

## run_python check whether variant test labels differ from baseline across folds

```python
import numpy as np
from movement_lab import load, standardize, train_map, dist, links, top_vectors, unit_rows, kmeans, hits, folds, GROUPS
from movement_lab import vote_links

def ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T, d

def variant(Ztr, Zte, seed):
    S, T, d = ensemble(Ztr, Zte, seed)
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(unit_rows(T) @ unit_rows(U))
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def base(Ztr, Zte, seed):
    return vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

for s in ("autocorr", "spectr"):
    X, y, child = load(s)
    for seed in (1, 2):
        for fi in range(3):
            te = folds(child, seed, 9)[fi]
            tr = np.setdiff1d(np.arange(len(y)), te)
            A, B = standardize(X[tr], X[te])
            gb = base(A, B, seed); gv = variant(A, B, seed)
            ab, av = hits(*gb, y[tr], y[te]).mean(), hits(*gv, y[tr], y[te]).mean()
            diff = (np.asarray(gb[1]) != np.asarray(gv[1])).mean()
            print(f"{s:9s} seed={seed} fold={fi}: base={ab:.4f} var={av:.4f} test-label-diff={diff:.2%}")

```

```
script: scripts/step02.py
exit code: 0   time: 44.57 s
--- stdout ---
autocorr  seed=1 fold=0: base=0.9375 var=0.9375 test-label-diff=0.00%
autocorr  seed=1 fold=1: base=0.9375 var=0.9375 test-label-diff=0.00%
autocorr  seed=1 fold=2: base=0.9583 var=0.9583 test-label-diff=0.00%
autocorr  seed=2 fold=0: base=0.9792 var=0.9792 test-label-diff=0.00%
autocorr  seed=2 fold=1: base=0.8125 var=0.8125 test-label-diff=0.00%
autocorr  seed=2 fold=2: base=0.8958 var=0.8958 test-label-diff=0.00%
spectr    seed=1 fold=0: base=1.0000 var=1.0000 test-label-diff=0.00%
spectr    seed=1 fold=1: base=0.9792 var=0.9792 test-label-diff=0.00%
spectr    seed=1 fold=2: base=1.0000 var=1.0000 test-label-diff=0.00%
spectr    seed=2 fold=0: base=0.9792 var=0.9792 test-label-diff=0.00%
spectr    seed=2 fold=1: base=0.9167 var=0.9167 test-label-diff=0.00%
spectr    seed=2 fold=2: base=1.0000 var=1.0000 test-label-diff=0.00%

```

## run_python check variant vs baseline on rqa, mix, tsfresh

```python
import numpy as np
from movement_lab import load, standardize, train_map, dist, links, top_vectors, unit_rows, kmeans, hits, folds, GROUPS
from movement_lab import vote_links

def variant(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
    S, T = np.zeros((len(Ztr),len(Ztr))), np.zeros((len(Zte),len(Ztr)))
    for i in range(30):
        W = train_map(Ztr, 1000*seed+i, 8, passes=100)
        a, b = dist(Ztr,W).argmin(1), dist(Zte,W).argmin(1)
        C = links(Ztr,W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1),1)); Q = C/d[:,None]/d
        S += Q[np.ix_(a,a)]/30; T += Q[np.ix_(b,a)]/30
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(unit_rows(T) @ unit_rows(U))
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

def base(Ztr, Zte, seed):
    return vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

for s in ("rqa", "mix", "tsfresh"):
    X, y, child = load(s)
    for seed in (1, 2):
        for fi in range(2):
            te = folds(child, seed, 9)[fi]
            tr = np.setdiff1d(np.arange(len(y)), te)
            A, B = standardize(X[tr], X[te])
            gb = base(A,B,seed); gv = variant(A,B,seed)
            ab, av = hits(*gb, y[tr], y[te]).mean(), hits(*gv, y[tr], y[te]).mean()
            diff = (np.asarray(gb[1]) != np.asarray(gv[1])).mean()
            tdiff = (np.asarray(gb[0]) != np.asarray(gv[0])).mean()
            print(f"{s:8s} seed={seed} f={fi}: base={ab:.4f} var={av:.4f} gtest-diff={diff:.1%} gtr-diff={tdiff:.1%}")

```

```
script: scripts/step03.py
exit code: 0   time: 42.69 s
--- stdout ---
rqa      seed=1 f=0: base=0.6458 var=0.6667 gtest-diff=2.1% gtr-diff=0.0%
rqa      seed=1 f=1: base=0.6042 var=0.6042 gtest-diff=0.0% gtr-diff=0.0%
rqa      seed=2 f=0: base=0.7083 var=0.7292 gtest-diff=2.1% gtr-diff=0.0%
rqa      seed=2 f=1: base=0.5208 var=0.5208 gtest-diff=4.2% gtr-diff=0.0%
mix      seed=1 f=0: base=1.0000 var=1.0000 gtest-diff=0.0% gtr-diff=0.0%
mix      seed=1 f=1: base=0.9583 var=0.9583 gtest-diff=0.0% gtr-diff=0.0%
mix      seed=2 f=0: base=0.9792 var=0.9792 gtest-diff=0.0% gtr-diff=0.0%
mix      seed=2 f=1: base=0.9167 var=0.9167 gtest-diff=0.0% gtr-diff=0.0%
tsfresh  seed=1 f=0: base=1.0000 var=1.0000 gtest-diff=0.0% gtr-diff=0.0%
tsfresh  seed=1 f=1: base=0.9583 var=0.9583 gtest-diff=0.0% gtr-diff=0.0%
tsfresh  seed=2 f=0: base=0.9792 var=0.9792 gtest-diff=0.0% gtr-diff=0.0%
tsfresh  seed=2 f=1: base=0.8750 var=0.8750 gtest-diff=0.0% gtr-diff=0.0%

```

## score vote_links 30x8x100 ensemble unchanged; final reading replaced by plain row-normalized projection (no degree/eigenvalue weighting) for test placement

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    # same 30-map, 8x8 ensemble as vote_links: same seeds, same links-based similarity
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    # new reading: 7 leading eigenvectors, row-normalized, kmeans k=7
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    # test rows: row-normalized similarity projected on row-normalized embedding, then unit rows
    V = unit_rows(unit_rows(T) @ unit_rows(U))
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8940, best so far 0.8944 on the same seeds: -0.0005 (standard error 0.0010; children better / worse: 5 / 9)
  rqa       0.6343  (-0.0035)
  autocorr  0.9074  (+0.0012)
  spectr    0.9826  (+0.0012)
  mix       0.9769  (-0.0012)
  tsfresh   0.9688  (+0.0000)
time 23.6 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: kept the best method's 30-map, 8x8, 100-pass clipped vote_links ensemble (same map seeds 1000*seed+i, same links-based normalized similarity S and T, same kmeans seed) and replaced only the final spectral reading: training rows clustered with kmeans on the seven unit-row-normalized leading eigenvectors (as before), but test rows were placed by projecting their row-normalized similarity onto the row-normalized eigenvectors and taking the nearest resulting centre — dropping the old degree- and eigenvalue-weighted projection (T/sqrt(Trow)/d @ U/w).

Local checks: on 20 folds across all five feature sets the new test labels were identical to the baseline everywhere except rqa (the weak set), where they differed by 2-4% on 3 folds with small accuracy gains.

Official score: mean 0.8940 vs best 0.8944 on the same seeds (difference -0.0005, standard error 0.0010; 5 children better, 9 worse). Per-set: rqa -0.0035, autocorr +0.0012, spectr +0.0012, mix -0.0012, tsfresh 0.0000 — all within noise.

Verdict: no improvement; the idea is effectively a no-op. Most likely reason: the old projection's extra weighting (1/d, 1/w) only rescales columns of the embedding, and nearest-centroid assignment in the row-normalized spectral space is insensitive to it — the clusters were already determined by the unit-normalized eigenvectors, so the "magnitude" the idea targets was not actually influencing the assignment. The apparent rqa gains in my local folds were fold-level noise that vanished across the full seed range (guess: untested directly). Not worth rescuing; stopping here.
