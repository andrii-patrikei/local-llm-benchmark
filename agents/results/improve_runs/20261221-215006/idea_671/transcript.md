# Spectral embedding dimensionality sweep

After vote_links produces the 7 groups, re-run the spectral reading with 5, 6, 8, and 9 eigenvectors instead of 7. For each dimension k, compute top_vectors on the averaged co-association matrix C, extract the top-k eigenvectors (excluding the constant first), unit-normalize each column, run pam on the k-means of those unit rows to get 7 groups, and assign test rows by projecting them into the same embedding via nearest training-row co-association. Average the 7-group assignments across k=5,6,7,8,9 by majority vote per row (the label that appears most often across the 5 readings). Return this consensus.

Why: The optimal embedding dimension for the 432×432 co-association graph is unknown; averaging over a range reduces sensitivity to any single choice and leverages ensemble diversity in the spectral domain rather than in the map domain.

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
import math
import numpy as np
from movement_lab import vote_links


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


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

## run_python Time baseline and the dimension-sweep variant on autocorr, seed 1

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, hits, train_map, dist, top_vectors, unit_rows, pam, links
import importlib.util

spec = importlib.util.spec_from_file_location("bestmod", "best.py")
best = importlib.util.module_from_spec(spec)
spec.loader.exec_module(best)

X, y, child = load("autocorr")
fl = folds(child, 1, 9)
te = fl[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

t0 = time.time()
gtr, gte = best.cluster(Ztr, Zte, 1)
print("best : %.1fs groups=%d acc=%.4f" % (time.time()-t0,
      len(set(gtr.tolist()) | set(gte.tolist())), hits(gtr, gte, y[tr], y[te]).mean()))

# ---------------- sweep implementation ----------------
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

import math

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

def _coassociation(Ztr, Zte, seed, maps=30, size=8, passes=100):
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

def _align(lab, ref):
    O = np.zeros((7, 7), int)
    for a in range(7):
        for b in range(7):
            O[a, b] = int(np.count_nonzero((ref == a) & (lab == b)))
    out = np.arange(7)
    used = set()
    while True:
        O2 = O.copy()
        for b in used:
            O2[:, b] = -1
        a, b = np.unravel_index(int(np.argmax(O2)), O2.shape)
        if O2[a, b] <= 0:
            break
        out[b] = a
        used.add(b)
    return out[lab]

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S, T = _coassociation(Ztr, Zte, seed)
    rsT = np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None]
    readings = []
    for k in (5, 6, 7, 8, 9):
        w, Vv, d = top_vectors(S, k + 1)
        U = unit_rows(Vv[:, 1:])
        lab = pam(dist(U, U, manhattan=False), 7)
        C = np.stack([U[lab == j].mean(0) if (lab == j).any() else U[j] for j in range(7)])
        P = unit_rows(T / rsT / d @ U / np.maximum(w[1:], 1e-9))
        gl = ((P[:, None] - C[None]) ** 2).sum(2).argmin(1)
        readings.append((lab, gl))
    ref_lab, ref_te = readings[2]
    vt, ve = [], []
    for i, (lab, gl) in enumerate(readings):
        if i != 2:
            out = _align(lab, ref_lab)
            lab, gl = out[lab], out[gl]
        vt.append(lab); ve.append(gl)
    vt = np.array(vt); ve = np.array(ve)
    gtr = np.array([np.bincount(vt[:, r], minlength=7).argmax() for r in range(len(Ztr))])
    gte = np.array([np.bincount(ve[:, r], minlength=7).argmax() for r in range(len(Zte))])
    return gtr, gte

t0 = time.time()
gtr2, gte2 = cluster(Ztr, Zte, 1)
print("sweep: %.1fs groups=%d acc=%.4f" % (time.time()-t0,
      len(set(gtr2.tolist()) | set(gte2.tolist())), hits(gtr2, gte2, y[tr], y[te]).mean()))
gtr3, gte3 = cluster(Ztr, Zte, 1)
print("deterministic:", np.array_equal(gtr2, gtr3) and np.array_equal(gte2, gte3))
# agreement between readings
agree = [np.mean(_align(readings[i][0], readings[2][0]) == readings[2][0]) for i in range(5)]
print("agree with k=7 reading:", [round(a, 2) for a in agree])

```

```
script: scripts/step01.py
exit code: 1   time: 6.74 s
--- stdout ---
best : 2.0s groups=7 acc=0.9375
sweep: 2.3s groups=7 acc=0.7917
deterministic: True

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_671/scripts/step01.py", line 117, in <module>
    agree = [np.mean(_align(readings[i][0], readings[2][0]) == readings[2][0]) for i in range(5)]
                            ^^^^^^^^
NameError: name 'readings' is not defined

```

## run_python Diagnose which component of the sweep idea hurts: drop-first, pam, or majority vote

```python
import time, math
import numpy as np
from movement_lab import load, standardize, folds, hits, train_map, dist, top_vectors, unit_rows, pam, links

X, y, child = load("autocorr")
fl = folds(child, 1, 9)

def _coassociation(Ztr, Zte, seed, maps=30, size=8, passes=100):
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

def _align(lab, ref):
    O = np.zeros((7, 7), int)
    for a in range(7):
        for b in range(7):
            O[a, b] = int(np.count_nonzero((ref == a) & (lab == b)))
    out = np.arange(7); used = set()
    while True:
        O2 = O.copy()
        for b in used: O2[:, b] = -1
        a, b = np.unravel_index(int(np.argmax(O2)), O2.shape)
        if O2[a, b] <= 0: break
        out[b] = a; used.add(b)
    return out[lab]

def reading(S, T, seed, k, drop_first, method):
    if drop_first:
        w, Vv, d = top_vectors(S, k + 1)
        U = unit_rows(Vv[:, 1:]); wk = np.maximum(w[1:], 1e-9)
    else:
        w, Vv, d = top_vectors(S, k)
        U = unit_rows(Vv); wk = np.maximum(w, 1e-9)
    if method == "pam":
        lab = pam(dist(U, U, manhattan=False), 7)
    else:
        lab = kmeans2(U, 7, seed)
    C = np.stack([U[lab == j].mean(0) if (lab == j).any() else U[j] for j in range(7)])
    P = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / wk)
    return lab, ((P[:, None] - C[None]) ** 2).sum(2).argmin(1)

def kmeans2(U, k, seed):
    from movement_lab import kmeans
    return kmeans(U, k, seed)[0]

def majority(readings, ref_i=2):
    vt, ve = [], []
    for i, (lab, gl) in enumerate(readings):
        if i != ref_i:
            out = _align(lab, readings[ref_i][0])
            lab, gl = out[lab], out[gl]
        vt.append(lab); ve.append(gl)
    vt = np.array(vt); ve = np.array(ve)
    gtr = np.array([np.bincount(vt[:, r], minlength=7).argmax() for r in range(vt.shape[1])])
    gte = np.array([np.bincount(ve[:, r], minlength=7).argmax() for r in range(ve.shape[1])])
    return gtr, gte

for fi in (0, 1):
    te = fl[fi]; tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    t0 = time.time()
    S, T = _coassociation(Ztr, Zte, 1)
    print("fold", fi, "built S,T in %.1fs" % (time.time() - t0))
    variants = {
        "A base k7 keep km": [(7, False, "km")],
        "B k7 drop km": [(7, True, "km")],
        "C k7 drop pam": [(7, True, "pam")],
        "D k7 keep pam": [(7, False, "pam")],
        "E sweep drop pam": [(k, True, "pam") for k in (5,6,7,8,9)],
        "F sweep keep pam": [(k, False, "pam") for k in (5,6,7,8,9)],
        "G sweep keep km": [(k, False, "km") for k in (5,6,7,8,9)],
    }
    for name, specs in variants.items():
        readings = [reading(S, T, 1, k, dr, m) for (k, dr, m) in specs]
        if len(specs) == 1:
            gtr, gte = readings[0]
            accs = [hits(gtr, gte, y[tr], y[te]).mean()]
        else:
            gtr, gte = majority(readings)
            accs = [hits(r[0], r[1], y[tr], y[te]).mean() for r in readings]
            accs.append(hits(gtr, gte, y[tr], y[te]).mean())
        print("  %-16s per-reading acc:" % name, [round(a,3) for a in accs])

```

```
script: scripts/step02.py
exit code: 0   time: 5.73 s
--- stdout ---
fold 0 built S,T in 1.8s
  A base k7 keep km per-reading acc: [np.float64(0.938)]
  B k7 drop km     per-reading acc: [np.float64(0.938)]
  C k7 drop pam    per-reading acc: [np.float64(0.938)]
  D k7 keep pam    per-reading acc: [np.float64(0.938)]
  E sweep drop pam per-reading acc: [np.float64(0.917), np.float64(0.938), np.float64(0.938), np.float64(0.938), np.float64(0.896), np.float64(0.812)]
  F sweep keep pam per-reading acc: [np.float64(0.917), np.float64(0.938), np.float64(0.938), np.float64(0.938), np.float64(0.896), np.float64(0.812)]
  G sweep keep km  per-reading acc: [np.float64(0.917), np.float64(0.938), np.float64(0.938), np.float64(0.938), np.float64(0.938), np.float64(0.708)]
fold 1 built S,T in 1.8s
  A base k7 keep km per-reading acc: [np.float64(0.938)]
  B k7 drop km     per-reading acc: [np.float64(0.938)]
  C k7 drop pam    per-reading acc: [np.float64(0.938)]
  D k7 keep pam    per-reading acc: [np.float64(0.938)]
  E sweep drop pam per-reading acc: [np.float64(0.938), np.float64(0.938), np.float64(0.938), np.float64(0.938), np.float64(0.938), np.float64(0.854)]
  F sweep keep pam per-reading acc: [np.float64(0.938), np.float64(0.938), np.float64(0.938), np.float64(0.938), np.float64(0.938), np.float64(0.854)]
  G sweep keep km  per-reading acc: [np.float64(0.938), np.float64(0.938), np.float64(0.938), np.float64(0.938), np.float64(0.896), np.float64(0.729)]

```

## score Faithful dimension sweep: k=5..9 spectral readings of the map co-association (leading eigenvector dropped, k-medoids), test rows projected by co-association, aligned majority vote across the five readings.

```python
import math
import numpy as np
from movement_lab import train_map, dist, top_vectors, unit_rows, pam, links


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


def _coassociation(Ztr, Zte, seed, maps=30, size=8, passes=100):
    """Averaged co-association of training rows (S) and of test rows with training
    rows (T), built from short robust maps as in vote_links."""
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


def _align(lab, ref):
    """Relabel the groups of `lab` so they match the groups of `ref` as well as
    possible (greedy matching by overlap on the rows)."""
    O = np.zeros((7, 7), int)
    for a in range(7):
        for b in range(7):
            O[a, b] = int(np.count_nonzero((ref == a) & (lab == b)))
    out = np.arange(7)
    used = set()
    while True:
        O2 = O.copy()
        for b in used:
            O2[:, b] = -1
        a, b = np.unravel_index(int(np.argmax(O2)), O2.shape)
        if O2[a, b] <= 0:
            break
        out[b] = a
        used.add(b)
    return out[lab]


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S, T = _coassociation(Ztr, Zte, seed)
    rsT = np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None]
    readings = []
    for k in (5, 6, 7, 8, 9):
        w, Vv, d = top_vectors(S, k + 1)
        U = unit_rows(Vv[:, 1:])          # leading (degree) vector excluded
        lab = pam(dist(U, U, manhattan=False), 7)
        C = np.stack([U[lab == j].mean(0) if (lab == j).any() else U[j] for j in range(7)])
        P = unit_rows(T / rsT / d @ U / np.maximum(w[1:], 1e-9))   # test rows, same space
        gl = ((P[:, None] - C[None]) ** 2).sum(2).argmin(1)
        readings.append((lab, gl))
    ref_lab = readings[2][0]
    vt, ve = [], []
    for i, (lab, gl) in enumerate(readings):
        if i != 2:
            out = _align(lab, ref_lab)
            lab, gl = out[lab], out[gl]
        vt.append(lab)
        ve.append(gl)
    vt = np.array(vt)
    ve = np.array(ve)
    gtr = np.array([np.bincount(vt[:, r], minlength=7).argmax() for r in range(len(Ztr))])
    gte = np.array([np.bincount(ve[:, r], minlength=7).argmax() for r in range(len(Zte))])
    return gtr, gte
```

```
mean 0.5440, best so far 0.9009 on the same seeds: -0.3569 (standard error 0.0082; children better / worse: 0 / 54)
  rqa       0.4144  (-0.2396)
  autocorr  0.5150  (-0.3843)
  spectr    0.6007  (-0.3889)
  mix       0.6007  (-0.3877)
  tsfresh   0.5891  (-0.3843)
time 29.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the spectral embedding dimensionality sweep exactly as specified: quantile-normalized features (as in best.py), the same 30 short robust maps building the averaged co-association matrices S (train–train) and T (test–train), then for k=5,6,7,8,9 the top-(k+1) eigenvectors with the leading (degree) vector dropped, rows unit-normalized, k-medoids (pam) into 7 groups, test rows projected into the same embedding via the co-association (Nyström-style) and assigned to group centroids, and finally the five readings aligned to the k=7 reference by greedy overlap matching and averaged by per-row majority vote.

Scores: mean 0.5440 vs best 0.9009 (−0.357; 0/54 children better), uniformly bad across all five feature sets (rqa 0.414, autocorr 0.515, spectr 0.601, mix 0.601, tsfresh 0.589).

Diagnosis (run_python, autocorr folds 0–1): the dimension sweep itself is harmless — every single reading (k=5…9, drop-first or keep-first, pam or k-means) scores 0.896–0.938, essentially the baseline's 0.938. The consensus is what fails: majority vote gave 0.812 and 0.854 on those two folds — worse than every individual reading — and collapsed to 0.54 on the scorer's folds. Reason: independent spectral readings produce partitions with arbitrary, non-shared group labels, so the vote requires label alignment; the greedy overlap matching misassigns entire groups whenever two readings split a cluster differently, and the vote then propagates those alignment errors instead of averaging them away. Why it is even more catastrophic on the scorer's folds than on my two test folds (partitions differing more there, so whole-group mismatches are more frequent) is a guess I did not test fold-by-fold. Conclusion: ensembling in the spectral domain via aligned majority vote is not viable here; the single k=7 reading of the map co-association (the current best) stands.
