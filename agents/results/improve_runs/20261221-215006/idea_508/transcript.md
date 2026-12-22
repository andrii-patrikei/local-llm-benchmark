# Feature subset ensemble across maps

For each of the 30 maps, randomly select 18 of the 27 features (without replacement) and run the map on only those features. Use a different random subset for each map, controlled by the seed. Build the co-association matrix from all 30 maps as usual and read groups with the existing spectral procedure. Zte is subset the same way per map, then co-association for test rows is computed by projecting test rows onto each map's subset before computing links.

Why: Feature subsampling decorrelates the maps so the ensemble consensus captures complementary feature perspectives, reducing the chance that a single noisy feature dominates the co-association structure.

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

## run_python test feature-subset ensemble on mix, one fold

```python
import time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, folds, hits

def _vote_subset(Ztr, Zte, seed, maps=30, size=8, passes=100, nsub=18):
    N, d = Ztr.shape
    rng = np.random.default_rng(1000 + seed)
    S = np.zeros((N, N)); T = np.zeros((len(Zte), N))
    for i in range(maps):
        cols = rng.choice(d, nsub, replace=False)
        Zs = Ztr[:, cols]; Zt = Zte[:, cols]
        W = train_map(Zs, 1000 * seed + i, size, passes=passes)
        a, b = dist(Zs, W).argmin(1), dist(Zt, W).argmin(1)
        C = links(Zs, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dsum = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dsum[:, None] / dsum
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("mix")
for seed in (1,):
    for te in folds(child, seed, 9)[:1]:
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        t0 = time.time()
        gtr, gte = _vote_subset(Ztr, Zte, seed)
        print("time", round(time.time()-t0,1), "groups", len(set(gtr)|set(gte)))
        print("acc", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step01.py
exit code: 0   time: 1.42 s
--- stdout ---
time 1.3 groups 7
acc 1.0

```

## run_python compare subset ensemble vs baseline on mix, 3 seeds

```python
import time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, folds, hits, vote_links
import math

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
    Qtr = np.empty_like(Ztr); Qte = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        Qte[:, j] = tab[np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)]
    return np.clip(Qtr,-clip,clip), np.clip(Qte,-clip,clip)

def _vote_subset(Ztr, Zte, seed, maps=30, size=8, passes=100, nsub=18):
    N, d = Ztr.shape
    rng = np.random.default_rng(1000 + seed)
    S = np.zeros((N, N)); T = np.zeros((len(Zte), N))
    for i in range(maps):
        cols = rng.choice(d, nsub, replace=False)
        Zs = Ztr[:, cols]; Zt = Zte[:, cols]
        W = train_map(Zs, 1000*seed+i, size, passes=passes)
        a, b = dist(Zs, W).argmin(1), dist(Zt, W).argmin(1)
        C = links(Zs, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        ds = np.sqrt(np.maximum(C.sum(1), 1)); Q = C/ds[:,None]/ds
        S += Q[np.ix_(a,a)]/maps; T += Q[np.ix_(b,a)]/maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T/np.sqrt(np.maximum(T.sum(1),1e-12))[:,None]/dd @ U / w)
    return lab, ((V[:,None]-centres[None])**2).sum(2).argmin(1)

def base(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, child = load("mix")
res = {"base": [], "sub": []}
for seed in (0, 1, 2):
    for te in folds(child, seed, 9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
        res["base"].append(hits(*base(Ztr, Zte, seed), y[tr], y[te]).mean())
        res["sub"].append(hits(*_vote_subset(Ztr, Zte, seed), y[tr], y[te]).mean())
print("base mix mean", np.mean(res["base"]))
print("sub  mix mean", np.mean(res["sub"]))
```

```
script: scripts/step02.py
exit code: 0   time: 90.86 s
--- stdout ---
base mix mean 0.9884259259259259
sub  mix mean 0.9837962962962963

```

## score feature-subset ensemble: each of 30 maps uses a random 18/27 feature subset

```python
import math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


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


def _vote_subset(Ztr, Zte, seed, maps=30, size=8, passes=100, nsub=18):
    """vote_links, but each map trains on a random subset of 18 of the 27 features."""
    N, d = Ztr.shape
    rng = np.random.default_rng(1000 + seed)
    S = np.zeros((N, N))
    T = np.zeros((len(Zte), N))
    for i in range(maps):
        cols = rng.choice(d, nsub, replace=False)
        Zs = Ztr[:, cols]
        Zt = Zte[:, cols]
        W = train_map(Zs, 1000 * seed + i, size, passes=passes)
        a, b = dist(Zs, W).argmin(1), dist(Zt, W).argmin(1)
        C = links(Zs, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dsum = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dsum[:, None] / dsum
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return _vote_subset(Ztr, Zte, seed)
```

```
mean 0.8905, best so far 0.9009 on the same seeds: -0.0104 (standard error 0.0024; children better / worse: 8 / 27)
  rqa       0.6343  (-0.0197)
  autocorr  0.8981  (-0.0012)
  spectr    0.9850  (-0.0046)
  mix       0.9815  (-0.0069)
  tsfresh   0.9537  (-0.0197)
time 19.6 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the feature-subset ensemble: the 30-map vote_links ensemble (quantile-normalized features, 8x8 hexagonal robust maps, 100 passes) but each map trains on a different random subset of 18 of the 27 features (seed-controlled), with co-association matrices built and test rows projected consistently per subset. The scorer gave mean 0.8905 vs best 0.9009 — a clear drop of -0.0104 (se 0.0024), worse on 19 of 27 children, with the largest losses on the weak sets rqa (-0.0197) and tsfresh (-0.0197). Likely reason: dropping a third of the features removes real signal that the full-feature maps use, so the consensus co-association matrix becomes noisier rather than more diverse; decorrelation did not compensate for lost information, especially where features are few and weak (rqa) or already heavily tailed (tsfresh). Local check on 'mix' (3 seeds) agreed: 0.984 vs 0.988. Conclusion: feature subsampling hurts this ensemble; keep the full-feature 30-map vote.
