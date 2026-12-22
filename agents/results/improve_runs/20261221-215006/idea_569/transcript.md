# Weighted ensemble favoring stable maps

After training all 30 maps, compute for each map the silhouette-like quality: for each training row, the Manhattan distance to its best node minus the distance to its second-best node, averaged over all rows. Rank the 30 maps by this score. Use only the top 20 maps to build the co-association matrix, weighting each map's contribution equally among the 20 selected. This keeps the best-converged maps and drops poorly-fit ones.

Why: Not all 30 maps converge equally well on every feature set; selecting the 20 highest-quality maps reduces noisy co-association entries from poorly-fitted maps while retaining enough diversity for robust spectral reading.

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

## run_python test weighted-ensemble (top 20 of 30 maps) on autocorr, seed 1

```python
import math, time
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, score

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster(Ztr, Zte, seed, maps=30, keep=20, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    per = []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        dtr = dist(Ztr, W)          # Manhattan, rows x nodes
        a = dtr.argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dd[:, None] / dd
        # quality: mean margin between second-best and best node distance
        srt = np.sort(dtr, axis=1)
        q = float((srt[:, 1] - srt[:, 0]).mean())
        per.append((q, a, b, Q[np.ix_(a, a)], Q[np.ix_(b, a)]))
    order = np.argsort([-p[0] for p in per])
    sel = order[:keep]
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for j in sel:
        q, a, b, Si, Ti = per[j]
        S += Si / keep; T += Ti / keep
    dvec = np.sqrt(np.maximum(S.sum(1), 1e-12))
    w, U, _ = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dvec @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
print(score(cluster, sets=("autocorr",), seeds=(1,)))
print("time", time.time() - t0)
```

```
script: scripts/step01.py
exit code: 0   time: 9.99 s
--- stdout ---
{'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}
time 9.903878211975098

```

## run_python compare old best vs weighted ensemble on autocorr, seeds 1-2

```python
import numpy as np, time
from movement_lab import vote_links, score
import importlib.util, sys
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

# reuse the new cluster from previous step by redefining quickly via exec of stored file
code = open("scripts/step01.py").read()
ns = {}
exec(code.split("t0 = time.time()")[0], ns)
new = ns["cluster"]

t0=time.time()
a = score(best.cluster, sets=("autocorr",), seeds=(1,2))
b = score(new, sets=("autocorr",), seeds=(1,2))
print("old ", a, time.time()-t0)
t0=time.time()
print("new ", b, time.time()-t0)
```

```
script: scripts/step02.py
exit code: 0   time: 35.92 s
--- stdout ---
old  {'autocorr': 0.8969907407407407, 'mean': 0.8969907407407407} 35.837411880493164
new  {'autocorr': 0.8923611111111112, 'mean': 0.8923611111111112} 4.76837158203125e-07

```

## score vote_links 30 maps ranked by best/second-best node margin, top 20 kept, equal weights

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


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


def cluster(Ztr, Zte, seed, maps=30, keep=20, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    per = []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        dtr = dist(Ztr, W)
        a = dtr.argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dd[:, None] / dd
        srt = np.sort(dtr, axis=1)
        q = float((srt[:, 1] - srt[:, 0]).mean())
        per.append((q, a, Q[np.ix_(a, a)], Q[np.ix_(b, a)]))
    sel = np.argsort([-p[0] for p in per])[:keep]
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for j in sel:
        _, a, Si, Ti = per[j]
        S += Si / keep
        T += Ti / keep
    dvec = np.sqrt(np.maximum(S.sum(1), 1e-12))
    w, U, _ = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dvec @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8981, best so far 0.9009 on the same seeds: -0.0028 (standard error 0.0010; children better / worse: 3 / 13)
  rqa       0.6447  (-0.0093)
  autocorr  0.8970  (-0.0023)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9711  (-0.0023)
time 25.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: qnorm-clipped features (as in best.py), then 30 short robust maps (size 8, 100 passes) as in vote_links; each map is scored by the mean margin between the second-best and best node (Manhattan) over the training rows, the 20 highest-scoring maps are kept and contribute equally (weight 1/20) to the row-level co-association matrices S and T, which are read by the same spectral clustering + k-means as vote_links.

Scores: mean 0.8981 vs the current best 0.9009 on the same seeds (-0.0028, SE 0.0010); rqa -0.0093, autocorr -0.0023, tsfresh -0.0023, spectr and mix unchanged. Local check on autocorr (seeds 1-2) agreed: 0.8924 vs 0.8970. The selection is slightly worse, not better, and worse on most folds (3 children better / 13 worse).

Most likely reason: the margin between best and second-best node measures how decisively a map separates rows, not how well its links match the task structure; dropping the "least decisive" maps removes exactly the maps whose node-link patterns carry the most information about mixed/overlapping segments, and with only 20 of 30 maps the co-association matrix loses diversity, so the spectral reading is noisier. (guess: the ranking correlates with feature-set tail behaviour rather than cluster quality, so on heavy-tailed sets like rqa it selects the worst maps.)
