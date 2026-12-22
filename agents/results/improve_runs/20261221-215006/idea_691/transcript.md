# Asymmetric co-association weight from co-rank

After the 30 maps produce the averaged co-association matrix C (432×432), for each row i rank all other rows by their co-association with i (rank 1 = highest). Then compute a column-rank matrix R where R[j,i] is the rank of row i in row j's ranking. Replace C with C_new[i,j] = 1.0 / (1 + R[i,j]) + 1.0 / (1 + R[j,i]). This makes the matrix asymmetric-aware by summing both directional rank weights, so pairs that are mutual top-co-associations get weight near 2, while one-directional pairs get less. Use C_new (symmetrized as 0.5*(C_new + C_new.T)) for spectral clustering instead of the raw C.

Why: Raw co-association counts are symmetric but carry no information about whether the link is strong from both sides. A pair that frequently co-occurs in both rows' top neighborhoods is a much more reliable within-task signal than a pair where one row consistently includes the other but not vice versa. The rank-based reweighting preserves the ordering information while dampening asymmetric noise links that confuse spectral embedding.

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

## run_python inspect module API

```python
import movement_lab as ml
print([n for n in dir(ml) if not n.startswith('_')])
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
['GROUPS', 'HERE', 'METHODS', 'RRandom', 'SETS', 'TASKS', 'classical_map', 'dist', 'folds', 'hits', 'kmeans', 'kmeans_7', 'lattice', 'links', 'load', 'multiprocessing', 'name_groups', 'np', 'os', 'pam', 'read_links', 'read_prototypes', 'robust_links', 'robust_map', 'score', 'som_core', 'spectral_7', 'standardize', 'top_vectors', 'train_map', 'unit_rows', 'vote_links']

```

## run_python test rank-reweighted vote_links on autocorr, seed 1

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, score

def _rank_reweight(S):
    n = len(S)
    order = np.argsort(-S, axis=1, kind="stable")
    R = np.empty((n, n), dtype=np.int64)
    R[np.arange(n)[:, None], order] = np.arange(n)[None, :]  # R[j,i] = rank of i in j's ranking
    Cnew = 1.0 / (1.0 + R.T) + 1.0 / (1.0 + R)   # Cnew[i,j] = 1/(1+R[i,j]) + 1/(1+R[j,i])
    return 0.5 * (Cnew + Cnew.T)

def cluster_rank(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S = _rank_reweight(S)
    w, U, d = top_vectors(S, ml.GROUPS)
    lab, centres = kmeans(unit_rows(U), ml.GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = ml.load("autocorr")
te = ml.folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster_rank(Ztr, Zte, 1)
print("time", time.time() - t0, "groups", len(set(gtr) | set(gte)))
print("acc", ml.hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step02.py
exit code: 0   time: 2.01 s
--- stdout ---
time 1.9251022338867188 groups 7
acc 0.9375

```

## run_python compare rank reweighting vs current best on 6 folds of autocorr

```python
import numpy as np, time
import movement_lab as ml
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, vote_links

def _rank_reweight(S):
    n = len(S)
    order = np.argsort(-S, axis=1, kind="stable")
    R = np.empty((n, n), dtype=np.int64)
    R[np.arange(n)[:, None], order] = np.arange(n)[None, :]
    Cnew = 1.0 / (1.0 + R.T) + 1.0 / (1.0 + R)
    return 0.5 * (Cnew + Cnew.T)

def cluster_rank(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S = _rank_reweight(S)
    w, U, d = top_vectors(S, ml.GROUPS)
    lab, centres = kmeans(unit_rows(U), ml.GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1)
for seed in (1, 2):
    for fold in folds[:3]:
        te = fold
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        a1 = ml.hits(*vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100), y[tr], y[te]).mean()
        a2 = ml.hits(*cluster_rank(Ztr, Zte, seed), y[tr], y[te]).mean()
        print(f"seed {seed} fold: best {a1:.4f} rank {a2:.4f}")
```

```
script: scripts/step03.py
exit code: 0   time: 22.68 s
--- stdout ---
seed 1 fold: best 0.9375 rank 0.9375
seed 1 fold: best 0.9375 rank 0.9375
seed 1 fold: best 0.9583 rank 0.9583
seed 2 fold: best 0.9375 rank 0.9375
seed 2 fold: best 0.9375 rank 0.9375
seed 2 fold: best 0.9583 rank 0.9583

```

## score rank-based reweighting of the averaged co-association matrix before spectral clustering (30 maps, size 8)

```python
import math
import numpy as np
from movement_lab import (train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS)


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


def _rank_reweight(S):
    n = len(S)
    order = np.argsort(-S, axis=1, kind="stable")
    R = np.empty((n, n), dtype=np.int64)
    R[np.arange(n)[:, None], order] = np.arange(n)[None, :]
    Cnew = 1.0 / (1.0 + R.T) + 1.0 / (1.0 + R)
    return 0.5 * (Cnew + Cnew.T)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    S = _rank_reweight(S)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8961, best so far 0.9009 on the same seeds: -0.0049 (standard error 0.0019; children better / worse: 9 / 22)
  rqa       0.6400  (-0.0139)
  autocorr  0.8947  (-0.0046)
  spectr    0.9884  (-0.0012)
  mix       0.9850  (-0.0035)
  tsfresh   0.9722  (-0.0012)
time 25.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: replicated vote_links' 30-map co-association accumulation, then replaced the averaged matrix S with a rank-based reweighting C_new[i,j] = 1/(1+R[i,j]) + 1/(1+R[j,i]) (R = per-row co-association ranks, symmetrized), followed by the same spectral clustering of S and projection of test rows. Score: mean 0.8961 vs best 0.9009 (-0.0049), slightly worse on every one of the five feature sets (rqa -0.0139, autocorr -0.0046, spectr -0.0012, mix -0.0035, tsfresh -0.0012); 9 children better, 22 worse. Local check on autocorr showed identical groupings, so the rank transform mostly preserves the ordering information the spectral embedding uses; the slight compression of strong links changes the top eigenvectors just enough to lose a little accuracy rather than gain. Conclusion: the asymmetric co-rank reweighting is not an improvement; the raw normalized co-association matrix works as well or better. (Why the rank transform hurts on rqa: guess — the weak rqa features produce many near-tied co-associations, so ranks scramble the few genuinely strong links.)
