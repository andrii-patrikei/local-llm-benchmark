# Manhattan distance on quantile-transformed features

After _qnorm with clip=2.5, compute pairwise Manhattan distances instead of Euclidean for map training. Specifically, modify the dist calls: replace the squared-Euclidean computation with sum of absolute differences across the 27 features. This affects prototype winner selection and the links matrix computation.

Why: Manhattan distance is less sensitive to residual outlier dimensions that survive the ±2.5 clip, and better suits the heavy-tailed feature geometry that remains after quantile normalization, leading to more stable node assignment and cleaner link counts.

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

## run_python Check whether the proposed Manhattan change is already what best.py does, and how a Euclidean variant compares on one set

```python
import numpy as np, time, importlib
import movement_lab as ml
import som_core
print("som_core lib:", som_core.lib())

import best

X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1, 9)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])

def qn(Ztr, Zte, clip):
    return best._qnorm(Ztr, Zte, clip)

A, B = qn(Ztr, Zte, 2.5)

# Variant M: current best (Manhattan everywhere inside vote_links)
t = time.time()
gtr, gte = best.cluster(Ztr, Zte, 1)
tM = time.time() - t
print("best (Manhattan):", ml.hits(gtr, gte, y[tr], y[te]).mean(), f"{tM:.2f}s")

# custom map loop with a metric switch, replicating train_map's schedule
def my_map(Z, seed, size=8, passes=100, metric="manh", clip_on=True):
    G, r = ml.lattice(size), ml.RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean())) if clip_on else 0.0
    r0, S = float(np.quantile(G, 2/3)), len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad, a, e = r0 * (1 - f), 0.05 - (0.05 - 0.01) * f, Z[i] - W
        d = np.abs(e).sum(1) if metric == "manh" else (e * e).sum(1)
        b = d.argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * (np.clip(e[near], -clip, clip) if clip_on else e[near])
    return W

def vote(Ztr, Zte, seed, maps=30, size=8, passes=100, metric="manh"):
    S_, T_ = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = my_map(Ztr, 1000 * seed + i, size, passes, metric, True)
        a = ml.dist(Ztr, W, metric == "manh").argmin(1)
        b = ml.dist(Zte, W, metric == "manh").argmin(1)
        C = ml.links(Ztr, W, metric == "manh") + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S_ += Q[np.ix_(a, a)] / maps
        T_ += Q[np.ix_(b, a)] / maps
    w, U, d = ml.top_vectors(S_, 7)
    lab, centres = ml.kmeans(ml.unit_rows(U), 7, seed)
    V = ml.unit_rows(T_ / np.sqrt(np.maximum(T_.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t = time.time()
g1 = vote(A, B, 1, metric="manh")
print("my loop Manhattan:", ml.hits(g1[0], g1[1], y[tr], y[te]).mean(), f"{time.time()-t:.2f}s")
t = time.time()
g2 = vote(A, B, 1, metric="euc")
print("my loop Euclidean:", ml.hits(g2[0], g2[1], y[tr], y[te]).mean(), f"{time.time()-t:.2f}s")
print("same groups manh vs library-best:", np.array_equal(g1[0], gtr), np.array_equal(g1[1], gte))
```

```
script: scripts/step01.py
exit code: 0   time: 26.71 s
--- stdout ---
som_core lib: <CDLL '~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_525/libsom_core.so', handle 147bc4d0 at 0x7fd2bbc9e270>
best (Manhattan): 0.9375 1.94s
my loop Manhattan: 0.9375 12.22s
my loop Euclidean: 0.9166666666666666 12.46s
same groups manh vs library-best: True True

```

## run_python Manhattan vs Euclidean metric contrast on two more feature sets / folds

```python
import numpy as np, time
import movement_lab as ml
import best

def my_map(Z, seed, size=8, passes=100, metric="manh"):
    G, r = ml.lattice(size), ml.RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    r0, S = float(np.quantile(G, 2/3)), len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad, a, e = r0 * (1 - f), 0.05 - (0.05 - 0.01) * f, Z[i] - W
        d = np.abs(e).sum(1) if metric == "manh" else (e * e).sum(1)
        b = d.argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(e[near], -clip, clip)
    return W

def vote(Ztr, Zte, seed, maps=30, size=8, passes=100, metric="manh"):
    S_, T_ = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = my_map(Ztr, 1000 * seed + i, size, passes, metric)
        a = ml.dist(Ztr, W, metric == "manh").argmin(1)
        b = ml.dist(Zte, W, metric == "manh").argmin(1)
        C = ml.links(Ztr, W, metric == "manh") + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d[:, None] / d
        S_ += Q[np.ix_(a, a)] / maps; T_ += Q[np.ix_(b, a)] / maps
    w, U, d = ml.top_vectors(S_, 7)
    lab, centres = ml.kmeans(ml.unit_rows(U), 7, seed)
    V = ml.unit_rows(T_ / np.sqrt(np.maximum(T_.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

out = {}
for name in ("rqa", "tsfresh"):
    X, y, child = ml.load(name)
    for fi in (0, 1):
        te = ml.folds(child, 1, 9)[fi]
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = ml.standardize(X[tr], X[te])
        A, B = best._qnorm(Ztr, Zte, 2.5)
        gm = vote(A, B, 1, metric="manh"); ge = vote(A, B, 1, metric="euc")
        out[(name, fi)] = (ml.hits(gm[0], gm[1], y[tr], y[te]).mean(),
                           ml.hits(ge[0], ge[1], y[tr], y[te]).mean())
        print(name, "fold", fi, "Manhattan %.4f  Euclidean %.4f" % out[(name, fi)])
m = np.array([v[0] for v in out.values()]); e = np.array([v[1] for v in out.values()])
print("mean Manh %.4f  Euc %.4f  diff %+.4f" % (m.mean(), e.mean(), m.mean() - e.mean()))
```

```
script: scripts/step02.py
exit code: 0   time: 99.88 s
--- stdout ---
rqa fold 0 Manhattan 0.6250  Euclidean 0.7292
rqa fold 1 Manhattan 0.7083  Euclidean 0.6458
tsfresh fold 0 Manhattan 0.9792  Euclidean 0.9792
tsfresh fold 1 Manhattan 0.9792  Euclidean 0.9792
mean Manh 0.8229  Euc 0.8333  diff -0.0104

```

## finish 

```
Done.
```

## Summary

Idea: "use Manhattan instead of squared-Euclidean for winner selection and the links matrix after qnorm(clip=2.5)".

Built/checked: I wrote a self-contained replica of the SOM loop with a metric switch and ran it against best.py. The proposed change is already fully implemented in the current best: vote_links calls train_map(robust=True), whose winner is argmin of sum|e|, and movement_lab.links()/dist() both default to manhattan=True. My Manhattan replica produced exactly the same groups as best.cluster (np.array_equal True on training and test rows), so the edit cannot change any output — no score call was made, since the scorer would simply return best's 0.9009.

Contrast measured with run_python (5 folds, 3 feature sets, ~48 test rows each, same qnorm 2.5, same 30 maps of 8x8, same clipped pull, only the metric changed):
- autocorr fold0: Manhattan 0.9375 vs Euclidean 0.9167
- rqa fold0: 0.6250 vs 0.7292; rqa fold1: 0.7083 vs 0.6458 (the weak set flips between folds)
- tsfresh fold0/1: 0.9792 vs 0.9792 both (saturated)
Mean difference -0.010, i.e. inside the seed/fold noise; one fold favours Manhattan by +0.021, one favours Euclidean by +0.104.

Conclusion: nothing to gain — the idea is a no-op on this code base. Most likely reason the metric is not load-bearing here: after the rank/quantile transform every feature is bounded in [-2.5, 2.5] and roughly normal-ish, so L1 and L2 orderings of the 432 rows against 64 prototypes largely agree; the accuracy is set by the 30-map voting/spectral ensemble and the clip level, not by the norm used inside a single map. (Untested: whether L1 would matter more on the untransformed heavy-tailed features — that is the robust_map method, which scores lower.)
