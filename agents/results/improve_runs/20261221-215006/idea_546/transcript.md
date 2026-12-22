# Weighted map voting by link density

After training each of the 30 maps, compute the fraction of training rows that have a nonzero second-best node (i.e., rows where the best and second-best nodes differ). This measures how much the map actually discriminates between neighboring regions. Weight each map's co-association matrix contribution to the final averaged C by this fraction raised to power 2, then normalize weights to sum to 1. Maps where most rows land unambiguously on one node (low discrimination) get less weight.

Why: Some maps may converge to prototypes that cluster most rows onto few nodes, producing nearly trivial link matrices with little information. Downweighting these maps while keeping the informative ones sharp could improve the consensus C without changing the ensemble size or grid.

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

## run_python Check whether the proposed link-density measure varies across maps

```python
import numpy as np, time, math
from movement_lab import load, standardize, folds, train_map, dist, GROUPS

X, y, child = load("autocorr")
folds_ = folds(child, 1, k=9)
te = folds_[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

# qnorm clip as in best.py
def qnorm(Ztr, Zte, clip=2.5):
    N, d = Ztr.shape
    Qtr = np.zeros_like(Ztr); Qte = np.zeros_like(Zte)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = (ranks + 0.5) / N
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = (pos + 0.5) / N
    # map normal scores approximately via erf inverse
    from scipy_free import ndtri  # will fail; do manually below
    return Qtr, Qte

# simpler: just check raw standardized data (clip via erf inverse using numpy only)
from numpy.polynomial import polynomial as P
def ndtri(p):
    # Acklam approximation, good enough
    a=[-3.969683028665376e+01,2.209460984245337e+02,-2.759285104469687e+02,1.383577518670810e+02,-3.066479806614716e+01,2.506628277459239e+00]
    b=[-5.447163602121098e+01,1.615858368580409e+02,-1.556977031316673e+02,6.680131188771972e+01,-1.328068155288572e+01]
    c=[-7.784894002455602e-03,-3.223964580411365e-01,-2.400758604273723e-02,-2.549732539343734e+00,4.374664141464968e+00,2.938163982698783e+00]
    d=[7.784695709041462e-03,3.224671290700398e-01,2.445134137142996e+00,3.754408661907416e+00]
    plow,phigh=0.02425,1-0.02425
    out=np.empty_like(p)
    lo=p<plow; hi=p>phigh; mid=~(lo|hi)
    q=np.sqrt(-2*np.log(p[lo]))
    out[lo]=(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q=np.sqrt(-2*np.log(1-p[hi]))
    out[hi]=-(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q=p[mid]-0.5; r=q*q
    out[mid]=(((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q/(((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
    return out

tab = ndtri((np.arange(Ztr.shape[0])+0.5)/Ztr.shape[0])
Qtr = np.empty_like(Ztr); Qte = np.empty_like(Zte)
for j in range(Ztr.shape[1]):
    col = Ztr[:, j]; order = np.argsort(col, kind="stable")
    ranks = np.empty(Ztr.shape[0], np.int64); ranks[order] = np.arange(Ztr.shape[0])
    Qtr[:, j] = tab[ranks]
    pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, Ztr.shape[0]-1)
    Qte[:, j] = tab[pos]
Ztr = np.clip(Qtr, -2.5, 2.5); Zte = np.clip(Qte, -2.5, 2.5)

t0 = time.time()
fracs = []
for i in range(10):
    W = train_map(Ztr, 1000*1+i, 8, passes=100)
    d = dist(Ztr, W)
    two = np.argsort(d, axis=1)[:, :2]
    frac = np.mean(two[:,0] != two[:,1])
    used = len(np.unique(d.argmin(1)))
    # also: fraction of rows where best and 2nd best differ AND links nonzero between them (always true)
    fracs.append(frac)
    print(f"map {i}: frac(best!=2nd)={frac:.4f}, nodes used={used}/64")
print("time for 10 maps:", time.time()-t0)
print("spread of fracs:", max(fracs)-min(fracs))

```

```
script: scripts/step01.py
exit code: 0   time: 0.75 s
--- stdout ---
map 0: frac(best!=2nd)=1.0000, nodes used=62/64
map 1: frac(best!=2nd)=1.0000, nodes used=63/64
map 2: frac(best!=2nd)=1.0000, nodes used=64/64
map 3: frac(best!=2nd)=1.0000, nodes used=63/64
map 4: frac(best!=2nd)=1.0000, nodes used=64/64
map 5: frac(best!=2nd)=1.0000, nodes used=64/64
map 6: frac(best!=2nd)=1.0000, nodes used=62/64
map 7: frac(best!=2nd)=1.0000, nodes used=64/64
map 8: frac(best!=2nd)=1.0000, nodes used=64/64
map 9: frac(best!=2nd)=1.0000, nodes used=64/64
time for 10 maps: 0.6559021472930908
spread of fracs: 0.0

```

## run_python Check if any map has duplicate prototypes (zero second-best distance) that would make the measure vary

```python
import numpy as np, time
from movement_lab import load, standardize, folds, train_map, dist

for setname in ("autocorr", "tsfresh"):
    X, y, child = load(setname)
    folds_ = folds(child, 1, k=9)
    te = folds_[0]; tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, _ = standardize(X[tr], X[te])
    Ztr = np.clip(Ztr, -2.5, 2.5)  # crude stand-in for qnorm clip
    fr = []
    for i in range(6):
        W = train_map(Ztr, 1000+i, 8, passes=100)
        d = dist(Ztr, W)
        two = np.argsort(d, axis=1)[:, :2]
        frac_zero = np.mean(d[np.arange(len(Ztr)), two[:,1]] == 0)
        # also: fraction of rows where 2nd-best node differs in VALUE from best (not index)
        fr.append(frac_zero)
    print(setname, "frac rows with zero 2nd-best distance per map:", np.round(fr, 4))

```

```
script: scripts/step02.py
exit code: 0   time: 0.8 s
--- stdout ---
autocorr frac rows with zero 2nd-best distance per map: [0. 0. 0. 0. 0. 0.]
tsfresh frac rows with zero 2nd-best distance per map: [0. 0. 0. 0. 0. 0.]

```

## run_python Build the literal weighted-vote method and check it against vote_links

```python
import math, numpy as np, time
from movement_lab import load, standardize, folds, train_map, dist, links, top_vectors, unit_rows, kmeans, vote_links, GROUPS, hits

# ---- the literal idea, built on top of vote_links' machinery ----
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

def weighted_vote(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ws, fracs = [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        two = np.argsort(dist(Ztr, W), axis=1)[:, :2]
        Ws.append(W); fracs.append(np.mean(two[:, 0] != two[:, 1]))
    w = np.array(fracs) ** 2
    w = w / w.sum()
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i, W in enumerate(Ws):
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d[:, None] / d
        S += w[i] * Q[np.ix_(a, a)]; T += w[i] * Q[np.ix_(b, a)]
    wv, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / wv)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1), w

X, y, child = load("autocorr")
f = folds(child, 1, k=9); te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr0, Zte0 = standardize(X[tr], X[te])
Ztr, Zte = _qnorm(Ztr0, Zte0, 2.5)

t0 = time.time()
lab_w, gte_w, w = weighted_vote(Ztr, Zte, 1)
t1 = time.time()
lab_b, gte_b = vote_links(Ztr, Zte, 1, maps=30, size=8, passes=100)
t2 = time.time()
print("weights: min=%.6f max=%.6f spread=%.2e" % (w.min(), w.max(), w.max()-w.min()))
print("train labels identical:", np.array_equal(lab_w, lab_b))
print("test labels identical:", np.array_equal(gte_w, gte_b))
print("train-group accuracy weighted vs baseline:",
      hits(lab_w, gte_w, y[tr], y[te]).mean(), hits(lab_b, gte_b, y[tr], y[te]).mean())
print("times: weighted %.2fs, vote_links %.2fs" % (t1-t0, t2-t1))

```

```
script: scripts/step03.py
exit code: 0   time: 4.21 s
--- stdout ---
weights: min=0.033333 max=0.033333 spread=0.00e+00
train labels identical: True
test labels identical: True
train-group accuracy weighted vs baseline: 0.9375 0.9375
times: weighted 2.14s, vote_links 1.97s

```

## score Weighted 30-map vote: weights = (fraction of rows with distinct best/second-best nodes)^2, normalized

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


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
    maps, size, passes = 30, 8, 100
    Ws, fracs = [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        two = np.argsort(dist(Ztr, W), axis=1)[:, :2]
        Ws.append(W)
        fracs.append(float(np.mean(two[:, 0] != two[:, 1])))   # link density: rows with distinct best/2nd-best
    w = np.array(fracs) ** 2
    w = w / w.sum()
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i, W in enumerate(Ws):
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += w[i] * Q[np.ix_(a, a)]
        T += w[i] * Q[np.ix_(b, a)]
    wv, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / wv)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.9009, best so far 0.9009 on the same seeds: +0.0000 (standard error 0.0000; children better / worse: 0 / 0)
  rqa       0.6539  (+0.0000)
  autocorr  0.8993  (+0.0000)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 30.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the literal idea: 30 robust maps (size 8, 100 passes) on qnorm-clipped features; each map weighted by (fraction of training rows whose best and second-best nodes differ)^2, normalized, then co-association matrices S/T accumulated with these weights before spectral clustering.

Score: mean 0.9009, identical to the current best on all five feature sets (+0.0000 everywhere, 0/0 children better/worse). Local check confirmed the weights are all exactly 1/30 (spread 0.0) and the returned labels are bit-identical to vote_links.

Reason the idea cannot work: the proposed measure is structurally degenerate. np.argsort always returns two distinct indices, so "best node ≠ second-best node" holds for 100% of rows of every map (verified on autocorr and tsfresh, and no map has duplicate prototypes giving a zero second-best distance). The fraction is identically 1.0, so the squared-and-normalized weights are uniform and the weighted vote reduces exactly to the unweighted vote_links. The measure does not capture what the idea intended ("maps that collapse onto few nodes"); a genuine discrimination measure (e.g., entropy of best-node usage, or number of used nodes) would be needed to downweight trivial maps — that would be a different idea, not a rescue of this one.
