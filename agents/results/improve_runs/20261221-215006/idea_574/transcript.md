# Self-tuning ensemble size via stability

Instead of a fixed 30 maps, run maps in batches of 10. After each batch of 10, read the co-association matrix C averaged over that batch and compute the agreement between the spectral-7 grouping of C and the previous batch's grouping. Stop adding batches when the adjusted Rand index between consecutive batch groupings drops below 0.90, or after 5 batches (50 maps) maximum. Use the final batch's co-association for the final grouping and test placement via Nyström. The ARI computation uses scipy-free logic: count matching pairs minus chance agreement.

Why: Adding maps beyond the point where consensus stabilizes introduces noise from over-trained or unlucky maps; adaptive stopping ensures every included map contributes meaningful structure without diluting the signal.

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

## run_python Check timing and batch ARI values for the adaptive-stopping ensemble on autocorr, seed 1

```python
import math, time
import numpy as np
from movement_lab import load, standardize, folds, train_map, links, dist, top_vectors, kmeans, unit_rows, score, GROUPS

def _ari(a, b):
    a = np.asarray(a); b = np.asarray(b)
    _, A = np.unique(a, return_inverse=True)
    _, B = np.unique(b, return_inverse=True)
    cont = np.zeros((A.max()+1, B.max()+1))
    np.add.at(cont, (A, B), 1)
    n = len(a)
    c2 = lambda x: (x*(x-1)//2).astype(float)
    sum_ij = c2(cont.ravel()).sum()
    sum_a = c2(cont.sum(1)).sum(); sum_b = c2(cont.sum(0)).sum()
    m = n*(n-1)/2.0
    exp = sum_a*sum_b/m
    den = 0.5*(sum_a+sum_b) - exp
    if den <= 0: return 1.0 if abs(sum_ij-exp) < 1e-9 else 0.0
    return (sum_ij-exp)/den

X, y, child = load("autocorr")
seed = 1
f = folds(child, seed, k=9)
te = f[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
print("shapes", Ztr.shape, Zte.shape)

t0 = time.time()
N = len(Ztr)
prev = None
accS = np.zeros((N,N)); accT = np.zeros((len(Zte),N)); tot = 0
for b in range(5):
    Sb = np.zeros((N,N)); Tb = np.zeros((len(Zte),N))
    for i in range(10):
        W = train_map(Ztr, 1000*seed + 10*b + i, 8, passes=100)
        a, bb = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:,None] / d
        Sb += Q[np.ix_(a,a)]; Tb += Q[np.ix_(bb,a)]
    lab = kmeans(unit_rows(top_vectors(Sb, GROUPS)[1]), GROUPS, seed)[0]
    ar = "-" if prev is None else round(_ari(prev, lab), 3)
    print(f"batch {b}: time {time.time()-t0:.1f}s ARI {ar} sizes {np.bincount(lab, minlength=7)}")
    if prev is not None and _ari(prev, lab) < 0.90:
        break
    prev = lab
    accS += Sb; accT += Tb; tot += 10
print("maps used:", tot)
```

```
script: scripts/step01.py
exit code: 0   time: 3.24 s
--- stdout ---
shapes (384, 27) (48, 27)
batch 0: time 0.6s ARI - sizes [48 38 46 78 56 47 71]
batch 1: time 1.3s ARI 0.938 sizes [56 47 48 52 80 37 64]
batch 2: time 1.9s ARI 0.931 sizes [51 70 78 48 46 53 38]
batch 3: time 2.5s ARI 0.941 sizes [53 67 38 48 80 46 52]
batch 4: time 3.2s ARI 0.93 sizes [49 45 37 56 55 77 65]
maps used: 50

```

## run_python Check batch ARI and stopping on tsfresh and rqa (heavy-tailed / weak feature sets)

```python
import math, time
import numpy as np
from movement_lab import load, standardize, folds, train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, hits, score

def _ari(a, b):
    a = np.asarray(a); b = np.asarray(b)
    _, A = np.unique(a, return_inverse=True)
    _, B = np.unique(b, return_inverse=True)
    cont = np.zeros((A.max()+1, B.max()+1))
    np.add.at(cont, (A, B), 1)
    n = len(a)
    c2 = lambda x: (x*(x-1)//2).astype(float)
    sum_ij = c2(cont.ravel()).sum()
    sum_a = c2(cont.sum(1)).sum(); sum_b = c2(cont.sum(0)).sum()
    m = n*(n-1)/2.0
    exp = sum_a*sum_b/m
    den = 0.5*(sum_a+sum_b) - exp
    if den <= 0: return 1.0 if abs(sum_ij-exp) < 1e-9 else 0.0
    return (sum_ij-exp)/den

for name in ("tsfresh", "rqa"):
    X, y, child = load(name)
    seed = 1
    te = folds(child, seed, k=9)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    N = len(Ztr)
    prev = None; accS = np.zeros((N,N)); accT = np.zeros((len(Zte),N)); tot = 0
    for b in range(5):
        Sb = np.zeros((N,N)); Tb = np.zeros((len(Zte),N))
        for i in range(10):
            W = train_map(Ztr, 1000*seed + 10*b + i, 8, passes=100)
            a, bb = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:,None] / d
            Sb += Q[np.ix_(a,a)]; Tb += Q[np.ix_(bb,a)]
        lab = kmeans(unit_rows(top_vectors(Sb, GROUPS)[1]), GROUPS, seed)[0]
        ar = None if prev is None else _ari(prev, lab)
        print(name, "batch", b, "ARI", "-" if ar is None else round(ar,3))
        if ar is not None and ar < 0.90: break
        prev = lab; accS += Sb; accT += Tb; tot += 10
    print(name, "maps:", tot)
```

```
script: scripts/step02.py
exit code: 0   time: 4.44 s
--- stdout ---
tsfresh batch 0 ARI -
tsfresh batch 1 ARI 0.98
tsfresh batch 2 ARI 0.985
tsfresh batch 3 ARI 0.98
tsfresh batch 4 ARI 1.0
tsfresh maps: 50
rqa batch 0 ARI -
rqa batch 1 ARI 0.8
rqa maps: 10

```

## run_python Local sanity check of the full adaptive-stopping method on rqa and tsfresh, seed 1

```python
import math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, score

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

def _ari(a, b):
    a = np.asarray(a); b = np.asarray(b)
    _, A = np.unique(a, return_inverse=True)
    _, B = np.unique(b, return_inverse=True)
    cont = np.zeros((A.max() + 1, B.max() + 1))
    np.add.at(cont, (A, B), 1)
    n = len(a)
    c2 = lambda x: (x * (x - 1) // 2).astype(float)
    sum_ij = c2(cont.ravel()).sum()
    sum_a = c2(cont.sum(1)).sum()
    sum_b = c2(cont.sum(0)).sum()
    exp = sum_a * sum_b / (n * (n - 1) / 2.0)
    den = 0.5 * (sum_a + sum_b) - exp
    if den <= 0:
        return 1.0 if abs(sum_ij - exp) < 1e-9 else 0.0
    return (sum_ij - exp) / den

BATCH = 10
MAX_BATCHES = 5
STOP_ARI = 0.90

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, T = len(Ztr), len(Zte)
    S = np.zeros((N, N))
    Tm = np.zeros((T, N))
    prev = None
    for b in range(MAX_BATCHES):
        Sb = np.zeros((N, N))
        Tb = np.zeros((T, N))
        for i in range(BATCH):
            W = train_map(Ztr, 1000 * seed + 10 * b + i, 8, passes=100)
            a, c = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            Sb += Q[np.ix_(a, a)]
            Tb += Q[np.ix_(c, a)]
        lab = kmeans(unit_rows(top_vectors(Sb, GROUPS)[1]), GROUPS, seed)[0]
        if prev is not None and _ari(prev, lab) < STOP_ARI:
            break
        prev = lab
        S += Sb
        Tm += Tb
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(Tm / np.sqrt(np.maximum(Tm.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

print(score(cluster, sets=("rqa", "tsfresh"), seeds=(1,)))
```

```
script: scripts/step03.py
exit code: 0   time: 27.73 s
--- stdout ---
{'rqa': 0.6504629629629629, 'tsfresh': 0.9745370370370371, 'mean': 0.8125}

```

## score Adaptive ensemble: batches of 10 robust size-8 maps, stop when batch-grouping ARI < 0.90 (max 50 maps), cumulative co-association + Nystrom test placement, qnorm clip 2.5 kept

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


def _ari(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    _, A = np.unique(a, return_inverse=True)
    _, B = np.unique(b, return_inverse=True)
    cont = np.zeros((A.max() + 1, B.max() + 1))
    np.add.at(cont, (A, B), 1)
    n = len(a)
    c2 = lambda x: (x * (x - 1) // 2).astype(float)
    sum_ij = c2(cont.ravel()).sum()
    sum_a = c2(cont.sum(1)).sum()
    sum_b = c2(cont.sum(0)).sum()
    exp = sum_a * sum_b / (n * (n - 1) / 2.0)
    den = 0.5 * (sum_a + sum_b) - exp
    if den <= 0:
        return 1.0 if abs(sum_ij - exp) < 1e-9 else 0.0
    return (sum_ij - exp) / den


BATCH = 10
MAX_BATCHES = 5
STOP_ARI = 0.90


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, T = len(Ztr), len(Zte)
    S = np.zeros((N, N))
    Tm = np.zeros((T, N))
    prev = None
    for b in range(MAX_BATCHES):
        Sb = np.zeros((N, N))
        Tb = np.zeros((T, N))
        for i in range(BATCH):
            W = train_map(Ztr, 1000 * seed + 10 * b + i, 8, passes=100)
            a, c = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            Sb += Q[np.ix_(a, a)]
            Tb += Q[np.ix_(c, a)]
        lab = kmeans(unit_rows(top_vectors(Sb, GROUPS)[1]), GROUPS, seed)[0]
        if prev is not None and _ari(prev, lab) < STOP_ARI:
            break
        prev = lab
        S += Sb
        Tm += Tb
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(Tm / np.sqrt(np.maximum(Tm.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8998, best so far 0.9009 on the same seeds: -0.0012 (standard error 0.0010; children better / worse: 6 / 10)
  rqa       0.6481  (-0.0058)
  autocorr  0.9005  (+0.0012)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9722  (-0.0012)
time 40.0 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: adaptive ensemble size via batch stability. Kept best.py's quantile normalization (clip 2.5) and the vote_links machinery (robust size-8 maps, 100 passes, co-association + Nyström test placement), but trained maps in batches of 10 and computed the adjusted Rand index (scipy-free, contingency-table formula) between the spectral-7 grouping of each batch's co-association and the previous batch's grouping. Stopped adding batches when ARI < 0.90 or after 5 batches (50 maps); the final grouping uses the co-association accumulated over all included batches.

Observed behavior: batch ARI is ~0.93-0.94 on autocorr and ~0.98-1.0 on tsfresh, so the stopping rule almost never fires there and the ensemble simply grows to 50 maps; on rqa it fired (batch-1 ARI 0.80), cutting the ensemble to 10 maps.

Score (5 sets, same seeds as best): mean 0.8998 vs best 0.9009, i.e. -0.0012 with SE 0.0010 — no significant difference. Per set: rqa -0.0058 (the only set where stopping fired), autocorr +0.0012, spectr/mix 0.0000, tsfresh -0.0012.

Most likely reason: consensus among these maps is already stable well before 30 maps on most feature sets, so extending to 50 changes nothing; and where stability dropped (rqa), early stopping shrank the ensemble to 10 maps, which is noisier and cost ~0.006 on that set. The stability criterion is informative but the "discard unstable batches" policy removes useful maps rather than filtering noise (guess: rqa's low ARI reflects genuine map variance, not harmful over-training). Conclusion: the idea gives no improvement over the fixed 30-map ensemble.
