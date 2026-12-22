# Feature selection by variance across maps

Before training the 30 maps, compute for each of the 27 features a discriminability score: for each feature column j, compute the median pairwise Manhattan distance within each of the 7 groups from a preliminary vote_links run, then take the ratio of between-group to within-group median distance. Keep only the top 15 features by this ratio. Re-run vote_links on these 15 features (same parameters: 30 maps, size=8, 100 passes, clip=2.5). Use the same qnorm for selection and final run.

Why: With 27 heavy-tailed features many may be noisy or redundant; selecting the top 15 most discriminative reduces noise in the map training and co-association matrix, letting the 64-node grid focus on informative dimensions. The preliminary run is cheap since it uses the same parameters.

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

## run_python time baseline and check selection computation

```python
import time, numpy as np
from movement_lab import load, standardize, folds, vote_links
import best

X, y, child = load("autocorr")
seed = 1
te = folds(child, seed, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])

t0 = time.time()
Qtr, Qte = best._qnorm(Ztr, Zte, 2.5)
print("qnorm time", round(time.time()-t0,2), Qtr.shape, Qte.shape)

t0 = time.time()
gtr, gte = best.cluster(Ztr, Zte, seed)
print("best.cluster time", round(time.time()-t0,2), "groups tr:", sorted(set(gtr)), "te:", sorted(set(gte)))

# selection cost check: within/between median distances per feature
from movement_lab import dist
D = np.abs(Qtr[:,None,:]-Qtr[None,:,:]).sum(2)  # 384x384
iu = np.triu_indices(len(Qtr),1)
dd = D[iu]
lab = gtr
# within pairs mask
same = lab[iu[0]]==lab[iu[1]]
within = dd[same]
between = dd[~same]
print("n within", len(within), "n between", len(between))
w = np.median(within); b = np.median(between)
print("median within", w, "median between", b, "ratio", b/w)

# per-feature version: median |diff| per feature within vs between
absd = np.abs(Qtr[:,None,:]-Qtr[None,:,:])
wf = np.median(absd[iu[0][same], iu[1][same]], axis=0)
bf = np.median(absd[iu[0][~same], iu[1][~same]], axis=0)
ratio = bf/np.maximum(wf,1e-9)
print("ratio sorted desc:", np.round(np.sort(ratio)[::-1],2))
print("top15 idx:", np.argsort(ratio)[::-1][:15])
```

```
script: scripts/step01.py
exit code: 0   time: 2.36 s
--- stdout ---
qnorm time 0.0 (384, 27) (48, 27)
best.cluster time 2.2 groups tr: [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)] te: [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)]
n within 11031 n between 62505
median within 16.777191407326995 median between 31.05040911415432 ratio 1.8507513182804765
ratio sorted desc: [2.85 2.8  2.78 2.76 2.76 2.73 2.65 2.64 2.64 2.51 2.47 2.45 2.43 2.4
 2.36 2.33 1.98 1.8  1.77 1.74 1.74 1.71 1.55 1.51 1.49 1.23 1.12]
top15 idx: [18 24 19 15  3  5  4 25  6 21  2 20  7  0 13]

```

## run_python smoke test the feature-selection version on autocorr seed 1

```python
import time, math
import numpy as np
from movement_lab import load, standardize, folds, vote_links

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

def _select(Qtr, lab, keep=15):
    n = len(Qtr)
    iu = np.triu_indices(n, 1)
    same = lab[iu[0]] == lab[iu[1]]
    A = np.abs(Qtr[:, None, :] - Qtr[None, :, :])
    if same.sum() < 10:
        return np.argsort(Qtr.std(0))[::-1][:keep]
    wf = np.median(A[iu[0][same], iu[1][same]], axis=0)
    bf = np.median(A[iu[0][~same], iu[1][~same]], axis=0)
    ratio = bf / np.maximum(wf, 1e-9)
    return np.argsort(ratio)[::-1][:keep]

def cluster_sel(Ztr, Zte, seed, keep=15):
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    lab, _ = vote_links(Qtr, Qte, seed, maps=30, size=8, passes=100)
    keep_idx = _select(Qtr, lab, keep)
    return vote_links(Qtr[:, keep_idx], Qte[:, keep_idx], seed, maps=30, size=8, passes=100)

X, y, child = load("autocorr")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster_sel(Ztr, Zte, 1)
print("time", round(time.time()-t0,2), "groups:", sorted(set(gtr)), sorted(set(gte)))
# local sanity (one fold, one seed - noisy, just a smoke test)
from movement_lab import name_groups, hits
name = np.append(name_groups(gtr, y[tr]), np.zeros(7,int))
print("smoke acc:", (name[gte]==y[te]).mean())
```

```
script: scripts/step02.py
exit code: 0   time: 3.19 s
--- stdout ---
time 3.1 groups: [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)] [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)]
smoke acc: 0.75

```

## run_python local A/B on two sets, 5 seeds

```python
import time
import numpy as np
from movement_lab import score
import best
exec(open("scripts/step02.py").read().split("X, y, child")[0])  # reuse qnorm/select/cluster_sel defs

t0=time.time()
b = score(best.cluster, sets=("autocorr","spectr"), seeds=range(5), jobs=4)
print("baseline", {k: round(v,4) for k,v in b.items()}, round(time.time()-t0,1),"s")
s = score(cluster_sel, sets=("autocorr","spectr"), seeds=range(5), jobs=4)
print("select15", {k: round(v,4) for k,v in s.items()}, round(time.time()-t0,1),"s")
```

```
script: scripts/step03.py
exit code: 0   time: 117.16 s
--- stdout ---
baseline {'autocorr': 0.8986, 'spectr': 0.987, 'mean': 0.9428} 45.8 s
select15 {'autocorr': 0.7782, 'spectr': 0.8565, 'mean': 0.8174} 117.1 s

```

## finish 

```
Done.
```

## Summary

Built the proposed method: qnorm (clip 2.5) both parts, a preliminary vote_links run (30 maps, size 8, 100 passes) to get 7 preliminary training groups, then per-feature ratio = median between-group / median within-group pairwise Manhattan distance (pooled over all pairs, computed on the qnorm data), keeping the top 15 features, then a final vote_links run on those 15 features with identical parameters. It ran cleanly (7 groups, ~3 s per call, deterministic). Local A/B with movement_lab.score on two sets (autocorr, spectr) and 5 seeds each, same seeds for both: baseline 0.9428 mean vs selection 0.8174 (autocorr 0.899→0.778, spectr 0.987→0.857) — a ~0.125 drop, far beyond the 0.005–0.012 seed noise, so no official score call was made. Most likely reason (guess): the preliminary grouping is noisy, so the ratio ranks features by agreement with a noisy partition rather than true discriminability; cutting to 15 features discards real signal the co-association matrix uses, and the second run compounds the preliminary errors. The idea does not improve on the current best.
