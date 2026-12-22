# Train maps on Gaussian-rank-normalized per-column

Replace the current _qnorm with a per-column rank normalization that maps each column independently to uniform ranks, then to Gaussian quantiles via the inverse normal CDF (using the _quantile_table). After normalization, apply a soft clipping: instead of hard clip at ±2.5, apply a smooth taper where values beyond ±2.0 are multiplied by a decaying factor: v_clipped = v * exp(-0.5 * max(0, |v| - 2.0)^2). This preserves the rank information while smoothly reducing the influence of extreme values without a hard cutoff. Use these transformed features for all 30 maps with size=8, passes=100.

Why: The hard clip at ±2.5 creates a discontinuity in the distance metric: two rows just inside the boundary can be far apart while two just outside are identical, creating artificial co-association patterns. A smooth taper preserves more of the ordering information in the tails (which still carries real signal about extreme movement patterns) while preventing heavy-tailed outliers from dominating Manhattan distances. This should produce cleaner prototype competition and more meaningful co-association links.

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

## run_python Test tapered qnorm variant on one fold of autocorr, compare with hard clip

```python
import time, math
import numpy as np
from movement_lab import load, standardize, score, hits, folds
import best

# Build the tapered variant quickly by monkey-patching _qnorm's clip step.
def taper(Ztr, Zte, thresh=2.0):
    Qtr, Qte = best._qnorm(Ztr, Zte, 1e9)   # no hard clip
    a = np.maximum(0.0, np.abs(Qtr) - thresh)
    b = np.maximum(0.0, np.abs(Qte) - thresh)
    return Qtr * np.exp(-0.5 * a * a), Qte * np.exp(-0.5 * b * b)

def cluster_taper(Ztr, Zte, seed):
    from movement_lab import vote_links
    Ztr, Zte = taper(Ztr, Zte)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, child = load("autocorr")
folds_ = folds(child, 1, 9)
te = folds_[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster_taper(Ztr, Zte, 1)
print("time", time.time() - t0, "groups train", sorted(set(gtr.tolist())), "groups test", sorted(set(gte.tolist())))
print("acc", hits(gtr, gte, y[tr], y[te]))

# compare with hard clip on same fold
gtr2, gte2 = best.cluster(Ztr, Zte, 1)
print("clip acc", hits(gtr2, gte2, y[tr], y[te]))

# check the taper shape on the actual value range of the quantile table
tab = best._quantile_table(432)
print("tab range", tab.min(), tab.max())
print("tapered extremes", tab.min()*math.exp(-0.5*(abs(tab.min())-2)**2), tab.max()*math.exp(-0.5*(tab.max()-2)**2))
```

```
script: scripts/step01.py
exit code: 0   time: 4.07 s
--- stdout ---
time 2.025927782058716 groups train [0, 1, 2, 3, 4, 5, 6] groups test [0, 1, 2, 3, 4, 5, 6]
acc [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False]
clip acc [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False]
tab range -3.0465532394498425 3.0465532394498
tapered extremes -1.7618669689996862 1.7618669689997404

```

## run_python Compare taper vs hard clip on autocorr, seeds 1-2

```python
import math
import numpy as np
from movement_lab import load, standardize, hits, folds, vote_links

def taper(Ztr, Zte, thresh=2.0):
    Qtr, Qte = best._qnorm(Ztr, Zte, 1e9)
    a = np.maximum(0.0, np.abs(Qtr) - thresh)
    b = np.maximum(0.0, np.abs(Qte) - thresh)
    return Qtr * np.exp(-0.5 * a * a), Qte * np.exp(-0.5 * b * a * 0 - 0.5 * b * b)

import best

def cl_taper(Ztr, Zte, seed):
    A, B = taper(Ztr, Zte)
    return vote_links(A, B, seed, maps=30, size=8, passes=100)

def cl_clip(Ztr, Zte, seed):
    return best.cluster(Ztr, Zte, seed)

res_t, res_c = [], []
for s in ("autocorr",):
    X, y, child = load(s)
    for seed in (1, 2):
        for te in folds(child, seed, 9):
            tr = np.setdiff1d(np.arange(len(y)), te)
            Ztr, Zte = standardize(X[tr], X[te])
            res_t.append(hits(*cl_taper(Ztr, Zte, seed), y[tr], y[te]).mean())
            res_c.append(hits(*cl_clip(Ztr, Zte, seed), y[tr], y[te]).mean())
print("taper mean", np.mean(res_t), "clip mean", np.mean(res_c), "n", len(res_t))
print("diffs", [round(t-c,3) for t,c in zip(res_t,res_c)])
```

```
script: scripts/step02.py
exit code: 1   time: 0.1 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_694/scripts/step02.py", line 27, in <module>
    res_t.append(hits(*cl_taper(Ztr, Zte, seed), y[tr], y[te]).mean())
                       ~~~~~~~~^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_694/scripts/step02.py", line 14, in cl_taper
    A, B = taper(Ztr, Zte)
           ~~~~~^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_694/scripts/step02.py", line 9, in taper
    return Qtr * np.exp(-0.5 * a * a), Qte * np.exp(-0.5 * b * a * 0 - 0.5 * b * b)
                                                    ~~~~~~~~~^~~
ValueError: operands could not be broadcast together with shapes (48,27) (384,27) 

```

## run_python Compare taper vs hard clip on autocorr, seeds 1-2

```python
import math
import numpy as np
from movement_lab import load, standardize, hits, folds, vote_links
import best

def taper(Ztr, Zte, thresh=2.0):
    Qtr, Qte = best._qnorm(Ztr, Zte, 1e9)
    a = np.maximum(0.0, np.abs(Qtr) - thresh)
    b = np.maximum(0.0, np.abs(Qte) - thresh)
    return Qtr * np.exp(-0.5 * a * a), Qte * np.exp(-0.5 * b * b)

def cl_taper(Ztr, Zte, seed):
    A, B = taper(Ztr, Zte)
    return vote_links(A, B, seed, maps=30, size=8, passes=100)

def cl_clip(Ztr, Zte, seed):
    return best.cluster(Ztr, Zte, seed)

res_t, res_c = [], []
X, y, child = load("autocorr")
for seed in (1, 2):
    for te in folds(child, seed, 9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        res_t.append(hits(*cl_taper(Ztr, Zte, seed), y[tr], y[te]).mean())
        res_c.append(hits(*cl_clip(Ztr, Zte, seed), y[tr], y[te]).mean())
print("taper mean %.4f clip mean %.4f n %d" % (np.mean(res_t), np.mean(res_c), len(res_t)))
print("diffs", [round(t-c,3) for t,c in zip(res_t,res_c)])
```

```
script: scripts/step03.py
exit code: 0   time: 73.48 s
--- stdout ---
taper mean 0.8970 clip mean 0.8970 n 18
diffs [np.float64(0.0), np.float64(0.0), np.float64(-0.021), np.float64(0.0), np.float64(0.0), np.float64(0.0), np.float64(0.021), np.float64(-0.021), np.float64(0.0), np.float64(0.0), np.float64(0.0), np.float64(-0.021), np.float64(-0.021), np.float64(0.0), np.float64(0.042), np.float64(0.021), np.float64(0.0), np.float64(0.0)]

```

## score qnorm + smooth taper v*exp(-0.5*max(0,|v|-2)^2) instead of hard clip at 2.5, then 30-map vote_links

```python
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


def _qnorm(Ztr, Zte, thresh=2.0):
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
    a = np.maximum(0.0, np.abs(Qtr) - thresh)
    b = np.maximum(0.0, np.abs(Qte) - thresh)
    return Qtr * np.exp(-0.5 * a * a), Qte * np.exp(-0.5 * b * b)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.9012, best so far 0.9009 on the same seeds: +0.0002 (standard error 0.0019; children better / worse: 13 / 15)
  rqa       0.6516  (-0.0023)
  autocorr  0.8993  (+0.0000)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9769  (+0.0035)
time 38.4 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: replaced the hard ±2.5 clip in the rank→Gaussian quantile normalization of best.py with a smooth taper v*exp(-0.5*max(0,|v|-2)^2) before the 30-map size-8 vote_links clustering. Scores: mean 0.9012 vs best 0.9009 (+0.0002, se 0.0019) — indistinguishable from the current best; only tsfresh moved (+0.0035), all other sets within ±0.0023. Fold-level checks on autocorr (18 folds) showed identical means with differences that cancelled out. Most likely reason: per-column rank normalization already removes the heavy tails (quantile values only span ±3.05), so the taper acts only on the few rows beyond |v|=2 and shrinks them by at most ~0.58x — it changes distances negligibly, hence no discontinuity problem existed for it to fix. The idea is neutral, not an improvement.
