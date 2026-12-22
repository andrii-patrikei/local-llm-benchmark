# Weight features by silhouette-based stability

After clipping to ±3, run spectral_7 on the clipped Ztr to get a reference 7-group labeling. For each of the 27 feature columns, compute the mean Manhattan distance within each group and between groups; weight the column by the ratio (mean between-group distance) / (mean within-group distance), then normalize weights to sum to 27. Multiply each column of Ztr and Zte by its weight. Run vote_links on the weighted arrays with the same parameters (maps=30, size=8, passes=100).

Why: Not all 27 features carry equal task-discriminating signal. Upweighting features that separate the spectral clusters and downweighting those that don't should sharpen the map's winner assignments and the resulting link structure, improving the co-association quality.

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

## run_python Test weighted vote_links on mix, seed 1

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, spectral_7, vote_links, score, hits

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    lab_tr, _ = spectral_7(Ztr, Zte, seed)          # reference 7-group labeling
    n = len(Ztr)
    D = np.abs(Ztr[:, None, :] - Ztr[None, :]).sum(2) if False else None
    # per-column mean within/between Manhattan distances
    within_sum = 0.0
    total_sum = 0.0
    # compute per column to avoid memory blowup
    w = np.zeros(Ztr.shape[1])
    total_pairs = n * (n - 1) / 2
    within_pairs = 0
    for g in np.unique(lab_tr):
        idx = np.where(lab_tr == g)[0]
        within_pairs += len(idx) * (len(idx) - 1) / 2
    for j in range(Ztr.shape[1]):
        col = Ztr[:, j]
        M = np.abs(col[:, None] - col[None, :])
        total_sum_j = M.sum() / 2
        wsum = 0.0
        for g in np.unique(lab_tr):
            idx = np.where(lab_tr == g)[0]
            wsum += M[np.ix_(idx, idx)].sum() / 2
        between_sum = total_sum_j - wsum
        between_pairs = total_pairs - within_pairs
        within_mean = wsum / within_pairs if within_pairs > 0 else 1e-9
        between_mean = between_sum / between_pairs if between_pairs > 0 else 1e-9
        w[j] = between_mean / max(within_mean, 1e-9)
    weights = w * len(w) / w.sum()
    Zw_tr, Zw_te = Ztr * weights, Zte * weights
    return vote_links(Zw_tr, Zw_te, seed, maps=30, size=8, passes=100)

X, y, child = load("mix")
te = folds(child, 1, k=9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time() - t0, "groups", len(set(gtr) | set(gte)))
print("acc", hits(gtr, gte, y[tr], y[te]))
```

```
script: scripts/step01.py
exit code: 0   time: 1.8 s
--- stdout ---
time 1.7141752243041992 groups 7
acc [ True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True  True]

```

## run_python Compare weighted vs best locally on autocorr and spectr, seed 1

```python
import numpy as np
from movement_lab import load, standardize, folds, spectral_7, vote_links, score, hits

def weighted_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    lab_tr, _ = spectral_7(Ztr, Zte, seed)
    n = len(Ztr)
    total_pairs = n * (n - 1) / 2
    within_pairs = 0
    for g in np.unique(lab_tr):
        idx = np.where(lab_tr == g)[0]
        within_pairs += len(idx) * (len(idx) - 1) / 2
    groups = np.unique(lab_tr)
    idxs = [np.where(lab_tr == g)[0] for g in groups]
    w = np.zeros(Ztr.shape[1])
    for j in range(Ztr.shape[1]):
        col = Ztr[:, j]
        M = np.abs(col[:, None] - col[None, :])
        total = M.sum() / 2
        wsum = sum(M[np.ix_(ix, ix)].sum() / 2 for ix in idxs)
        between_mean = (total - wsum) / (total_pairs - within_pairs)
        within_mean = wsum / within_pairs if within_pairs > 0 else 1e-9
        w[j] = between_mean / max(within_mean, 1e-9)
    weights = w * len(w) / w.sum()
    return vote_links(Ztr * weights, Zte * weights, seed, maps=30, size=8, passes=100)

def best_cluster(Ztr, Zte, seed):
    from movement_lab import vote_links as vl
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vl(Ztr, Zte, seed, maps=30, size=8, passes=100)

for s in ("autocorr", "spectr"):
    r1 = score(weighted_cluster, sets=(s,), seeds=(1,))
    r2 = score(best_cluster, sets=(s,), seeds=(1,))
    print(s, "weighted", round(r1[s], 4), "best", round(r2[s], 4))
```

```
script: scripts/step02.py
exit code: 0   time: 36.12 s
--- stdout ---
autocorr weighted 0.8935 best 0.8981
spectr weighted 0.9792 best 0.9838

```

## run_python Compare weighted vs best on rqa and tsfresh, seed 1

```python
import numpy as np
from movement_lab import load, standardize, folds, spectral_7, vote_links, score, hits

def weighted_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    lab_tr, _ = spectral_7(Ztr, Zte, seed)
    n = len(Ztr)
    total_pairs = n * (n - 1) / 2
    groups = np.unique(lab_tr)
    idxs = [np.where(lab_tr == g)[0] for g in groups]
    within_pairs = sum(len(ix) * (len(ix) - 1) / 2 for ix in idxs)
    w = np.zeros(Ztr.shape[1])
    for j in range(Ztr.shape[1]):
        col = Ztr[:, j]
        M = np.abs(col[:, None] - col[None, :])
        total = M.sum() / 2
        wsum = sum(M[np.ix_(ix, ix)].sum() / 2 for ix in idxs)
        between_mean = (total - wsum) / (total_pairs - within_pairs)
        within_mean = wsum / within_pairs if within_pairs > 0 else 1e-9
        w[j] = between_mean / max(within_mean, 1e-9)
    weights = w * len(w) / w.sum()
    return vote_links(Ztr * weights, Zte * weights, seed, maps=30, size=8, passes=100)

def best_cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

for s in ("rqa", "tsfresh"):
    r1 = score(weighted_cluster, sets=(s,), seeds=(1,))
    r2 = score(best_cluster, sets=(s,), seeds=(1,))
    print(s, "weighted", round(r1[s], 4), "best", round(r2[s], 4))
```

```
script: scripts/step03.py
exit code: 0   time: 34.79 s
--- stdout ---
rqa weighted 0.6296 best 0.6319
tsfresh weighted 0.9653 best 0.9699

```

## score Silhouette-style between/within column weights on clipped data, then vote_links(30 maps, size 8, 100 passes)

```python
import numpy as np
from movement_lab import vote_links, spectral_7


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    lab_tr, _ = spectral_7(Ztr, Zte, seed)
    n = len(Ztr)
    total_pairs = n * (n - 1) / 2
    idxs = [np.where(lab_tr == g)[0] for g in np.unique(lab_tr)]
    within_pairs = sum(len(ix) * (len(ix) - 1) / 2 for ix in idxs)
    w = np.zeros(Ztr.shape[1])
    for j in range(Ztr.shape[1]):
        col = Ztr[:, j]
        M = np.abs(col[:, None] - col[None, :])
        total = M.sum() / 2
        wsum = sum(M[np.ix_(ix, ix)].sum() / 2 for ix in idxs)
        between_mean = (total - wsum) / (total_pairs - within_pairs)
        within_mean = wsum / within_pairs if within_pairs > 0 else 1e-9
        w[j] = between_mean / max(within_mean, 1e-9)
    weights = w * len(w) / w.sum()
    return vote_links(Ztr * weights, Zte * weights, seed, maps=30, size=8, passes=100)
```

```
mean 0.8898, best so far 0.8944 on the same seeds: -0.0046 (standard error 0.0021; children better / worse: 14 / 25)
  rqa       0.6296  (-0.0081)
  autocorr  0.8993  (-0.0069)
  spectr    0.9815  (+0.0000)
  mix       0.9699  (-0.0081)
  tsfresh   0.9688  (+0.0000)
time 22.0 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: clip Ztr/Zte to ±3, run spectral_7 for a reference 7-group labeling, weight each of the 27 columns by (mean between-group Manhattan distance)/(mean within-group Manhattan distance) normalized to sum to 27, multiply both arrays by these weights, then vote_links(maps=30, size=8, passes=100) — everything else identical to best.py.

Scores (fixed scorer, same seeds): mean 0.8898 vs best 0.8944, difference -0.0046 (se 0.0021); children better 14 / worse 25. Local checks on four sets at seed 1 also showed small consistent deficits (rqa -0.008, autocorr -0.005, spectr 0, tsfresh -0.005). Verdict: worse than the unweighted best; not worth keeping.

Most likely reason: the between/within ratio is a noisy, heavy-tailed statistic estimated from one spectral clustering whose own partitions are imperfect; multiplying columns by it amplifies the few columns with extreme ratios (often the heaviest-tailed ones) and distorts the Manhattan distances the robust map relies on, whereas vote_links already averages 30 maps whose geometry effectively handles feature relevance. Which specific columns get amplified vs. harmed was not tested — guess.
