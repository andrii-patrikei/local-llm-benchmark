# Ensemble co-association with Jaccard normalization

After the 30 maps produce their individual co-association matrices, normalize each before averaging. For map m, let L_m be the raw binary co-association (1 if rows i,j share a node in that map, 0 otherwise). Compute Jaccard similarity: for each pair (i,j), J_m(i,j) = L_m(i,j) / (row_sum_L_m(i) + row_sum_L_m(j) - L_m(i,j)). Average J_m over all 30 maps to get C. Then feed C into the existing spectral reading (top_vectors + kmeans) and keep the current test placement.

Why: Raw co-association is dominated by rows that frequently win central nodes, inflating their similarity to everyone. Jaccard normalization penalizes pairs that co-occur simply because one or both rows are in dense regions, sharpening the between-task boundaries in the averaged matrix.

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
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python run Jaccard ensemble on autocorr, seed 1; check it runs, timing, groups

```python
import time
import numpy as np
from movement_lab import train_map, dist, top_vectors, unit_rows, kmeans, score

GROUPS = 7

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        L = (a[:, None] == a[None, :]).astype(float)
        rs = L.sum(1)
        S += L / (rs[:, None] + rs[None, :] - L) / maps
        Lt = (b[:, None] == a[None, :]).astype(float)
        rts, rrs = Lt.sum(1), Lt.sum(0)
        T += Lt / (rts[:, None] + rrs[None, :] - Lt) / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
res = score(cluster, sets=("autocorr",), seeds=(1,))
print(res, "time %.1f s" % (time.time() - t0))

```

```
script: scripts/step01.py
exit code: 0   time: 9.18 s
--- stdout ---
{'autocorr': 0.8495370370370371, 'mean': 0.8495370370370371} time 9.1 s

--- stderr ---
~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_460/scripts/step01.py:22: RuntimeWarning: invalid value encountered in divide
  T += Lt / (rts[:, None] + rrs[None, :] - Lt) / maps
~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_460/scripts/step01.py:22: RuntimeWarning: invalid value encountered in divide
  T += Lt / (rts[:, None] + rrs[None, :] - Lt) / maps

```

## run_python compare Jaccard ensemble (guarded) vs current best on autocorr seed 1

```python
import time
import numpy as np
from movement_lab import train_map, dist, top_vectors, unit_rows, kmeans, score, vote_links

GROUPS = 7

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        L = (a[:, None] == a[None, :]).astype(float)
        rs = L.sum(1)
        S += L / (rs[:, None] + rs[None, :] - L) / maps
        Lt = (b[:, None] == a[None, :]).astype(float)
        rts, rrs = Lt.sum(1), Lt.sum(0)
        den = np.maximum(rts[:, None] + rrs[None, :] - Lt, 1e-12)
        T += Lt / den / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def best(Ztr, Zte, seed):
    return vote_links(np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3), seed, maps=30, size=8, passes=100)

t0 = time.time()
print("jaccard:", score(cluster, sets=("autocorr",), seeds=(1,)))
print("best   :", score(best, sets=("autocorr",), seeds=(1,)))
print("time %.1f s" % (time.time() - t0))

```

```
script: scripts/step02.py
exit code: 0   time: 18.61 s
--- stdout ---
jaccard: {'autocorr': 0.8958333333333334, 'mean': 0.8958333333333334}
best   : {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481}
time 18.5 s

```

## score 30 binary same-node co-association matrices, Jaccard-normalized per map, averaged; spectral reading + vote_links-style test projection

```python
import numpy as np
from movement_lab import train_map, dist, top_vectors, unit_rows, kmeans

GROUPS = 7


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        L = (a[:, None] == a[None, :]).astype(float)
        rs = L.sum(1)
        S += L / (rs[:, None] + rs[None, :] - L) / maps
        Lt = (b[:, None] == a[None, :]).astype(float)
        rts, rrs = Lt.sum(1), Lt.sum(0)
        den = np.maximum(rts[:, None] + rrs[None, :] - Lt, 1e-12)
        T += Lt / den / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8787, best so far 0.8944 on the same seeds: -0.0157 (standard error 0.0034; children better / worse: 12 / 37)
  rqa       0.6458  (+0.0081)
  autocorr  0.8889  (-0.0174)
  spectr    0.9803  (-0.0012)
  mix       0.9653  (-0.0127)
  tsfresh   0.9132  (-0.0556)
time 23.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the ensemble co-association with Jaccard normalization: 30 short robust maps (size 8, 100 passes) each produce a binary same-node co-association matrix L over the training segments; each is Jaccard-normalized (L / (row_sum_i + row_sum_j - L)), averaged into C; C is read by top_vectors + k-means into 7 groups, and test rows are placed by projecting a Jaccard test-train matrix into the same spectral space (mirroring vote_links' placement). Result: mean accuracy 0.8787 vs. the current best 0.8944 on the same seeds (-0.0157, SE 0.0034; worse on 37/49 children), losing most on tsfresh (-0.056) and autocorr (-0.017), slightly gaining only on rqa (+0.008). It was clearly worse, so I did not rescue it.

Most likely reason: the Jaccard step throws away the information that makes vote_links work — its co-association counts second-best-node links and boosts the diagonal (2*bincount), whereas the binary same-node matrix is a coarse 0/1 block structure, and the Jaccard denominator then shrinks pairs inside large (dense) nodes, which are exactly the well-populated task regions; the penalty blurs rather than sharpens the between-task boundaries. A second likely (untested) factor: the test-train Jaccard matrix has different row-sum scaling than the links-based Q of the original method, so the spectral projection of test rows is less consistent with the training embedding. (guess)
