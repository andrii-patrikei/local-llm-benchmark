# Sharpen C with rank-based binarization

After averaging the 30 co-association matrices into C (432x432), replace each entry C[i,j] with 1 if C[i,j] is above the median of all nonzero entries in C, and 0 otherwise. Then symmetrize: C[i,j] = (C[i,j] + C[j,i]) / 2. Pass this binarized C into the existing spectral reading (top_vectors then k-means). Keep everything else (30 maps, size 8, 100 passes, quantile-normalize with clip 2.5) unchanged.

Why: The co-association matrix values span a wide range due to varying node density; a hard threshold at the median amplifies the clearest co-association signals and suppresses weak noisy links, making the spectral embedding more binary-cluster-like and potentially easier for top_vectors to extract clean eigenvectors.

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

## run_python list module contents

```python
import movement_lab as ml
print(ml.SETS)
print([n for n in dir(ml) if not n.startswith('_')])
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
('rqa', 'autocorr', 'spectr', 'mix', 'tsfresh')
['GROUPS', 'HERE', 'METHODS', 'RRandom', 'SETS', 'TASKS', 'classical_map', 'dist', 'folds', 'hits', 'kmeans', 'kmeans_7', 'lattice', 'links', 'load', 'multiprocessing', 'name_groups', 'np', 'os', 'pam', 'read_links', 'read_prototypes', 'robust_links', 'robust_map', 'score', 'som_core', 'spectral_7', 'standardize', 'top_vectors', 'train_map', 'unit_rows', 'vote_links']

```

## run_python run binarized vote_links on one set/seed, check timing

```python
import time
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS, load, standardize, score

def _binarize(S):
    nz = S[S > 0]
    med = np.median(nz)
    B = (S > med).astype(float)
    return 0.5 * (B + B.T)

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    # quantile normalize like best.py
    import math
    from best import _qnorm
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, T = len(Ztr), len(Zte)
    S = np.zeros((N, N)); Tm = np.zeros((T, N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        Tm += Q[np.ix_(b, a)] / maps
    Sb = _binarize(S)
    w, U, d = top_vectors(Sb, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(Tm / np.sqrt(np.maximum(Tm.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

X, y, child = load("autocorr")
folds = np.where(np.arange(len(y)) % 8 == 0)[0]  # rough split for timing test
tr = np.setdiff1d(np.arange(len(y)), folds); te = folds
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", time.time() - t0, "groups", len(set(gtr)) , len(set(gte)))
```

```
script: scripts/step02.py
exit code: 0   time: 2.07 s
--- stdout ---
time 1.9870014190673828 groups 7 4

```

## run_python compare binarized vs baseline on autocorr seed 1

```python
import numpy as np
from movement_lab import score, load, standardize
from best import cluster as base_cluster

# reuse cluster from step02 by re-defining quickly
import math
from best import _qnorm
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS

def _binarize(S):
    med = np.median(S[S > 0])
    B = (S > med).astype(float)
    return 0.5 * (B + B.T)

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, T = len(Ztr), len(Zte)
    S = np.zeros((N, N)); Tm = np.zeros((T, N))
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        Tm += Q[np.ix_(b, a)] / 30
    w, U, d = top_vectors(_binarize(S), GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(Tm / np.sqrt(np.maximum(Tm.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

print("binarized:", score(cluster, sets=("autocorr",), seeds=(1,)))
print("baseline :", score(base_cluster, sets=("autocorr",), seeds=(1,)))
```

```
script: scripts/step03.py
exit code: 0   time: 19.9 s
--- stdout ---
binarized: {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481}
baseline : {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629}

```

## score binarize averaged co-association C at median of nonzero entries, symmetrize, then same spectral reading

```python
import math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS
from best import _qnorm


def _binarize(S):
    med = np.median(S[S > 0])
    B = (S > med).astype(float)
    return 0.5 * (B + B.T)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, T = len(Ztr), len(Zte)
    S = np.zeros((N, N))
    Tm = np.zeros((T, N))
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        Tm += Q[np.ix_(b, a)] / 30
    w, U, d = top_vectors(_binarize(S), GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(Tm / np.sqrt(np.maximum(Tm.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
It failed after 0.2 s:
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/judge/judge_457/runner.py", line 23, in <module>
    work(int(sys.argv[1]), int(sys.argv[2]))
    ~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/judge/judge_457/runner.py", line 6, in work
    from cluster import cluster
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/judge/judge_457/cluster.py", line 4, in <module>
    from best import _qnorm
ModuleNotFoundError: No module named 'best'
Score calls left: 2.
```

## score binarized co-association at median of nonzero entries; quantile code inlined (no best import)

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


def _binarize(S):
    med = np.median(S[S > 0])
    B = (S > med).astype(float)
    return 0.5 * (B + B.T)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, T = len(Ztr), len(Zte)
    S = np.zeros((N, N))
    Tm = np.zeros((T, N))
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        Tm += Q[np.ix_(b, a)] / 30
    w, U, d = top_vectors(_binarize(S), GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(Tm / np.sqrt(np.maximum(Tm.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8991, best so far 0.9009 on the same seeds: -0.0019 (standard error 0.0013; children better / worse: 6 / 11)
  rqa       0.6539  (+0.0000)
  autocorr  0.8900  (-0.0093)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9734  (+0.0000)
time 27.6 s. Score calls left: 1.
```

## finish 

```
Done.
```

## Summary

Built: the 30-map co-association average (quantile-normalized features, size 8, 100 passes) binarized at the median of its nonzero entries, symmetrized, then the unchanged spectral reading (top_vectors + k-means, test rows projected into the same space). Score: mean 0.8991 vs best 0.9009 (-0.0019, SE 0.0013; 6 children better, 11 worse). autocorr lost ~0.009; rqa, spectr, mix, tsfresh were unchanged, i.e. the hard median threshold mostly only perturbed the autocorr embedding. Likely reason: the co-association values are already dominated by a few strong links, and the row-sum normalization before top_vectors already downweights dense nodes; a hard 0/1 cut throws away graded similarity information (cluster-size and confidence) that the eigenvectors use, so the spectral embedding gets no cleaner — it just loses signal. The idea is neutral-to-slightly-worse; not adopted.
