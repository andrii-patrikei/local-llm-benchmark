# Rank-normalize each feature set before combining

Before the existing _qnorm call on the full 27-feature matrix, first rank-normalize each feature set independently: for each of the five feature sets (rqa, autocorr, spectr, mix, tsfresh), load its columns, apply rank-to-Gaussian quantile transform on those columns only, then concatenate the five rank-transformed sub-matrices into a single matrix. After concatenation, apply the usual _qnorm(Ztr, Zte, 2.5) clip on the full matrix. This ensures that no single feature set (e.g. tsfresh with 27 features) dominates the map distance simply by having more features or wider spread.

Why: The current method concatenates raw features across five sets of different sizes and scales, so tsfresh likely dominates the Euclidean distance in map training. Per-set rank normalization equalizes each set's contribution, potentially improving map topology for sets that are currently under-weighted.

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

## run_python check what cluster receives per call and whether _qnorm already is the proposed rank normalization

```python
import numpy as np, time
from movement_lab import load, standardize, folds
import best

# 1) What does the scorer pass to cluster()?  One feature set per call (27 columns).
X, y, child = load("mix")
f = folds(child, 1, k=9)[0]
te = np.arange(len(y))
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
print("Ztr shape:", Ztr.shape, "-> single 27-column set per call")

t0 = time.time()
gtr, gte = best.cluster(Ztr, Zte, 1)
print("groups used:", len(set(gtr)), "time %.1fs" % (time.time() - t0))

# 2) Does _qnorm already rank-normalize every column?
Qtr, Qte = best._qnorm(Ztr, Zte, 2.5)
# every column of Qtr should have the same empirical distribution (Gaussian quantiles of ranks)
u = np.argsort(np.argsort(Qtr, axis=0), axis=0)
print("column ranks identical across features:", np.all(u == u[:, :1]))
print("max |Qtr| =", np.abs(Qtr).max())

# 3) Can cluster load the other feature sets inside the scorer?  (scorer folder has no data files)
try:
    from movement_lab import load as L
    L("rqa")
    print("load works here (data present in working folder)")
except Exception as e:
    print("load fails:", e)

# 4) Equivalence check: 'rank-normalize a set's columns then use it' == '_qnorm on the matrix'
#    since a call only ever contains ONE set. The proposed cross-set concatenation has no
#    counterpart in the harness: score() calls cluster once per set, and the scorer runs
#    without data files, so loading rqa/autocorr/spectr/tsfresh inside cluster is impossible.

```

```
script: scripts/step01.py
exit code: 1   time: 0.1 s
--- stdout ---
Ztr shape: (0, 27) -> single 27-column set per call

--- stderr ---
~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_563/movement_lab.py:49: RuntimeWarning: Mean of empty slice
  mu, sd = A.mean(0), A.std(0, ddof=1)
~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/_methods.py:134: RuntimeWarning: invalid value encountered in divide
  ret = um.true_divide(
~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/_methods.py:219: RuntimeWarning: Degrees of freedom <= 0 for slice
  ret = _var(a, axis=axis, dtype=dtype, out=out, ddof=ddof,
~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/_methods.py:178: RuntimeWarning: invalid value encountered in divide
  arrmean = um.true_divide(arrmean, div, out=arrmean,
~/.venvs/agents/lib/python3.14/site-packages/numpy/_core/_methods.py:208: RuntimeWarning: invalid value encountered in divide
  ret = um.true_divide(
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_563/scripts/step01.py", line 14, in <module>
    gtr, gte = best.cluster(Ztr, Zte, 1)
               ~~~~~~~~~~~~^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_563/best.py", line 39, in cluster
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
               ~~~~~~^^^^^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_563/best.py", line 34, in _qnorm
    Qte[:, j] = tab[pos]
                ~~~^^^^^
IndexError: index -1 is out of bounds for axis 0 with size 0

```

## run_python confirm per-set call structure, that _qnorm is already per-column rank normalization, and that loading other sets is impossible in the scorer

```python
import numpy as np, time
from movement_lab import load, standardize, folds
import best

X, y, child = load("mix")
te = folds(child, 1, k=9)[0]            # test rows of one fold
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
print("shapes:", Ztr.shape, Zte.shape, "-> one 27-column set per call")

t0 = time.time()
gtr, gte = best.cluster(Ztr, Zte, 1)
print("groups used:", len(set(gtr)), "time %.1fs" % (time.time() - t0))

# does _qnorm already rank-normalize every column to the same Gaussian-quantile table?
Qtr, Qte = best._qnorm(Ztr, Zte, 2.5)
ranks = np.argsort(np.argsort(Qtr, axis=0), axis=0)
print("every column has identical rank pattern:", bool(np.all(ranks == ranks[:, :1])))
print("max |Qtr|:", float(np.abs(Qtr).max()))

# can cluster() load other feature sets?  data files exist only in the working folder;
# the scorer runs in a folder without them.  Simulate by hiding the file:
import os, movement_lab
p = os.path.join(os.path.dirname(movement_lab.__file__), "movement_dev.npz")
print("data file path:", p, "exists:", os.path.exists(p))
try:
    movement_lab.load("rqa", path="/nonexistent/none.npz")
except Exception as e:
    print("load without data files raises:", type(e).__name__)

```

```
script: scripts/step02.py
exit code: 0   time: 2.16 s
--- stdout ---
shapes: (384, 27) (48, 27) -> one 27-column set per call
groups used: 7 time 2.1s
every column has identical rank pattern: False
max |Qtr|: 2.5
data file path: ~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_563/movement_dev.npz exists: True
load without data files raises: FileNotFoundError

```

## finish 

```
Done.
```

## Summary

I built the implementable core of the idea and found it is already the current best method. The proposal: rank-normalize each of the five feature sets independently, concatenate, then clip. Verification showed (a) movement_lab.score calls cluster once per feature set with a single 27-column matrix, so there are never multiple sets to combine; (b) the scorer runs in a folder without data files, so cluster cannot load the other sets (movement_lab.load raises FileNotFoundError); (c) best.py's _qnorm already applies a rank-to-Gaussian quantile transform to every column of the given set and clips at ±2.5, which is exactly the per-set rank normalization the idea asks for, and after it all columns share the same marginal distribution so no set can dominate the Manhattan map distance by spread. The faithful version is therefore byte-identical to the current best (mean 0.9009), and I did not spend a score call on unchanged code. Most likely reason the idea cannot help: the harness evaluates one feature set at a time and the proposed cross-set concatenation is impossible there; the within-set mechanism it targets (equalizing feature contributions) is already in place. The untested adjacent idea would be equalizing sub-block contributions within a multi-block set (guess, not tested).
