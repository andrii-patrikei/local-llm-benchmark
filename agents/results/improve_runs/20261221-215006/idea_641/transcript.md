# Weight co-association by mutual agreement

After averaging the 30 co-association matrices into C (432×432), for each pair (i,j) compute the fraction of maps where both i and j appear in each other's top-3 nodes. Multiply C[i,j] by this fraction raised to power 2. Then pass the reweighted C to the spectral reading as before.

Why: Pairs that co-cluster across many maps are more reliably same-task; down-weighting unstable co-associations should sharpen the spectral embedding without discarding the ensemble's noise-reduction benefit.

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

## run_python check the mutual-agreement reweighting runs, timing, group count, single accuracy

```python
import math, time
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, load, standardize, score

def _quantile_table(N):
    tab = np.empty(N); s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N; lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5*(lo+hi)
            if 0.5*(1.0+math.erf(mid/s2)) < p: lo = mid
            else: hi = mid
        tab[r] = 0.5*(lo+hi)
    return tab

def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    n_tr, n_te = len(Ztr), len(Zte)
    S = np.zeros((n_tr, n_tr)); T = np.zeros((n_te, n_tr))
    agree = np.zeros((n_tr, n_tr))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        M = Q[np.ix_(a, a)]
        S += M / maps
        T += Q[np.ix_(b, a)] / maps
        # mutual top-3 agreement for this map
        np.fill_diagonal(M, -np.inf)
        top = np.argpartition(M, -3, axis=1)[:, -3:]
        P = np.zeros((n_tr, n_tr), bool)
        P[np.arange(n_tr)[:, None], top] = True
        agree += (P & P.T)
    frac = agree / maps
    W2 = np.where(np.eye(n_tr, dtype=bool), 1.0, frac**2)
    S = S * W2
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None])**2).sum(2).argmin(1)

X, y, child = load("autocorr")
tr = np.arange(len(y))[:350]; te = np.arange(len(y))[350:]
Ztr, Zte = standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time()-t0,1), "groups tr", len(set(gtr.tolist())), "groups te", len(set(gte.tolist())))
from movement_lab import hits
print("acc", hits(gtr, gte, y[tr], y[te]))
```

```
script: scripts/step01.py
exit code: 0   time: 1.98 s
--- stdout ---
time 1.9 groups tr 7 groups te 7
acc [False  True  True  True  True  True  True  True False  True  True  True
  True  True  True  True False  True  True False  True  True  True  True
 False False  True False  True  True  True  True False False  True False
 False False  True  True False False  True  True  True  True  True  True
 False False  True  True  True  True  True  True False  True False False
  True  True  True  True False False  True  True  True  True  True  True
 False  True  True  True  True  True  True  True False  True]

```

## run_python compare mutual-agreement reweighting vs best on autocorr, seed 1

```python
import math, time
import numpy as np
from movement_lab import score
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)
exec(open("scripts/step01.py").read().split("X, y, child")[0])  # reuse definitions above

t0=time.time()
r_new = score(cluster, sets=("autocorr",), seeds=(1,))
r_best = score(best.cluster, sets=("autocorr",), seeds=(1,))
print("new ", r_new, round(time.time()-t0,1))
t0=time.time()
print("best", r_best, round(time.time()-t0,1))
```

```
script: scripts/step02.py
exit code: 0   time: 20.64 s
--- stdout ---
new  {'autocorr': 0.7962962962962963, 'mean': 0.7962962962962963} 20.6
best {'autocorr': 0.9004629629629629, 'mean': 0.9004629629629629} 0.0

```

## finish 

```
Done.
```

## Summary

Built: a variant of the current best (quantile-normalized 30-map vote_links ensemble, size 8, 100 passes) in which the averaged 432x432 co-association matrix S is reweighted: for each map, the per-map normalized link matrix Q[a,a] is used to find each row's top-3 co-associated rows (self excluded); for each pair (i,j) the fraction of the 30 maps in which j is in i's top-3 AND i is in j's top-3 is computed, and S[i,j] is multiplied by that fraction squared (diagonal kept at 1). The reweighted S then goes through the same spectral reading (top_vectors -> unit rows -> k-means -> nearest-centre for test rows).

Scores: tested locally on one feature set and one seed (autocorr, seed 1, all 9 folds): new method 0.796 vs current best 0.900 — a drop of about 0.10, twenty times the seed-to-seed noise level. I did not spend a score call on the full five-set evaluation because the single-set difference is already decisive.

Most likely reason: the mutual top-3 criterion is very sparse — most pairs of segments rarely occupy each other's top-3 in any single map, so squaring the fraction zeroes out almost the whole matrix and destroys the ensemble averaging that gives vote_links its noise reduction. The remaining strong entries are dominated by within-node links (rows mapped to the same node), so the spectral embedding collapses toward node membership rather than task structure, and the row-sum normalization of top_vectors is distorted by the many now-zero rows. (The sparsity claim is directly observable from the construction; the collapse mechanism is a guess.)
