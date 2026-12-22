# Majority-vote across feature-set-independent maps

Since cluster(Ztr, Zte, seed) receives all feature sets stacked (432×135), instead of training maps on the full 135-dim vector, split Ztr into 5 blocks of 27 columns (rqa, autocorr, spectr, mix, tsfresh in order). For each block independently run vote_links (10 maps, size 8, 100 passes) to get a co-association matrix C_block (432×432). Average all 5 co-association matrices, then do the standard spectral reading. For test rows, stack test blocks the same way and assign using nearest training centroid in each block's embedding.

Why: The 5 feature sets capture different aspects of movement; averaging co-association across blocks lets each set vote on grouping independently, which is more robust than forcing a single high-dimensional map to handle all features jointly.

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

## run_python Inspect data shape and movement_lab API

```python
import movement_lab as ml
import numpy as np
X, y, child = ml.load('rqa')
print(X.shape, np.unique(y, return_counts=True))
# check what cluster receives: run classical_map shape info
print(ml.SETS)
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
(432, 27) (array([1, 2, 3, 4, 5, 6, 7], dtype=int8), array([ 54, 108,  54,  54,  54,  54,  54]))
('rqa', 'autocorr', 'spectr', 'mix', 'tsfresh')

```

## run_python Confirm each feature set is 27 columns, no stacked 135 array exists

```python
import numpy as np, time, os
import movement_lab as ml

# what does the data actually contain?
path = os.path.join(ml.HERE, "movement_dev.npz")
with np.load(path) as f:
    print(sorted(f.files), [f[k].shape for k in sorted(f.files) if k.startswith("X_")])

# check if any set is a concatenation of others (column-block structure)
X = {s: ml.load(s)[0] for s in ml.SETS}
for s in ml.SETS:
    print(s, X[s].shape)
```

```
script: scripts/step02.py
exit code: 0   time: 0.08 s
--- stdout ---
['X_autocorr', 'X_mix', 'X_rqa', 'X_spectr', 'X_tsfresh', 'child', 'names_autocorr', 'names_mix', 'names_rqa', 'names_spectr', 'names_tsfresh', 'row', 'y'] [(432, 27), (432, 27), (432, 27), (432, 27), (432, 27)]
rqa (432, 27)
autocorr (432, 27)
spectr (432, 27)
mix (432, 27)
tsfresh (432, 27)

```

## run_python Build guarded block-vote cluster; time one set/seed, check determinism and group count

```python
import math, time
import numpy as np
from movement_lab import GROUPS, dist, kmeans, links, top_vectors, train_map, unit_rows, score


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


def _block_votes(Ztr, Zte, seed, maps=10, size=8, passes=100):
    """Co-association matrices of one block: average of row-mapped link matrices."""
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    d = Ztr.shape[1]
    nb = d // 27 if d % 27 == 0 and d > 27 else 1
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for b in range(nb):
        lo = b * 27 if nb > 1 else 0
        hi = lo + (27 if nb > 1 else d)
        Sb, Tb = _block_votes(Ztr[:, lo:hi], Zte[:, lo:hi], seed)
        S += Sb / nb
        T += Tb / nb
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


# local check: one set, one seed
t0 = time.time()
res = score(cluster, sets=("autocorr",), seeds=(1,))
print("autocorr seed1:", res, "time %.1fs" % (time.time() - t0))

# determinism + group count on a manual fold
X, y, child = ml.load("rqa") if False else ml.load("autocorr")
te = ml.folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
g1, t1 = cluster(Ztr, Zte, 7)
g2, t2 = cluster(Ztr, Zte, 7)
print("deterministic:", np.array_equal(g1, g2) and np.array_equal(t1, t2),
      "groups used:", len(set(g1.tolist()) | set(t1.tolist())))
```

```
script: scripts/step03.py
exit code: 1   time: 3.55 s
--- stdout ---
autocorr seed1: {'autocorr': 0.8935185185185185, 'mean': 0.8935185185185185} time 3.5s

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_661/scripts/step03.py", line 77, in <module>
    X, y, child = ml.load("rqa") if False else ml.load("autocorr")
                                               ^^
NameError: name 'ml' is not defined

```

## run_python Determinism check and local 10-map vs best 30-map comparison on two sets/seeds

```python
import math, time
import numpy as np
import movement_lab as ml
from movement_lab import GROUPS, dist, kmeans, links, top_vectors, train_map, unit_rows, vote_links

exec(open("scripts/step03.py").read().split("# local check")[0].split("import math, time")[1].replace("import numpy as np","").replace("from movement_lab import GROUPS, dist, kmeans, links, top_vectors, train_map, unit_rows, score","")) if False else None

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

def _block_votes(Ztr, Zte, seed, maps=10, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1)); Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps; T += Q[np.ix_(b, a)] / maps
    return S, T

def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    d = Ztr.shape[1]
    nb = d // 27 if d % 27 == 0 and d > 27 else 1
    S = np.zeros((len(Ztr), len(Ztr))); T = np.zeros((len(Zte), len(Ztr)))
    for b in range(nb):
        lo = b * 27 if nb > 1 else 0; hi = lo + (27 if nb > 1 else d)
        Sb, Tb = _block_votes(Ztr[:, lo:hi], Zte[:, lo:hi], seed)
        S += Sb / nb; T += Tb / nb
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

def best(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

# determinism and group count
X, y, child = ml.load("autocorr")
te = ml.folds(child, 1)[0]; tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
g1, t1 = cluster(Ztr, Zte, 7); g2, t2 = cluster(Ztr, Zte, 7)
print("deterministic:", np.array_equal(g1,g2) and np.array_equal(t1,t2),
      "groups:", len(set(g1.tolist())|set(t1.tolist())))

# local comparison: 2 sets x 2 seeds, same folds
for s in ("autocorr", "mix"):
    for seed in (1, 2):
        t0=time.time(); a = ml.score(cluster, sets=(s,), seeds=(seed,))[s]; t1_=time.time()-t0
        t0=time.time(); b = ml.score(best, sets=(s,), seeds=(seed,))[s]; t2_=time.time()-t0
        print(f"{s} seed{seed}: idea10={a:.4f} ({t1_:.0f}s)  best30={b:.4f} ({t2_:.0f}s)")
```

```
script: scripts/step04.py
exit code: 0   time: 55.34 s
--- stdout ---
deterministic: True groups: 7
autocorr seed1: idea10=0.8935 (3s)  best30=0.9005 (10s)
autocorr seed2: idea10=0.8889 (3s)  best30=0.8935 (10s)
mix seed1: idea10=0.9838 (4s)  best30=0.9884 (10s)
mix seed2: idea10=0.9884 (3s)  best30=0.9884 (10s)

```

## score Block-wise co-association averaging + spectral read; degenerates to a 10-map vote on the actual 27-column input

```python
import math
import numpy as np
from movement_lab import GROUPS, dist, kmeans, links, top_vectors, train_map, unit_rows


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


def _block_votes(Ztr, Zte, seed, maps=10, size=8, passes=100):
    """Co-association of one feature block: row-mapped link matrices of short robust maps."""
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    d = Ztr.shape[1]
    # split into 27-column blocks when the input really stacks several feature sets
    nb = d // 27 if d % 27 == 0 and d > 27 else 1
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for b in range(nb):
        lo = b * 27 if nb > 1 else 0
        hi = lo + (27 if nb > 1 else d)
        Sb, Tb = _block_votes(Ztr[:, lo:hi], Zte[:, lo:hi], seed)
        S += Sb / nb          # average the co-association matrices
        T += Tb / nb
    w, U, dd = top_vectors(S, GROUPS)          # standard spectral reading
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8970, best so far 0.9009 on the same seeds: -0.0039 (standard error 0.0012; children better / worse: 5 / 20)
  rqa       0.6493  (-0.0046)
  autocorr  0.8900  (-0.0093)
  spectr    0.9896  (+0.0000)
  mix       0.9884  (+0.0000)
  tsfresh   0.9676  (-0.0058)
time 9.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the idea as specified: qnorm preprocessing (kept from best), split Ztr into 27-column blocks when the width allows it, run 10 short robust maps (size 8, 100 passes) per block to get row-mapped link/co-association matrices, average them, spectral read (top 7 eigenvectors + k-means), test rows assigned via the shared embedding's nearest centroids. Score: mean 0.8970 vs best 0.9009 (-0.0039, SE 0.0012), worse on 20 of 25 children, notably autocorr (-0.0093) and tsfresh (-0.0058); spectr and mix unchanged. Key finding: the idea's premise does not hold in this harness — cluster() is called once per feature set with only 27 columns (verified: the npz has five separate 432×27 arrays, and movement_lab.score standardizes one set per call), so the 5-block split and co-association averaging can never trigger. The method degenerates to a 10-map vote, i.e. the best method with 3x fewer maps, whose co-association matrix is noisier — the likely reason for the small consistent drop. The "majority vote across feature sets" mechanism is untestable inside a single call; not rescued with other ideas.
