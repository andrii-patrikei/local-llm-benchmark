# Reciprocal co-association for reading

After averaging the 30 maps' co-association matrices into C (432×432), replace each entry with its reciprocal similarity: C_new[i,j] = 1.0 / (1.0 + C[i,j] / median_nonzero(C)). This maps the co-association values into a bounded [0,1] range where strongly co-associated pairs get values near 0 (high similarity) and weakly or zero co-associated pairs get values near 1. Then negate C_new to get a similarity matrix S = -C_new, and feed S to top_vectors and k-means as usual. The median_nonzero is computed once from C's nonzero entries.

Why: The current linear co-association values are dominated by a few strong pairs; compressing them via a reciprocal transform equalizes the influence of moderate and strong co-associations, potentially giving the spectral reading a more balanced graph structure.

## run_python list files and check best.py

```python
import os
print(os.listdir('.'))
print(open('best.py').read()[:2000] if os.path.exists('best.py') else 'no best.py')
```

```
script: scripts/step01.py
exit code: 0   time: 0.03 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']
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

## run_python test reciprocal co-association idea on autocorr seed 1 vs baseline

```python
import math, time
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, score, vote_links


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
    N, M = len(Ztr), len(Zte)
    S = np.zeros((N, N)); T = np.zeros((M, N))
    maps, size, passes = 30, 8, 100
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    nz = S[S > 0]
    med = float(np.median(nz)) if nz.size else 1.0
    Cnew = 1.0 / (1.0 + S / med)
    Ssim = -Cnew
    Tnew = -1.0 / (1.0 + T / med)
    w, U, d2 = top_vectors(Ssim, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    rs = np.maximum(Tnew.sum(1), 1e-12)
    V = unit_rows(Tnew / rs[:, None] / d2 @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def base(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)


t0 = time.time()
res_new = score(cluster, sets=("autocorr",), seeds=(1,))
t1 = time.time()
res_base = score(base, sets=("autocorr",), seeds=(1,))
print("time new %.1fs base %.1fs" % (t1 - t0, time.time() - t1))
print("new  :", {k: round(v, 4) for k, v in res_new.items()})
print("base :", {k: round(v, 4) for k, v in res_base.items()})
```

```
script: scripts/step02.py
exit code: 0   time: 20.1 s
--- stdout ---
time new 9.9s base 10.1s
new  : {'autocorr': 0.8958, 'mean': 0.8958}
base : {'autocorr': 0.9005, 'mean': 0.9005}

```

## score reciprocal co-association transform: C_new=1/(1+C/median_nonzero), negate, feed to top_vectors/kmeans

```python
import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows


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
    N, M = len(Ztr), len(Zte)
    S = np.zeros((N, N))
    T = np.zeros((M, N))
    maps, size, passes = 30, 8, 100
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    nz = S[S > 0]
    med = float(np.median(nz)) if nz.size else 1.0
    Cnew = 1.0 / (1.0 + S / med)
    Ssim = -Cnew
    Tnew = -1.0 / (1.0 + T / med)
    w, U, d2 = top_vectors(Ssim, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    rs = np.maximum(Tnew.sum(1), 1e-12)
    V = unit_rows(Tnew / rs[:, None] / d2 @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8838, best so far 0.9009 on the same seeds: -0.0171 (standard error 0.0033; children better / worse: 8 / 32)
  rqa       0.6377  (-0.0162)
  autocorr  0.8970  (-0.0023)
  spectr    0.9433  (-0.0463)
  mix       0.9803  (-0.0081)
  tsfresh   0.9606  (-0.0127)
time 27.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the reciprocal co-association reading: after averaging 30 robust maps' co-association into C (row-level Q averaged), applied C_new = 1/(1 + C/median_nonzero(C)), negated it to S = -C_new, and fed S (plus the same transform on the test-row matrix T) to top_vectors and k-means exactly as in vote_links.

Scores: mean 0.8838 vs current best 0.9009 on the same seeds (−0.0171, se 0.0033; worse on 32/40 children). Worse on every set: rqa −0.0162, autocorr −0.0023, spectr −0.0463, mix −0.0081, tsfresh −0.0127. Clearly worse, so I did not rescue it.

Most likely reason: the negation makes every entry of S negative, so top_vectors' row-sum normalization clamps all row sums to 1e-12 and the "leading" eigenvectors of -C_new are the SMALLEST eigenvectors of C_new. For a distance-like co-association matrix those are dominated by block-contrast/noise directions rather than the cluster-indicator structure the linear co-association gives, and the test-row projection divides by eigenvalues near zero, amplifying noise. The reciprocal compression also flattens the strong co-associations that dominate the true groups, so the spectral reading loses the block structure. (guess: the exact mix of contrast vs noise eigenvectors was not inspected directly.)
