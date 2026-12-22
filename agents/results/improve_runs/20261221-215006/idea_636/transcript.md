# Gaussian kernel on quantile-normalized features

After _qnorm, compute the 432×432 pairwise Manhattan distance matrix D on quantile-normalized features. Build a Gaussian kernel S = exp(-D² / (2σ²)) where σ is the median of all off-diagonal distances in D. Pass S (not co-association) to top_vectors(S, 7), unit_rows, then kmeans_7. Assign test rows by placing them into the spectral embedding via the same kernel (compute their distances to all training rows and weight by the kernel).

Why: The co-association from 30 maps is a discrete, sparse binary signal. A smooth Gaussian kernel on the full distance matrix preserves more neighborhood structure and may produce cleaner eigenvectors for spectral clustering, especially when the 30-map co-association has already saturated.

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

## run_python Test the Gaussian-kernel spectral idea on one set/seed

```python
import time
import numpy as np
import math
from movement_lab import score, top_vectors, unit_rows, kmeans, GROUPS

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
    D = np.abs(Ztr[:, None, :] - Ztr[None]).sum(2)
    sigma = float(np.median(D[np.triu_indices(len(D), 1)]))
    S = np.exp(-D * D / (2.0 * sigma * sigma))
    w, U, d = top_vectors(S, GROUPS)
    lab, C = kmeans(unit_rows(U), GROUPS, seed)
    Dt = np.abs(Zte[:, None, :] - Ztr[None]).sum(2)
    Wk = np.exp(-Dt * Dt / (2.0 * sigma * sigma))
    scores = np.zeros((len(Zte), GROUPS))
    for g in range(GROUPS):
        m = lab == g
        if m.any():
            scores[:, g] = Wk[:, m].sum(1)
    return lab, scores.argmax(1)

t0 = time.time()
out = score(cluster, sets=("autocorr",), seeds=(1,))
print(out, "time %.1f s" % (time.time() - t0))

# sanity: number of distinct groups, determinism
X, y, child = __import__("movement_lab").load("autocorr")
from movement_lab import standardize, folds
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
A, B = standardize(X[tr], X[te])
g1, t1 = cluster(A, B, 1)
g2, t2 = cluster(A, B, 1)
print("groups tr:", len(set(g1.tolist())), "te:", len(set(t1.tolist())), "deterministic:", np.array_equal(g1,g2) and np.array_equal(t1,t2))

```

```
script: scripts/step01.py
exit code: 0   time: 0.51 s
--- stdout ---
{'autocorr': 0.5324074074074074, 'mean': 0.5324074074074074} time 0.3 s
groups tr: 7 te: 4 deterministic: True

```

## run_python Diagnose: training alignment vs two test-assignment rules

```python
import numpy as np, math
from movement_lab import load, standardize, folds, top_vectors, unit_rows, kmeans, GROUPS, name_groups, hits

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
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        Qte[:, j] = tab[np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

X, y, child = load("autocorr")
for seed in (1, 2):
    te = np.concatenate(folds(child, seed, 9))
    tr = np.setdiff1d(np.arange(len(y)), te)
    A, B = standardize(X[tr], X[te])
    A, B = _qnorm(A, B, 2.5)
    D = np.abs(A[:, None, :] - A[None]).sum(2)
    sigma = float(np.median(D[np.triu_indices(len(D),1)]))
    S = np.exp(-D*D/(2*sigma*sigma))
    w, U, d = top_vectors(S, GROUPS)
    lab, C = kmeans(unit_rows(U), GROUPS, seed)
    Dt = np.abs(B[:, None, :] - A[None]).sum(2)
    Wk = np.exp(-Dt*Dt/(2*sigma*sigma))
    # assignment A: sum of kernel weights per cluster
    sc = np.zeros((len(B), GROUPS))
    for g in range(GROUPS):
        m = lab == g
        if m.any(): sc[:, g] = Wk[:, m].sum(1)
    gA = sc.argmax(1)
    # assignment B: Nyström-style projection into embedding space (like vote_links)
    V = unit_rows(Wk / np.sqrt(np.maximum(Wk.sum(1),1e-12))[:,None] / d @ U / w)
    gB = ((V[:, None] - C[None])**2).sum(2).argmin(1)
    name = np.append(name_groups(lab, y[tr]), np.zeros(GROUPS, int))
    accA = (name[gA] == y[te]).mean(); accB = (name[gB] == y[te]).mean()
    print(seed, "sigma=%.2f" % sigma, "train-aligned acc=%.3f" % ((name[lab]==y[tr]).mean()),
          "test acc sum-kernel=%.3f nyström=%.3f" % (accA, accB))

```

```
script: scripts/step02.py
exit code: 1   time: 0.1 s
--- stdout ---

--- stderr ---
~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_636/movement_lab.py:49: RuntimeWarning: Mean of empty slice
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
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_636/scripts/step02.py", line 30, in <module>
    A, B = _qnorm(A, B, 2.5)
           ~~~~~~^^^^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_636/scripts/step02.py", line 22, in _qnorm
    Qte[:, j] = tab[np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)]
                ~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
IndexError: index -1 is out of bounds for axis 0 with size 0

```

## run_python Diagnose training alignment and two test-assignment rules on one fold

```python
import numpy as np, math
from movement_lab import load, standardize, folds, top_vectors, unit_rows, kmeans, GROUPS, name_groups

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
    N, d = Ztr.shape; tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float); Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]; order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64); ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        Qte[:, j] = tab[np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N-1)]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)

X, y, child = load("autocorr")
for seed in (1, 2):
    te = folds(child, seed, 9)[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    A, B = standardize(X[tr], X[te])
    A, B = _qnorm(A, B, 2.5)
    D = np.abs(A[:, None, :] - A[None]).sum(2)
    sigma = float(np.median(D[np.triu_indices(len(D),1)]))
    S = np.exp(-D*D/(2*sigma*sigma))
    w, U, d = top_vectors(S, GROUPS)
    lab, C = kmeans(unit_rows(U), GROUPS, seed)
    Dt = np.abs(B[:, None, :] - A[None]).sum(2)
    Wk = np.exp(-Dt*Dt/(2*sigma*sigma))
    sc = np.zeros((len(B), GROUPS))
    for g in range(GROUPS):
        m = lab == g
        if m.any(): sc[:, g] = Wk[:, m].sum(1)
    gA = sc.argmax(1)
    V = unit_rows(Wk / np.sqrt(np.maximum(Wk.sum(1),1e-12))[:,None] / d @ U / w)
    gB = ((V[:, None] - C[None])**2).sum(2).argmin(1)
    name = np.append(name_groups(lab, y[tr]), np.zeros(GROUPS, int))
    print(seed, "sigma=%.2f" % sigma, "eigvals=%s" % np.round(w,3),
          "train-aligned=%.3f" % (name[lab]==y[tr]).mean(),
          "test sum=%.3f nys=%.3f" % ((name[gA]==y[te]).mean(), (name[gB]==y[te]).mean()))

```

```
script: scripts/step03.py
exit code: 0   time: 0.21 s
--- stdout ---
1 sigma=28.88 eigvals=[0.035 0.037 0.039 0.074 0.116 0.289 1.   ] train-aligned=0.826 test sum=0.521 nys=0.792
2 sigma=28.91 eigvals=[0.035 0.038 0.041 0.073 0.116 0.285 1.   ] train-aligned=0.815 test sum=0.542 nys=0.875

```

## score Gaussian kernel on qnorm features, spectral embedding + Nyström test projection

```python
import math
import numpy as np
from movement_lab import top_vectors, unit_rows, kmeans, GROUPS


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
    D = np.abs(Ztr[:, None, :] - Ztr[None]).sum(2)
    sigma = float(np.median(D[np.triu_indices(len(D), 1)]))
    S = np.exp(-D * D / (2.0 * sigma * sigma))
    w, U, d = top_vectors(S, GROUPS)
    lab, C = kmeans(unit_rows(U), GROUPS, seed)
    Dt = np.abs(Zte[:, None, :] - Ztr[None]).sum(2)
    Wk = np.exp(-Dt * Dt / (2.0 * sigma * sigma))
    V = unit_rows(Wk / np.sqrt(np.maximum(Wk.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - C[None]) ** 2).sum(2).argmin(1)

```

```
mean 0.8583, best so far 0.9009 on the same seeds: -0.0426 (standard error 0.0078; children better / worse: 9 / 39)
  rqa       0.6481  (-0.0058)
  autocorr  0.8206  (-0.0787)
  spectr    0.9410  (-0.0486)
  mix       0.9363  (-0.0521)
  tsfresh   0.9456  (-0.0278)
time 1.1 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: quantile-normalized features (clip 2.5, as in the best method), the 432x432 pairwise Manhattan distance matrix, Gaussian kernel S = exp(-D^2/(2 sigma^2)) with sigma = median off-diagonal distance, spectral embedding via top_vectors(S,7) + unit_rows + k-means for training groups, and test rows projected into the embedding with the same kernel (Nystrom extension, as in vote_links; the literal "sum kernel weights per cluster" variant was even worse, ~0.53 on autocorr, because cluster mass biases the vote). Scored: mean 0.8583 vs current best 0.9009 (-0.0426, se 0.0078; worse on all five sets, children better/worse 9/39). Clearly worse; not rescued. Most likely reason (measured): in 27 dimensions Manhattan distances concentrate tightly around their median, so the Gaussian kernel with sigma = median distance is nearly rank-1 — the eigenvalue spectrum of the scaled kernel was [1.00, 0.29, 0.12, 0.07, 0.04, 0.04, 0.03], i.e. the leading eigenvector is essentially constant and the next six carry only coarse global structure, not the 7 task clusters. The discrete co-association of 30 short maps evidently carries sharper, sparser cluster signal than a smooth kernel. (That the 30-map co-association is "already saturated" is a guess; I did not test it.)
