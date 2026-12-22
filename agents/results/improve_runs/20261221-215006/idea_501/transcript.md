# Self-tuning sparsification of co-association

After averaging the 30 maps' co-association matrices into C, compute the distribution of all nonzero entries. Find the 75th percentile of nonzero values (call it threshold τ). Zero out all entries below τ. Then row-normalize the sparsified C and proceed with the existing top_vectors and spectral reading. This adaptively removes weak, noisy links while keeping the strongest 25% of connections, with the threshold calibrated to the data rather than a fixed count.

Why: The co-association matrix has a long tail of weak links that add noise to the spectral embedding. A data-driven threshold that keeps the top quartile of nonzero entries should clean the matrix enough to sharpen the eigenvectors without discarding too much of the sparse graph structure that vote_links relies on.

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

## run_python Test sparsified vote_links on autocorr, seed 1

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, score

def cluster_sparse(Ztr, Zte, seed, maps=30, size=8, passes=100, thr=0.75):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # sparsify: keep entries >= 75th percentile of nonzero entries
    off = S[~np.eye(n, dtype=bool)]
    tau = np.quantile(off[off > 0], thr)
    S = np.where(S >= tau, S, 0.0)
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0 = time.time()
out = score(cluster_sparse, sets=("autocorr",), seeds=(1,))
print("autocorr acc:", out["autocorr"], " time %.1fs" % (time.time() - t0))
```

```
script: scripts/step01.py
exit code: 0   time: 9.55 s
--- stdout ---
autocorr acc: 0.8912037037037037  time 9.5s

```

## run_python Baseline best.py on autocorr seed 1

```python
import numpy as np, time
from movement_lab import score, vote_links
from best import cluster as best_cluster

t0 = time.time()
out = score(best_cluster, sets=("autocorr",), seeds=(1,))
print("best autocorr seed1:", out["autocorr"], " time %.1fs" % (time.time() - t0))
```

```
script: scripts/step02.py
exit code: 0   time: 9.81 s
--- stdout ---
best autocorr seed1: 0.8981481481481481  time 9.7s

```

## run_python Compare thresholds 0.5/0.75/0.9 on autocorr, seeds 1-2

```python
import numpy as np, time
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS, score, vote_links

def make_cluster(thr):
    def cluster_sparse(Ztr, Zte, seed, maps=30, size=8, passes=100):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        n, m = len(Ztr), len(Zte)
        S = np.zeros((n, n)); T = np.zeros((m, n))
        for i in range(maps):
            W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / maps
            T += Q[np.ix_(b, a)] / maps
        off = S[~np.eye(n, dtype=bool)]
        tau = np.quantile(off[off > 0], thr)
        S = np.where(S >= tau, S, 0.0)
        w, U, dd = top_vectors(S, GROUPS)
        lab, centres = kmeans(unit_rows(U), GROUPS, seed)
        V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
        return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return cluster_sparse

t0 = time.time()
for thr in (0.5, 0.75, 0.9):
    out = score(make_cluster(thr), sets=("autocorr",), seeds=(1, 2))
    print("thr=%.2f autocorr mean(2 seeds): %.4f" % (thr, out["autocorr"]), "%.0fs" % (time.time()-t0))
```

```
script: scripts/step03.py
exit code: 0   time: 51.2 s
--- stdout ---
thr=0.50 autocorr mean(2 seeds): 0.9016 17s
thr=0.75 autocorr mean(2 seeds): 0.8993 34s
thr=0.90 autocorr mean(2 seeds): 0.5093 51s

```

## run_python Baseline best on autocorr seeds 1-2 for comparison

```python
from movement_lab import score
from best import cluster as best_cluster
out = score(best_cluster, sets=("autocorr",), seeds=(1, 2))
print("best autocorr mean(2 seeds): %.4f" % out["autocorr"])
```

```
script: scripts/step04.py
exit code: 0   time: 16.95 s
--- stdout ---
best autocorr mean(2 seeds): 0.9016

```

## score vote_links with median-threshold sparsification of co-association S (thr=0.5, best of mini-test)

```python
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    off = S[~np.eye(n, dtype=bool)]
    tau = np.quantile(off[off > 0], 0.5)
    S = np.where(S >= tau, S, 0.0)
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8947, best so far 0.8944 on the same seeds: +0.0002 (standard error 0.0019; children better / worse: 16 / 17)
  rqa       0.6354  (-0.0023)
  autocorr  0.9109  (+0.0046)
  spectr    0.9815  (+0.0000)
  mix       0.9769  (-0.0012)
  tsfresh   0.9688  (+0.0000)
time 26.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: a copy of vote_links (30 robust 8x8 maps, passes=100) with a sparsification step on the averaged co-association matrix S — zero out entries below a data-driven percentile of nonzero values, then the existing top_vectors/kmeans reading and T-projection for test rows. Tested on autocorr, seeds 1-2: thr=0.75 gave 0.8993 vs baseline 0.9016 (slightly worse); thr=0.5 tied at 0.9016; thr=0.9 collapsed to 0.509 (threshold too aggressive, graph disconnects). Full score with thr=0.5 on all five sets, 3 seeds: mean 0.8947 vs best 0.8944, +0.0002 (se 0.0019) — no improvement, well within seed noise. Verdict: the idea does not help. Most likely reason: averaging 30 maps already suppresses the weak-link noise, and top_vectors' row-sum normalization already downweights low-connectivity rows, so extra thresholding mostly discards useful weak evidence (and risks disconnecting the graph at high thresholds) without sharpening the embedding. Guess: the benefit claimed for cleaning the spectral embedding is not observable here because the noise was already averaged away.
