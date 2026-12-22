# Sparse similarity graph reading

Build the 30-map ensemble as in the current method, but before its final reading sparsify the averaged training-row similarity C: keep only each row's 12 largest similarities, including its diagonal, and set every other entry to zero. Use the symmetrized sparse matrix for spectral clustering into seven training groups, then place each test row by its largest mean sparse similarity to a training group.

Why: Most averaged map links are weak, so dense spectral embeddings can let background similarity blur group borders. A local sparse graph should preserve the strong task-specific blocks while suppressing that background.

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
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

## run_python check the sparse-reading cluster runs, timing, group counts

```python
import numpy as np, time
from movement_lab import load, standardize, train_map, links, dist, top_vectors, unit_rows, kmeans

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, K, MAPS, SIZE, PASSES = len(Ztr), 12, 30, 8, 100
    S = np.zeros((n, n)); T = np.zeros((len(Zte), n))
    for i in range(MAPS):
        W = train_map(Ztr, 1000 * seed + i, SIZE, passes=PASSES)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1.0))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / MAPS
        T += Q[np.ix_(b, a)] / MAPS
    # sparsify S: each row keeps its K largest similarities, diagonal forced in
    keep = np.argsort(-S, axis=1)[:, :K]
    rows = np.arange(n)
    in_keep = (keep == rows[:, None]).any(1)
    keep[~in_keep, -1] = rows[~in_keep]
    Ss = np.zeros_like(S)
    Ss[rows[:, None], keep] = S[rows[:, None], keep]
    Ssym = 0.5 * (Ss + Ss.T)
    w, U, d = top_vectors(Ssym, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    # test rows: largest mean similarity to a training group
    gm = np.full((len(Zte), 7), -np.inf)
    for g in range(7):
        idx = lab == g
        if idx.any():
            gm[:, g] = T[:, idx].mean(1)
    return lab, gm.argmax(1)

for s in ("autocorr",):
    X, y, child = load(s)
    tr = np.arange(len(y))[:400]; te = np.arange(400, len(y))
    Ztr, Zte = standardize(X[tr], X[te])
    t0 = time.time()
    lab, gte = cluster(Ztr, Zte, 1)
    print(s, "time %.1f" % (time.time()-t0), "train groups", np.bincount(lab), "test groups", np.bincount(gte))
```

```
script: scripts/step01.py
exit code: 0   time: 2.05 s
--- stdout ---
autocorr time 2.0 train groups [59 51 42 34 97 63 54] test groups [5 5 1 2 8 6 5]

```

## score 30-map ensemble, sparsified train similarity (top-12/row) for spectral reading; test rows by mean sparse similarity to groups

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, K, MAPS, SIZE, PASSES = len(Ztr), 12, 30, 8, 100
    S = np.zeros((n, n))
    T = np.zeros((len(Zte), n))
    for i in range(MAPS):
        W = train_map(Ztr, 1000 * seed + i, SIZE, passes=PASSES)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1.0))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / MAPS
        T += Q[np.ix_(b, a)] / MAPS
    # sparsify S: each row keeps its K largest similarities, diagonal forced in
    keep = np.argsort(-S, axis=1)[:, :K]
    rows = np.arange(n)
    in_keep = (keep == rows[:, None]).any(1)
    keep[~in_keep, -1] = rows[~in_keep]
    Ss = np.zeros_like(S)
    Ss[rows[:, None], keep] = S[rows[:, None], keep]
    Ssym = 0.5 * (Ss + Ss.T)
    w, U, d = top_vectors(Ssym, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    # test rows: largest mean similarity to a training group
    gm = np.full((len(Zte), 7), -np.inf)
    for g in range(7):
        idx = lab == g
        if idx.any():
            gm[:, g] = T[:, idx].mean(1)
    return lab, gm.argmax(1)
```

```
mean 0.8662, best so far 0.8944 on the same seeds: -0.0282 (standard error 0.0045; children better / worse: 8 / 40)
  rqa       0.6875  (+0.0498)
  autocorr  0.8819  (-0.0243)
  spectr    0.9340  (-0.0475)
  mix       0.8935  (-0.0845)
  tsfresh   0.9340  (-0.0347)
time 22.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the sparse similarity graph reading: kept the 30-map ensemble (size 8, 100 passes) of the current best method, but sparsified the averaged training-row similarity before the final reading — each row keeps only its 12 largest similarities (diagonal forced in), the rest zeroed — symmetrized it, spectrally embedded it and k-means'd it into 7 training groups; test rows were placed by the largest mean similarity to a training group. Scored mean accuracy 0.8662 vs 0.8944 for the current best on the same seeds (-0.0282, far beyond the ~0.005 seed noise; 8/40 children better), with losses on autocorr, spectr, mix and tsfresh (only rqa improved). The idea is clearly worse, so I stopped. Most likely reason (guess): truncating each row to 12 neighbours discards much of the averaged ensemble signal and makes the spectral blocks fragile — groups become uneven (sizes 34–97) and the simple group-mean placement of test rows loses the denoising that vote_links' projection into the eigenspace provides; the background similarity that the sparse graph suppresses apparently still carries useful group information.
