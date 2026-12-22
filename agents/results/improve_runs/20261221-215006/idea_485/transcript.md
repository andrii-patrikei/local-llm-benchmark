# Weighted majority test placement via C

After vote_links returns gtr (training groups) and the averaged co-association matrix C, place each test row by a different rule: compute s_ij = C[t,j] for each test row t against all 432 training rows. For each group g, sum s_ij over all training rows j in that group. Assign t to the group with the highest sum. This uses the full co-association vector rather than the spectral embedding for test placement, keeping the ensemble's group structure as a soft prior.

Why: The current test placement goes through the spectral embedding, which may discard fine-grained co-association structure; direct group-sum scoring is simpler, preserves all link information, and naturally handles groups of different sizes via summed evidence.

## run_python list working folder

```python
import os
print(os.listdir('.'))
```

```
script: scripts/step01.py
exit code: 0   time: 0.03 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']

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

## run_python test group-sum placement on autocorr seed 1

```python
import numpy as np, time
from movement_lab import score

def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS
    S, T = np.zeros((n, n)), np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000*seed+i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0*np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    M = np.zeros((m, GROUPS))
    for g in range(GROUPS):
        idx = lab == g
        if idx.any():
            M[:, g] = T[:, idx].sum(1)
    return lab, M.argmax(1)

t0=time.time()
print(score(cluster, sets=("autocorr",), seeds=(1,)))
print("time", time.time()-t0)
```

```
script: scripts/step02.py
exit code: 0   time: 9.52 s
--- stdout ---
{'autocorr': 0.9050925925925926, 'mean': 0.9050925925925926}
time 9.440091609954834

```

## score vote_links ensemble, test placement by summed co-association per training group instead of spectral embedding

```python
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    S, T = np.zeros((n, n)), np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    M = np.zeros((m, GROUPS))
    for g in range(GROUPS):
        idx = lab == g
        if idx.any():
            M[:, g] = T[:, idx].sum(1)
    return lab, M.argmax(1)
```

```
mean 0.8951, best so far 0.8944 on the same seeds: +0.0007 (standard error 0.0014; children better / worse: 10 / 10)
  rqa       0.6377  (+0.0000)
  autocorr  0.9132  (+0.0069)
  spectr    0.9826  (+0.0012)
  mix       0.9734  (-0.0046)
  tsfresh   0.9688  (+0.0000)
time 23.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: kept vote_links' 30-map ensemble co-association (S for training rows, T for test-vs-train links) and spectral k-means for training groups, but placed each test row by summing its co-association vector T[t] over all training rows of each group and taking the argmax, instead of projecting T into the spectral embedding and using nearest-centroid.

Result: mean accuracy 0.8951 vs best 0.8944 (+0.0007, SE 0.0014, children better/worse 10/10). Per set: rqa +0.0000, autocorr +0.0069, spectr +0.0012, mix -0.0046, tsfresh +0.0000. This is well inside the seed-to-seed noise (~0.005-0.012), so the idea is neutral, not an improvement.

Most likely reason: the spectral embedding already captures essentially the same co-association information that the group sums use, and the sum rule adds a bias toward large groups (a group with more training rows accumulates more summed evidence), which cancels the small gain on autocorr with the loss on mix. Guess: the centroid-based placement is already near-optimal for the ensemble's similarity structure, so any alternative placement rule reshuffles a similar amount in both directions. Not rescued further, per the noise level.
