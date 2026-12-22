# Two-scale map ensemble at size 6 and 9

Replace the 30 maps at size=8 with 15 maps at size=6 (36 nodes) and 15 maps at size=9 (81 nodes), same passes=100 and clipping. Normalize each map's link matrix to a co-association matrix as vote_links does, then average all 30 matrices equally before spectral reading and placement. The rationale for 6 and 9 specifically: 6×6 gives ~12 rows/node (dense links, captures broad task clusters) while 9×9 gives ~5.3 rows/node (finer resolution, captures sub-task variation). Averaging across both scales lets the co-association retain both the coarse and fine task structure.

Why: Previous blends at 7+8 and 10+8 failed because one grid dominated or both were too similar; 6 and 9 span a wider scale range, so their link matrices capture genuinely different granularity levels rather than near-duplicates.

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

## run_python Read source of vote_links

```python
import inspect, movement_lab
print(inspect.getsource(movement_lab.vote_links))
```

```
script: scripts/step01.py
exit code: 0   time: 0.07 s
--- stdout ---
def vote_links(Ztr, Zte, seed, maps=10, size=5, passes=200):
    """Several short robust maps vote: two segments are alike if the maps put them into the
    same node or into linked nodes. Then spectral clustering of the segments."""
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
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
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)      # test rows, same space
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


```

## run_python Test two-scale ensemble runs and timing

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    sizes = [6] * 15 + [9] * 15
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i, size in enumerate(sizes):
        W = train_map(Ztr, 1000 * seed + i, size, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / len(sizes)
        T += Q[np.ix_(b, a)] / len(sizes)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

if __name__ == "__main__":
    from movement_lab import load, standardize, score
    X, y, ch = load("autocorr")
    folds = __import__("movement_lab").folds(ch, 1, 9)
    te = folds[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    import time
    t = time.time()
    gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
    print("time", round(time.time()-t,1), "n groups", len(set(gtr)|set(gte)))
    from movement_lab import hits
    print("acc", hits(gtr, gte, y[tr], y[te]).mean())
```

```
script: scripts/step02.py
exit code: 0   time: 1.8 s
--- stdout ---
time 1.7 n groups 7
acc 0.9375

```

## score Two-scale ensemble: 15 maps at size 6 + 15 at size 9, averaged co-association

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    sizes = [6] * 15 + [9] * 15
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i, size in enumerate(sizes):
        W = train_map(Ztr, 1000 * seed + i, size, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / len(sizes)
        T += Q[np.ix_(b, a)] / len(sizes)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8898, best so far 0.8944 on the same seeds: -0.0046 (standard error 0.0029; children better / worse: 17 / 28)
  rqa       0.6146  (-0.0231)
  autocorr  0.9028  (-0.0035)
  spectr    0.9861  (+0.0046)
  mix       0.9780  (+0.0000)
  tsfresh   0.9676  (-0.0012)
time 35.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the two-scale map ensemble: replaced the 30 size-8 maps with 15 maps at size 6 and 15 at size 9, each contributing a normalized link-based co-association matrix (same clipping at ±3, passes=100), averaged equally over all 30 maps before the shared spectral reading and nearest-centre test placement.

Score on the same seeds: mean 0.8898 vs the current best 0.8944 (-0.0046, SE 0.0029). Per set: rqa clearly worse (-0.023), autocorr slightly worse (-0.004), spectr slightly better (+0.005), mix unchanged, tsfresh unchanged (-0.001).

Conclusion: the idea does not help. The wider 6/9 scale range did not give a better co-association — on the weak rqa set the finer 9x9 grid (about 5 rows per node) appears to fragment the already thin link structure, and the denser 6x6 maps do not compensate. The single-scale size-8 ensemble remains the better choice.
