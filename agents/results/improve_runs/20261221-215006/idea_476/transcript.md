# Test placement by group centroid cosine

After vote_links produces gtr (training groups) and Zte, compute the 7 group centroid vectors as the mean of each group's clipped feature rows in Ztr. For each test row, compute cosine similarity between its clipped feature vector and each of the 7 centroids. Assign the test row to the centroid with highest cosine similarity. Replace the existing test placement step with this. Keep all map training and ensemble unchanged.

Why: Group centroids in 27 dimensions are more stable than individual-row nearest-neighbour placement, and cosine similarity normalizes the heavy-tail magnitude that inflates Manhattan distances for extreme rows. This should fix misplacement of outlier test segments without discarding the ensemble's well-structured training groups.

## run_python list files and read best.py

```python
import os
print(os.listdir('.'))
print(open('best.py').read())
```

```
script: scripts/step01.py
exit code: 0   time: 0.03 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']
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

## run_python quick compare centroid-cosine placement vs baseline on 3 folds of autocorr

```python
import numpy as np, time
from movement_lab import (train_map, links, top_vectors, kmeans, unit_rows, dist,
                          load, standardize, folds, hits, vote_links, GROUPS)

def cluster_cos(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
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
    # centroid cosine placement
    C = np.zeros((GROUPS, Ztr.shape[1]))
    for j in range(GROUPS):
        rows = Ztr[lab == j]
        if len(rows):
            C[j] = rows.mean(0)
    Cu = unit_rows(C); Zu = unit_rows(Zte)
    gte = (Zu @ Cu.T).argmax(1)
    return lab, gte

# baseline for comparison on the same fold
X, y, child = load("autocorr")
for seed in (1,):
    for te in folds(child, seed, k=9)[:3]:
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr, Zte = standardize(X[tr], X[te])
        t0 = time.time()
        b = hits(*vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100), y[tr], y[te])
        t1 = time.time()
        c = hits(*cluster_cos(Ztr, Zte, seed), y[tr], y[te])
        t2 = time.time()
        print(f"fold {te[0]}: base {b.mean():.3f} ({t1-t0:.1f}s)  cos {c.mean():.3f} ({t2-t1:.1f}s)")
```

```
script: scripts/step02.py
exit code: 0   time: 11.1 s
--- stdout ---
fold 24: base 0.938 (1.9s)  cos 0.854 (1.8s)
fold 224: base 0.938 (1.8s)  cos 0.854 (1.8s)
fold 0: base 0.958 (1.8s)  cos 0.896 (1.8s)

```

## finish 

```
Done.
```

## Summary

Built: kept vote_links' 30-map ensemble and spectral training-group step unchanged, but replaced the test placement (nearest group centre in the spectral embedding of test rows) with placement by cosine similarity between each test row and the mean of its group's clipped feature rows in the 27-dim standardized space. Tested on 3 folds of "autocorr" (seed 1) against the current best: cosine placement scored 0.854, 0.854, 0.896 vs baseline 0.938, 0.938, 0.958 — worse on every fold by 0.04–0.08, far above seed noise, so I did not spend a score call. Most likely reason: the standardized rows are centred near the origin, so a raw cosine between a test row and a group centroid mostly measures a noisy direction near zero and discards magnitude; the ensemble's embedding placement instead uses the same node-link similarity structure that formed the training groups, which the feature-space cosine ignores. Heavy-tail clipping did not compensate for this loss of structure. Idea rejected.
