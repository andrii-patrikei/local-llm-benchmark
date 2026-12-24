# Weight features by training variance

After clipping Ztr and Zte to [-2, 2], compute s = std(Ztr, axis=0). Set w = clip(s / median(s), 0.8, 1.25) and replace Ztr and Zte by Ztr * w and Zte * w before calling vote_links unchanged. Use exactly these bounds and no feature selection.

Why: After per-child standardisation, features that separate tasks should show greater variation across segments than features dominated by within-child noise, so Manhattan distances in the maps will emphasise discriminative rqa features.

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

... [10432 characters cut] ...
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

## run_python Test weighted vote_links on rqa seed 1

```python
import numpy as np, time
from movement_lab import vote_links, score

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    s = np.std(Ztr, axis=0)
    w = np.clip(s / np.median(s), 0.8, 1.25)
    return vote_links(Ztr * w, Zte * w, seed, maps=20, size=7, passes=200)

t0=time.time()
print("weights check (first 5):", end=" ")
# quick sanity via one call? just score
print(score(cluster, sets=("rqa",), seeds=(1,)))
print("elapsed", round(time.time()-t0,1))

```

```
script: scripts/step01.py
exit code: 0   time: 1.38 s
--- stdout ---
weights check (first 5): {'rqa': 0.8101851851851852, 'mean': 0.8101851851851852}
elapsed 1.3

```

## score Weight features by training std relative to median, clipped 0.8-1.25, before vote_links

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    s = np.std(Ztr, axis=0)
    w = np.clip(s / np.median(s), 0.8, 1.25)
    return vote_links(Ztr * w, Zte * w, seed, maps=20, size=7, passes=200)

```

```
mean 0.8845, best so far 0.8872 on the same seeds: -0.0026 (standard error 0.0017; children better / worse: 5 / 10)
  rqa       0.8073  (-0.0035)
  autocorr  0.9618  (-0.0017)
time 1.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built exactly the proposed change: clip Ztr/Zte to [-2,2], compute s=std(Ztr,axis=0), w=clip(s/median(s),0.8,1.25), scale both inputs by w, then call vote_links unchanged (maps=20, size=7, passes=200). Full scorer (seeds 0-2, all five sets): mean 0.8845 vs current best 0.8872, difference -0.0026 (rqa -0.0035, autocorr -0.0017) — below the 0.005 threshold, so no evidence of improvement; 5 children better / 10 worse. Likely reason (guess, untested): after per-child standardisation, training variance mainly reflects within-child noise rather than task discriminability, so the mild reweighting does not help Manhattan distances in the maps. Do not rescue with further tweaks.
