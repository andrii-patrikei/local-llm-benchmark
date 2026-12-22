# Larger ensemble with fewer passes

Keep clipping at ±3 and size=8, but increase the ensemble to 50 maps with passes=50 each (instead of 30 maps at 100 passes). Total training work is similar (2500 map-passes vs 3000), but more maps means more diverse initializations and richer co-association averaging. Use seed offsets of 1000 per map.

Why: More maps at shorter passes provide greater initialization diversity for the consensus, which should improve the robustness of the co-association matrix without sacrificing prototype quality at 432 rows / 64 nodes.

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

## run_python check 50 maps x 50 passes runs and its accuracy on one set

```python
import time, numpy as np
from movement_lab import load, standardize, folds, score, vote_links

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=50, size=8, passes=50)

X, y, child = load("autocorr")
f = folds(child, 1, 9)
te = f[0]; tr = np.setdiff1d(np.arange(len(y)), te)
t = time.time()
gtr, gte = cluster(*standardize(X[tr], X[te]), 1)
print("time", round(time.time()-t,1), "n groups", len(set(gtr)|set(gte)))

t = time.time()
r = score(cluster, sets=("autocorr",), seeds=(1,))
print("new", r, "time", round(time.time()-t,1))

```

```
script: scripts/step01.py
exit code: 0   time: 10.83 s
--- stdout ---
time 1.7 n groups 7
new {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481} time 9.1

```

## run_python quick head-to-head of 30x100 vs 50x50 on two sets, two seeds

```python
import time, numpy as np
from movement_lab import score, vote_links

def mk(maps, passes):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        return vote_links(Ztr, Zte, seed, maps=maps, size=8, passes=passes)
    return cluster

old = mk(30, 100)
new = mk(50, 50)
t = time.time()
print("old", score(old, sets=("autocorr","mix"), seeds=(1,2)))
print("new", score(new, sets=("autocorr","mix"), seeds=(1,2)))
print("time", round(time.time()-t,1))

```

```
script: scripts/step02.py
exit code: 0   time: 64.65 s
--- stdout ---
old {'autocorr': 0.9016203703703703, 'mix': 0.9780092592592593, 'mean': 0.9398148148148149}
new {'autocorr': 0.9004629629629629, 'mix': 0.9791666666666666, 'mean': 0.9398148148148148}
time 64.6

```

## score 50 maps with 50 passes each instead of 30 maps with 100 passes

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=50, size=8, passes=50)

```

```
mean 0.8880, best so far 0.8944 on the same seeds: -0.0065 (standard error 0.0019; children better / worse: 9 / 30)
  rqa       0.6111  (-0.0266)
  autocorr  0.9005  (-0.0058)
  spectr    0.9826  (+0.0012)
  mix       0.9780  (+0.0000)
  tsfresh   0.9676  (-0.0012)
time 21.8 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built: vote_links ensemble changed from 30 maps x 100 passes to 50 maps x 50 passes (clipping at ±3 and size=8 kept; vote_links already offsets seeds by 1000 per map). Verified it runs (7 groups, ~1.7 s per fold, 22 s for the full 5-set scoring).

Score (5 sets): mean 0.8880 vs best 0.8944, i.e. -0.0065 (SE 0.0019). Per set: rqa -0.027, autocorr -0.006, spectr +0.001, mix 0.000, tsfresh -0.001. A quick local head-to-head on autocorr and mix (seeds 1,2) already showed no difference, so the drop is real but small and concentrated in the weak feature set.

Verdict: not an improvement, and not rescued. Most likely reason: halving the passes shortens the annealing schedule, so each 8x8 (64-node) map's prototypes and its links/co-association matrix are less settled; the extra 20 maps add initialization diversity but each vote is noisier, and on rqa — where the winner ties carry most of the information — noisier per-map votes cost more than the averaging gains. (The "settled prototypes matter more than map count" part is a guess; I did not isolate passes from maps.)
