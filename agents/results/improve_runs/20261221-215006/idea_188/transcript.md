# Grid size 8×8 with 15 maps (fewer, longer)

Call vote_links(Ztr, Zte, seed, maps=15, size=8, passes=150) instead of maps=30, passes=100. The total training effort is the same (15×150 = 30×100 ≈ 2250 updates) but each map gets 50% more passes, giving better-converged prototypes and cleaner link matrices per map.

Why: With 100 passes some maps may not fully converge on the 8×8 grid; giving each map 150 passes should produce sharper link matrices, and 15 maps is still enough for a stable vote at this grid size.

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

## run_python Time and group-count check: 15 maps x 150 passes vs current 30 x 100 on autocorr fold 0

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, score

X, y, child = load("autocorr")
te = folds(child, 1, k=9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)

from movement_lab import vote_links

for maps, passes in ((30, 100), (15, 150)):
    t0 = time.time()
    gtr, gte = vote_links(Ztr, Zte, 1, maps=maps, size=8, passes=passes)
    dt = time.time() - t0
    print(f"maps={maps} passes={passes}: {dt:.1f}s, groups train={len(set(gtr))}, test={len(set(gte))}")
```

```
script: scripts/step01.py
exit code: 0   time: 3.38 s
--- stdout ---
maps=30 passes=100: 1.9s, groups train=7, test=7
maps=15 passes=150: 1.4s, groups train=7, test=7

```

## run_python Local comparison of 30x100 vs 15x150 on all five sets, seed 1

```python
import numpy as np
from movement_lab import score, vote_links

def make(maps, passes):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        return vote_links(Ztr, Zte, seed, maps=maps, size=8, passes=passes)
    return cluster

old = score(make(30, 100), seeds=(1,), jobs=4)
new = score(make(15, 150), seeds=(1,), jobs=4)
print("old (30x100):", {k: round(v, 4) for k, v in old.items()})
print("new (15x150):", {k: round(v, 4) for k, v in new.items()})
print("mean diff:", round(new["mean"] - old["mean"], 4))
```

```
script: scripts/step02.py
exit code: 0   time: 43.39 s
--- stdout ---
old (30x100): {'rqa': 0.6319, 'autocorr': 0.8981, 'spectr': 0.9838, 'mix': 0.9769, 'tsfresh': 0.9699, 'mean': 0.8921}
new (15x150): {'rqa': 0.6481, 'autocorr': 0.9074, 'spectr': 0.9792, 'mix': 0.9792, 'tsfresh': 0.9653, 'mean': 0.8958}
mean diff: 0.0037

```

## score 15 maps x 150 passes on 8x8 grid instead of 30 x 100 (same total training effort, longer per map)

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=15, size=8, passes=150)
```

```
mean 0.8965, best so far 0.8944 on the same seeds: +0.0021 (standard error 0.0017; children better / worse: 21 / 12)
  rqa       0.6435  (+0.0058)
  autocorr  0.9074  (+0.0012)
  spectr    0.9850  (+0.0035)
  mix       0.9792  (+0.0012)
  tsfresh   0.9676  (-0.0012)
time 27.7 s. Score calls left: 2.
```

## run_python Consistency check: same comparison on seed 2

```python
import numpy as np
from movement_lab import score, vote_links

def make(maps, passes):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
        return vote_links(Ztr, Zte, seed, maps=maps, size=8, passes=passes)
    return cluster

old = score(make(30, 100), seeds=(2,), jobs=4)
new = score(make(15, 150), seeds=(2,), jobs=4)
print("old (30x100) seed2:", {k: round(v, 4) for k, v in old.items()})
print("new (15x150) seed2:", {k: round(v, 4) for k, v in new.items()})
print("mean diff:", round(new["mean"] - old["mean"], 4))
```

```
script: scripts/step03.py
exit code: 0   time: 45.33 s
--- stdout ---
old (30x100) seed2: {'rqa': 0.6481, 'autocorr': 0.9051, 'spectr': 0.9792, 'mix': 0.9792, 'tsfresh': 0.9699, 'mean': 0.8963}
new (15x150) seed2: {'rqa': 0.6366, 'autocorr': 0.9074, 'spectr': 0.9745, 'mix': 0.9792, 'tsfresh': 0.9699, 'mean': 0.8935}
mean diff: -0.0028

```

## finish 

```
Done.
```

## Summary

Built the proposed change: vote_links with 15 maps x 150 passes on the 8x8 grid (same total training effort as the best method's 30 x 100), keeping the +-3 clipping. It runs fast (~1.4 s per fold) and always yields 7 groups.

Scores: the fixed scorer gave mean 0.8965 vs the best 0.8944 (+0.0021, SE 0.0017, children better/worse 21/12) — positive but not significant, below the 0.005 noise threshold. Local seed checks show the sign flips: +0.0037 on seed 1, -0.0028 on seed 2. Per set the gains were mixed (rqa +0.006, spectr +0.004, tsfresh -0.001).

Verdict: no reliable improvement; the idea is neutral. Most likely reason (guess, not tested): the 30-map vote already averages away per-map convergence noise, so halving the vote for 50% longer training trades vote stability for map sharpness with no net gain. I did not pursue further map/passes settings, since that would be tuning on the scorer rather than testing the idea.
