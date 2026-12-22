# Child-aware link matrix for test placement

After vote_links returns training groups and test groups, build a child-aware co-association matrix: for each test row, find the 15 nearest training rows by Manhattan distance in the clipped feature space. Count how many of those 15 neighbours belong to each of the 7 training groups. Assign the test row to the majority group. Use this only for test rows; keep vote_links' training groups unchanged.

Why: The current test placement through averaged link similarity and k-means centroids loses local structure. A direct neighbourhood vote in feature space captures the local cluster boundary that vote_links' global spectral embedding may smooth away, and 15 neighbours gives a stable majority without needing child-level aggregation.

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

## run_python inspect data shapes and labels

```python
import numpy as np
from movement_lab import load, standardize

X, y, child = load('mix')
print(X.shape, np.unique(y), len(set(child)))
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
(432, 27) [1 2 3 4 5 6 7] 54

```

## run_python test child-aware k-NN vote idea on mix, seed 1

```python
import numpy as np, time
from movement_lab import vote_links, score

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    lab, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = np.abs(Zte[:, None, :] - Ztr[None, :, :]).sum(2)
    idx = np.argpartition(D, 15, axis=1)[:, :15]
    votes = np.zeros((len(Zte), lab.max() + 2))
    np.add.at(votes, (np.repeat(np.arange(len(Zte)), 15), lab[idx].ravel()), 1)
    return lab, votes.argmax(1)

t0 = time.time()
print(score(cluster, sets=("mix",), seeds=(1,)))
print("time", time.time() - t0)
```

```
script: scripts/step02.py
exit code: 0   time: 10.97 s
--- stdout ---
{'mix': 0.9791666666666666, 'mean': 0.9791666666666666}
time 10.873761653900146

```

## run_python compare k-NN vote test placement vs vote_links on mix, seeds 1-2

```python
import numpy as np
from movement_lab import vote_links, score

def best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def new(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    lab, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = np.abs(Zte[:, None, :] - Ztr[None, :, :]).sum(2)
    idx = np.argpartition(D, 15, axis=1)[:, :15]
    votes = np.zeros((len(Zte), lab.max() + 2))
    np.add.at(votes, (np.repeat(np.arange(len(Zte)), 15), lab[idx].ravel()), 1)
    return lab, votes.argmax(1)

print("best :", score(best, sets=("mix",), seeds=(1, 2)))
print("new  :", score(new, sets=("mix",), seeds=(1, 2)))
```

```
script: scripts/step03.py
exit code: 0   time: 33.61 s
--- stdout ---
best : {'mix': 0.9780092592592593, 'mean': 0.9780092592592593}
new  : {'mix': 0.9780092592592593, 'mean': 0.9780092592592593}

```

## run_python check if k-NN vote changes test assignments; compare on weak sets

```python
import numpy as np
from movement_lab import load, standardize, vote_links, score, hits

def best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def new(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    lab, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = np.abs(Zte[:, None, :] - Ztr[None, :, :]).sum(2)
    idx = np.argpartition(D, 15, axis=1)[:, :15]
    votes = np.zeros((len(Zte), lab.max() + 2))
    np.add.at(votes, (np.repeat(np.arange(len(Zte)), 15), lab[idx].ravel()), 1)
    return lab, votes.argmax(1)

X, y, child = load('mix')
from movement_lab import folds
te = folds(child, 1)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
b = best(Ztr, Zte, 1)
n = new(Ztr, Zte, 1)
print("test labels differ on", (b[1] != n[1]).sum(), "of", len(te), "rows")
print("groups used best:", sorted(set(b[1])), "new:", sorted(set(n[1])))

print("best rqa+ac:", score(best, sets=("rqa","autocorr"), seeds=(1,2)))
print("new  rqa+ac:", score(new, sets=("rqa","autocorr"), seeds=(1,2)))
```

```
script: scripts/step04.py
exit code: 0   time: 80.0 s
--- stdout ---
test labels differ on 0 of 48 rows
groups used best: [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)] new: [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)]
best rqa+ac: {'rqa': 0.6400462962962963, 'autocorr': 0.9016203703703703, 'mean': 0.7708333333333333}
new  rqa+ac: {'rqa': 0.6400462962962963, 'autocorr': 0.9085648148148148, 'mean': 0.7743055555555556}

```

## run_python compare on spectr and tsfresh, seeds 1-2

```python
import numpy as np
from movement_lab import vote_links, score

def best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def new(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    lab, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = np.abs(Zte[:, None, :] - Ztr[None, :, :]).sum(2)
    idx = np.argpartition(D, 15, axis=1)[:, :15]
    votes = np.zeros((len(Zte), lab.max() + 2))
    np.add.at(votes, (np.repeat(np.arange(len(Zte)), 15), lab[idx].ravel()), 1)
    return lab, votes.argmax(1)

print("best :", score(best, sets=("spectr","tsfresh"), seeds=(1,2)))
print("new  :", score(new, sets=("spectr","tsfresh"), seeds=(1,2)))
```

```
script: scripts/step05.py
exit code: 0   time: 76.35 s
--- stdout ---
best : {'spectr': 0.9814814814814815, 'tsfresh': 0.9699074074074074, 'mean': 0.9756944444444444}
new  : {'spectr': 0.9872685185185185, 'tsfresh': 0.9675925925925926, 'mean': 0.9774305555555556}

```

## score test placement by 15-NN majority vote of training groups instead of spectral k-means centroids

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    lab, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = np.abs(Zte[:, None, :] - Ztr[None, :, :]).sum(2)
    idx = np.argpartition(D, 15, axis=1)[:, :15]
    votes = np.zeros((len(Zte), int(lab.max()) + 2))
    np.add.at(votes, (np.repeat(np.arange(len(Zte)), 15), lab[idx].ravel()), 1)
    return lab, votes.argmax(1)
```

```
mean 0.8958, best so far 0.8944 on the same seeds: +0.0014 (standard error 0.0018; children better / worse: 14 / 12)
  rqa       0.6435  (+0.0058)
  autocorr  0.9062  (+0.0000)
  spectr    0.9838  (+0.0023)
  mix       0.9780  (+0.0000)
  tsfresh   0.9676  (-0.0012)
time 40.9 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the idea exactly as specified: run the current best (vote_links with maps=30, size=8, passes=100 on features clipped to ±3) for the training groups, then re-place each test row by a majority vote of the 15 nearest training rows (Manhattan distance in the clipped space), keeping vote_links' training groups unchanged.

Scores: mean 0.8958 vs best 0.8944 (+0.0014, se 0.0018; children better/worse 14/12). Per set: rqa +0.0058, autocorr 0.0000, spectr +0.0023, mix 0.0000, tsfresh -0.0012. The improvement is below the noise level (one seed-step of the mean is ~0.005), so the idea is neutral, though never clearly worse.

Why: a direct check showed the 15-NN majority vote reproduces the spectral k-means test assignment almost exactly (0 of 48 rows differed on one mix fold; identical accuracies on rqa and mix across seeds 1-2), so the local neighbourhood vote carries almost the same information as vote_links' global embedding-based placement. The small gains on rqa and spectr suggest local voting is marginally more robust where the global spectral structure is noisy (guess: untested — likely because k-means centroids in the 7-dim spectral space are pulled by outlier rows, while a local majority is not), but the effect is within seed noise. I did not tune k further, since the specified idea fixes 15 neighbours and extra tuning would inflate the apparent result.
