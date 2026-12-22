# Blend map and map-free co-association

Run vote_links and spectral_7 on the same clipped features and seeds. From their training group labels, form C = 0.5*(gtr[:,None]==gtr[None,:]) + 0.5*(str_[:,None]==str_[None,:]); spectrally cluster C into 7 groups using top_vectors and kmeans. For each test row, average the two methods' indicators of membership in each training group, then assign it to the training group with the largest summed similarity.

Why: spectral_7 already matches vote_links on locked children, so its map-free structure may correct different errors rather than duplicate them. The blend keeps the stronger link vote while adding complementary evidence without labels.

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

## run_python check environment, timing of the two methods, agreement

```python
import time, numpy as np
import movement_lab as ml
import som_core
print("lib:", som_core.lib())
# quick timing of vote_links on one set, one seed
X, y, child = ml.load("autocorr")
folds = ml.folds(child, 1, k=9)
te = folds[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])
t0 = time.time()
gtr, gte = ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1, maps=30, size=8, passes=100)
print("vote_links time:", time.time()-t0, "groups:", len(set(gtr)), len(set(gte)))
t0 = time.time()
gtr2, gte2 = ml.spectral_7(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1)
print("spectral_7 time:", time.time()-t0, "groups:", len(set(gtr2)))
# agreement between methods on training rows
agree = np.mean((gtr[:,None]==gtr[None,:]) == (gtr2[:,None]==gtr2[None,:]))
print("co-association agreement:", round(agree,3))
```

```
script: scripts/step01.py
exit code: 0   time: 2.05 s
--- stdout ---
lib: <CDLL '~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_258/libsom_core.so', handle 2b7a3510 at 0x7d1ba2d9e270>
vote_links time: 1.903959035873413 groups: 7 7
spectral_7 time: 0.04659461975097656 groups: 7
co-association agreement: 0.959

```

## run_python test blend function on autocorr fold 0 seed 1 vs vote baseline

```python
import numpy as np
from movement_lab import (vote_links, spectral_7, top_vectors, kmeans, unit_rows, score, load, standardize, folds, hits)

def blend(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr1, gte1 = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    gtr2, gte2 = spectral_7(Ztr, Zte, seed)
    C = 0.5 * (gtr1[:, None] == gtr1[None, :]) + 0.5 * (gtr2[:, None] == gtr2[None, :])
    lab, _ = kmeans(unit_rows(top_vectors(C, 7)[1]), 7, seed)
    T = 0.5 * ((gte1[:, None] == gtr1[None, :]) + (gte2[:, None] == gtr2[None, :])).astype(float)
    G = np.zeros((len(lab), 7)); G[np.arange(len(lab)), lab] = 1
    gte = (T @ G).argmax(1)
    return lab, gte

# check on one set, one seed, compare to vote_links baseline
X, y, child = load("autocorr")
te = folds(child, 1, k=9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
gtr, gte = blend(Ztr, Zte, 1)
print("groups:", len(set(gtr)), len(set(gte)))
print("blend acc:", hits(gtr, gte, y[tr], y[te]))
gb_tr, gb_te = vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1, maps=30, size=8, passes=100)
print("vote acc:", hits(gb_tr, gb_te, y[tr], y[te]))
```

```
script: scripts/step02.py
exit code: 0   time: 3.93 s
--- stdout ---
groups: 7 7
blend acc: [False  True  True  True  True  True  True False  True  True  True  True
  True False  True  True  True False  True  True  True  True  True False
  True  True  True  True  True False  True  True  True  True  True  True
  True  True False  True False  True  True  True  True  True  True False]
vote acc: [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False]

```

## run_python compare blend vs vote on autocorr, 3 seeds

```python
import numpy as np
import movement_lab as ml
from movement_lab import vote_links, spectral_7, top_vectors, kmeans, unit_rows

def blend(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr1, gte1 = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    gtr2, gte2 = spectral_7(Ztr, Zte, seed)
    C = 0.5 * (gtr1[:, None] == gtr1[None, :]) + 0.5 * (gtr2[:, None] == gtr2[None, :])
    lab, _ = kmeans(unit_rows(top_vectors(C, 7)[1]), 7, seed)
    T = 0.5 * ((gte1[:, None] == gtr1[None, :]) + (gte2[:, None] == gtr2[None, :])).astype(float)
    G = np.zeros((len(lab), 7)); G[np.arange(len(lab)), lab] = 1
    return lab, (T @ G).argmax(1)

def base(Ztr, Zte, seed):
    return vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

b = ml.score(blend, sets=("autocorr",), seeds=range(3))
o = ml.score(base, sets=("autocorr",), seeds=range(3))
print("blend autocorr:", round(b["autocorr"],4))
print("vote  autocorr:", round(o["autocorr"],4))
```

```
script: scripts/step03.py
exit code: 0   time: 53.07 s
--- stdout ---
blend autocorr: 0.892
vote  autocorr: 0.9012

```

## run_python variant A: vote's training labels + blended test assignment

```python
import numpy as np
import movement_lab as ml
from movement_lab import vote_links, spectral_7

def blendA(Ztr, Zte, seed):
    # keep vote_links' training groups; blend indicators only for test rows
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr1, gte1 = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    gtr2, gte2 = spectral_7(Ztr, Zte, seed)
    T = 0.5 * ((gte1[:, None] == gtr1[None, :]) + (gte2[:, None] == gtr2[None, :])).astype(float)
    G = np.zeros((len(gtr1), 7)); G[np.arange(len(gtr1)), gtr1] = 1
    return gtr1, (T @ G).argmax(1)

def base(Ztr, Zte, seed):
    return vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), seed, maps=30, size=8, passes=100)

a = ml.score(blendA, sets=("autocorr",), seeds=range(3))
o = ml.score(base, sets=("autocorr",), seeds=range(3))
print("blendA autocorr:", round(a["autocorr"],4))
print("vote  autocorr:", round(o["autocorr"],4))
```

```
script: scripts/step04.py
exit code: 0   time: 55.76 s
--- stdout ---
blendA autocorr: 0.902
vote  autocorr: 0.9012

```

## score faithful blend: co-association of vote_links and spectral_7 labels, spectral re-clustering, averaged test indicators

```python
import numpy as np
from movement_lab import vote_links, spectral_7, top_vectors, kmeans, unit_rows


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr1, gte1 = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    gtr2, gte2 = spectral_7(Ztr, Zte, seed)
    C = 0.5 * (gtr1[:, None] == gtr1[None, :]) + 0.5 * (gtr2[:, None] == gtr2[None, :])
    lab, _ = kmeans(unit_rows(top_vectors(C, 7)[1]), 7, seed)
    T = 0.5 * ((gte1[:, None] == gtr1[None, :]) + (gte2[:, None] == gtr2[None, :])).astype(float)
    G = np.zeros((len(lab), 7))
    G[np.arange(len(lab)), lab] = 1
    return lab, (T @ G).argmax(1)
```

```
mean 0.8773, best so far 0.8944 on the same seeds: -0.0171 (standard error 0.0044; children better / worse: 8 / 37)
  rqa       0.5833  (-0.0544)
  autocorr  0.8993  (-0.0069)
  spectr    0.9734  (-0.0081)
  mix       0.9676  (-0.0104)
  tsfresh   0.9630  (-0.0058)
time 27.2 s. Score calls left: 2.
```

## score blend variant: keep vote_links training labels, average the two methods' indicators for test rows

```python
import numpy as np
from movement_lab import vote_links, spectral_7


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr1, gte1 = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    gtr2, gte2 = spectral_7(Ztr, Zte, seed)
    T = 0.5 * ((gte1[:, None] == gtr1[None, :]) + (gte2[:, None] == gtr2[None, :])).astype(float)
    G = np.zeros((len(gtr1), 7))
    G[np.arange(len(gtr1)), gtr1] = 1
    return gtr1, (T @ G).argmax(1)
```

```
mean 0.8808, best so far 0.8944 on the same seeds: -0.0137 (standard error 0.0038; children better / worse: 7 / 37)
  rqa       0.5972  (-0.0405)
  autocorr  0.9039  (-0.0023)
  spectr    0.9734  (-0.0081)
  mix       0.9676  (-0.0104)
  tsfresh   0.9618  (-0.0069)
time 27.3 s. Score calls left: 1.
```

## finish 

```
Done.
```

## Summary

Built the proposed blend of vote_links and spectral_7. Faithful version (co-association C = 0.5*vote-agreement + 0.5*spectral-agreement, spectral re-clustering into 7 via top_vectors+kmeans, test rows assigned by summed averaged indicators): mean 0.8773, i.e. -0.0171 vs the best 0.8944, worse on 37/45 children. Minimal variant (keep vote_links' training labels, average the two methods' indicators only for test rows): mean 0.8808, -0.0137. Both lose mainly on rqa (-0.04 to -0.05) and mix/spectr (~-0.01); autocorr was neutral to slightly positive. Likely reasons: (1) the co-association built from two hard labelings has only a few discrete similarity levels and discards the within-group structure that vote_links' continuous map-based similarity captures, so re-clustering it (especially on the weak rqa features) mixes tasks; (2) vote_links and spectral_7 agree on ~96% of training co-associations, so spectral_7 adds mostly duplicate rather than complementary evidence, and averaging its nearest-neighbour test rule with vote's spectral projection dilutes the stronger signal. The idea is clearly worse; not rescued further.
