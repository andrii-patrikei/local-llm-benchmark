# Rank-ramp ensemble passes

Keep clipping at ±3 and size=8, but replace the fixed passes=100 for all 30 maps with a deterministic ramp. For map m=0..29, set passes = 60 + floor(120 * m / 29), so passes range from 60 to 180. Give map m seed seed+1000*m and aggregate the normalized link matrices exactly as vote_links does.

Why: Short maps provide diversity while longer maps sharpen prototypes and link stability. A ramp covers both regimes without moving to the over-fragmented 9×9 or 10×10 grids that previously failed.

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

## run_python time current best on one fold

```python
import time
import numpy as np
import movement_lab as ml

X, y, child = ml.load("autocorr")
te = ml.folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = ml.standardize(X[tr], X[te])

t0 = time.time()
gtr, gte = ml.vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1, maps=30, size=8, passes=100)
t1 = time.time()
print("vote_links time:", round(t1-t0,1), "s; groups:", sorted(set(gtr.tolist()) | set(gte.tolist())))
print("train_map time (size 8, passes 100):")
t0 = time.time()
ml.train_map(Ztr, 1, 8, passes=100)
print(round(time.time()-t0,1), "s")
```

```
script: scripts/step01.py
exit code: 0   time: 1.99 s
--- stdout ---
vote_links time: 1.8 s; groups: [0, 1, 2, 3, 4, 5, 6]
train_map time (size 8, passes 100):
0.1 s

```

## run_python compare ramp vs current on autocorr, seeds 1-2

```python
import time
import numpy as np
import movement_lab as ml
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS

def current(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

def ramp(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps = 30
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for m in range(maps):
        passes = 60 + (120 * m) // 29
        W = train_map(Ztr, seed + 1000 * m, 8, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

t0=time.time(); print("ramp on one fold ok:", sorted(set(ramp(ml.standardize(*[None]*0) if False else (None,None))[0].tolist()) if False else "") or "")
print("current:", ml.score(current, sets=("autocorr",), seeds=(1,2)))
print("ramp:   ", ml.score(ramp, sets=("autocorr",), seeds=(1,2)))
print("elapsed", round(time.time()-t0,1))
```

```
script: scripts/step02.py
exit code: 0   time: 37.93 s
--- stdout ---
ramp on one fold ok: 
current: {'autocorr': 0.9016203703703703, 'mean': 0.9016203703703703}
ramp:    {'autocorr': 0.90625, 'mean': 0.90625}
elapsed 37.8

```

## score rank-ramp passes 60..180 over 30 maps, size 8, same link aggregation as vote_links

```python
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps = 30
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for m in range(maps):
        passes = 60 + (120 * m) // 29          # ramp 60..180
        W = train_map(Ztr, seed + 1000 * m, 8, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
```

```
mean 0.8931, best so far 0.8944 on the same seeds: -0.0014 (standard error 0.0017; children better / worse: 12 / 18)
  rqa       0.6319  (-0.0058)
  autocorr  0.9074  (+0.0012)
  spectr    0.9826  (+0.0012)
  mix       0.9792  (+0.0012)
  tsfresh   0.9641  (-0.0046)
time 27.2 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the rank-ramp ensemble: 30 robust size-8 maps whose passes ramp deterministically from 60 to 180 (passes = 60 + floor(120*m/29), seeds seed+1000*m), clipped at ±3, with the same normalized link-matrix aggregation and spectral segment clustering as vote_links. Scored 0.8931 mean vs the current best 0.8944 on the same seeds (-0.0014, SE 0.0017; 12/18 children better/worse) — no significant change. Per set: autocorr/spectr/mix gained a negligible +0.0012, while rqa (-0.0058) and tsfresh (-0.0046) lost. Most likely reason: with 432 rows and 64 nodes, map quality is already near saturation by ~60-100 passes, so ramping to 180 adds little sharpening; meanwhile the deliberately short maps of the ramp lower bound add diversity that slightly hurts the heavy-tailed rqa and tsfresh feature sets, where vote agreement is noisier. The early single-set check (autocorr, 2 seeds) hinted at a small gain, but the full scorer showed it was noise. Conclusion: the ramp is a wash; keep the fixed-passes vote_links baseline.
