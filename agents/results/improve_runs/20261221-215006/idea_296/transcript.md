# Distance-weighted training-row neighbours

For each test row, compute Manhattan distances to all 432 clipped training rows and take the 15 nearest. Assign it the majority training group among those neighbours, breaking ties by the sum of exp(-distance) weights in each group; use vote_links only when fewer than three neighbours are available.

Why: This places a segment using several similar movement segments instead of a single group summary, which can represent multimodal task behaviour better. The clipped Manhattan metric and small neighbour set keep the computation inexpensive.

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

## run_python test kNN variant on mix, seed 1, check runtime and group count

```python
import time
import numpy as np
from movement_lab import vote_links, load, standardize, folds, hits, score


def cluster(Ztr, Zte, seed, k=15):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    lab, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    n = len(Ztr)
    kk = min(k, n)
    if kk < 3:
        return lab, gte
    D = np.abs(Ztr[:, None, :] - Zte[None, :, :]).sum(2)      # (n_tr, n_te)
    order = np.argsort(D, axis=0, kind="stable")[:kk]
    out = np.array(gte, copy=True)
    gmax = int(lab.max()) + 1
    for j in range(len(Zte)):
        nb = order[:, j]
        g = lab[nb]
        counts = np.bincount(g, minlength=gmax)
        best = counts.max()
        cand = np.flatnonzero(counts == best)
        if len(cand) == 1:
            out[j] = cand[0]
        else:
            w = np.exp(-D[nb, j])
            ws = np.array([w[g == c].sum() for c in cand])
            out[j] = cand[ws.argmax()]
    return lab, out


t0 = time.time()
X, y, child = load("mix")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time() - t0, 1))
print("groups", sorted(set(gtr.tolist()) + set(gte.tolist())))
print("acc mix seed1", hits(gtr, gte, y[tr], y[te]).mean())
print("best acc  mix seed1", hits(*vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1, maps=30, size=8, passes=100), y[tr], y[te]).mean())

```

```
script: scripts/step01.py
exit code: 1   time: 2.24 s
--- stdout ---
time 2.1

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_296/scripts/step01.py", line 39, in <module>
    print("groups", sorted(set(gtr.tolist()) + set(gte.tolist())))
                           ~~~~~~~~~~~~~~~~~~^~~~~~~~~~~~~~~~~~~
TypeError: unsupported operand type(s) for +: 'set' and 'set'

```

## run_python rerun kNN test on mix seed 1

```python
import time
import numpy as np
from movement_lab import vote_links, load, standardize, folds, hits


def cluster(Ztr, Zte, seed, k=15):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    lab, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    n = len(Ztr)
    kk = min(k, n)
    if kk < 3:
        return lab, gte
    D = np.abs(Ztr[:, None, :] - Zte[None, :, :]).sum(2)
    order = np.argsort(D, axis=0, kind="stable")[:kk]
    out = np.array(gte, copy=True)
    gmax = int(lab.max()) + 1
    for j in range(len(Zte)):
        nb = order[:, j]
        g = lab[nb]
        counts = np.bincount(g, minlength=gmax)
        best = counts.max()
        cand = np.flatnonzero(counts == best)
        if len(cand) == 1:
            out[j] = cand[0]
        else:
            w = np.exp(-D[nb, j])
            ws = np.array([w[g == c].sum() for c in cand])
            out[j] = cand[ws.argmax()]
    return lab, out


t0 = time.time()
X, y, child = load("mix")
te = folds(child, 1, 9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
gtr, gte = cluster(Ztr, Zte, 1)
print("time", round(time.time() - t0, 1))
print("groups", sorted(set(gtr.tolist()) | set(gte.tolist())))
print("knn acc mix seed1", hits(gtr, gte, y[tr], y[te]).mean())
print("best acc mix seed1", hits(*vote_links(np.clip(Ztr,-3,3), np.clip(Zte,-3,3), 1, maps=30, size=8, passes=100), y[tr], y[te]).mean())

```

```
script: scripts/step02.py
exit code: 0   time: 4.47 s
--- stdout ---
time 2.3
groups [0, 1, 2, 3, 4, 5, 6]
knn acc mix seed1 1.0
best acc mix seed1 1.0

```

## run_python compare k values and baseline on all 5 sets, seeds 1-5

```python
import os, time
import numpy as np
import multiprocessing as mp
from movement_lab import vote_links, load, standardize, folds, hits

print("cpus", os.cpu_count())

KS = (3, 5, 8, 10, 15, 25, 432)

def work(part):
    s, seed, te = part
    X, y, child = load(s)
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    lab, gte0 = vote_links(A, B, seed, maps=30, size=8, passes=100)
    D = np.abs(A[:, None, :] - B[None, :, :]).sum(2)
    order = np.argsort(D, axis=0, kind="stable")
    ytr, yte = y[tr], y[te]
    res = {}
    res["base"] = hits(lab, gte0, ytr, yte).mean()
    gmax = int(lab.max()) + 1
    for k in KS:
        out = gte0.copy()
        for j in range(B.shape[0]):
            nb = order[:k, j]
            g = lab[nb]
            counts = np.bincount(g, minlength=gmax)
            cand = np.flatnonzero(counts == counts.max())
            if len(cand) == 1:
                out[j] = cand[0]
            else:
                w = np.exp(-D[nb, j])
                ws = np.array([w[g == c].sum() for c in cand])
                out[j] = cand[ws.argmax()]
        res[k] = hits(lab, out, ytr, yte).mean()
    return s, seed, res

parts = [(s, seed, te) for s in ("rqa","autocorr","spectr","mix","tsfresh") for seed in range(1,6)
         for te in folds(load(s)[2], seed, 9)]
t0 = time.time()
with mp.get_context("fork").Pool(6) as pool:
    out = pool.map(work, parts, chunksize=4)
print("time", round(time.time()-t0,1))
agg = {}
for s, seed, res in out:
    for k, v in res.items():
        agg.setdefault(k, []).append((s, v))
for k in ("base",) + KS:
    per = {}
    for s, v in agg[k]:
        per.setdefault(s, []).append(v)
    means = [np.mean(per[s]) for s in per]
    print(k, "mean %.4f" % np.mean(means), {s: round(np.mean(per[s]),3) for s in sorted(per)})

```

```
script: scripts/step03.py
exit code: 0   time: 76.12 s
--- stdout ---
cpus 32
time 76.0
base mean 0.8938 {'autocorr': np.float64(0.903), 'mix': np.float64(0.977), 'rqa': np.float64(0.643), 'spectr': np.float64(0.98), 'tsfresh': np.float64(0.967)}
3 mean 0.8945 {'autocorr': np.float64(0.9), 'mix': np.float64(0.972), 'rqa': np.float64(0.648), 'spectr': np.float64(0.985), 'tsfresh': np.float64(0.967)}
5 mean 0.8955 {'autocorr': np.float64(0.904), 'mix': np.float64(0.972), 'rqa': np.float64(0.654), 'spectr': np.float64(0.982), 'tsfresh': np.float64(0.966)}
8 mean 0.8949 {'autocorr': np.float64(0.9), 'mix': np.float64(0.973), 'rqa': np.float64(0.651), 'spectr': np.float64(0.985), 'tsfresh': np.float64(0.966)}
10 mean 0.8957 {'autocorr': np.float64(0.9), 'mix': np.float64(0.974), 'rqa': np.float64(0.652), 'spectr': np.float64(0.987), 'tsfresh': np.float64(0.966)}
15 mean 0.8963 {'autocorr': np.float64(0.907), 'mix': np.float64(0.979), 'rqa': np.float64(0.644), 'spectr': np.float64(0.984), 'tsfresh': np.float64(0.967)}
25 mean 0.8908 {'autocorr': np.float64(0.897), 'mix': np.float64(0.979), 'rqa': np.float64(0.635), 'spectr': np.float64(0.982), 'tsfresh': np.float64(0.962)}
432 mean 0.2274 {'autocorr': np.float64(0.239), 'mix': np.float64(0.25), 'rqa': np.float64(0.148), 'spectr': np.float64(0.25), 'tsfresh': np.float64(0.25)}

```

## score k-NN placement of test rows (15 nearest training rows, majority group, exp(-d) tie-break) on top of vote_links training groups

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed, k=15):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    lab, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    n = len(Ztr)
    kk = min(k, n)
    if kk < 3:
        return lab, gte
    D = np.abs(Ztr[:, None, :] - Zte[None, :, :]).sum(2)          # (n_tr, n_te)
    order = np.argsort(D, axis=0, kind="stable")[:kk]
    out = np.array(gte, copy=True)
    gmax = int(lab.max()) + 1
    for j in range(len(Zte)):
        nb = order[:, j]
        g = lab[nb]
        counts = np.bincount(g, minlength=gmax)
        cand = np.flatnonzero(counts == counts.max())
        if len(cand) == 1:
            out[j] = cand[0]
        else:
            w = np.exp(-D[nb, j])
            ws = np.array([w[g == c].sum() for c in cand])
            out[j] = cand[ws.argmax()]
    return lab, out

```

```
mean 0.8961, best so far 0.8944 on the same seeds: +0.0016 (standard error 0.0019; children better / worse: 14 / 12)
  rqa       0.6424  (+0.0046)
  autocorr  0.9086  (+0.0023)
  spectr    0.9838  (+0.0023)
  mix       0.9780  (+0.0000)
  tsfresh   0.9676  (-0.0012)
time 32.8 s. Score calls left: 2.
```

## run_python compare majority vs weighted vote, k in 10/15/20, on all sets seeds 1-5

```python
import time
import numpy as np
import multiprocessing as mp
from movement_lab import vote_links, load, standardize, folds, hits

def work(part):
    s, seed, te = part
    X, y, child = load(s)
    tr = np.setdiff1d(np.arange(len(y)), te)
    Ztr, Zte = standardize(X[tr], X[te])
    A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    lab, gte0 = vote_links(A, B, seed, maps=30, size=8, passes=100)
    D = np.abs(A[:, None, :] - B[None, :, :]).sum(2)
    order = np.argsort(D, axis=0, kind="stable")
    ytr, yte = y[tr], y[te]
    res = {"base": hits(lab, gte0, ytr, yte).mean()}
    gmax = int(lab.max()) + 1
    for k in (10, 15, 20):
        maj, wt = gte0.copy(), gte0.copy()
        for j in range(B.shape[0]):
            nb = order[:k, j]
            g = lab[nb]
            w = np.exp(-D[nb, j])
            ws = np.array([w[g == c].sum() for c in range(gmax)])
            cs = np.array([np.count_nonzero(g == c) for c in range(gmax)])
            cand = np.flatnonzero(cs == cs.max())
            maj[j] = cand[np.array([w[g == c].sum() for c in cand]).argmax()]
            wt[j] = ws.argmax()
        res[f"maj{k}"] = hits(lab, maj, ytr, yte).mean()
        res[f"wt{k}"] = hits(lab, wt, ytr, yte).mean()
    return s, seed, res

parts = [(s, seed, te) for s in ("rqa","autocorr","spectr","mix","tsfresh") for seed in range(1,6)
         for te in folds(load(s)[2], seed, 9)]
t0 = time.time()
with mp.get_context("fork").Pool(8) as pool:
    out = pool.map(work, parts, chunksize=4)
print("time", round(time.time()-t0,1))
keys = out[0][2].keys()
for k in keys:
    per = {}
    for s, seed, res in out:
        per.setdefault(s, []).append(res[k])
    print(k.ljust(7), "mean %.4f" % np.mean([np.mean(per[s]) for s in per]),
          {s: round(np.mean(per[s]),3) for s in sorted(per)})

```

```
script: scripts/step04.py
exit code: 0   time: 62.09 s
--- stdout ---
time 62.0
base    mean 0.8938 {'autocorr': np.float64(0.903), 'mix': np.float64(0.977), 'rqa': np.float64(0.643), 'spectr': np.float64(0.98), 'tsfresh': np.float64(0.967)}
maj10   mean 0.8957 {'autocorr': np.float64(0.9), 'mix': np.float64(0.974), 'rqa': np.float64(0.652), 'spectr': np.float64(0.987), 'tsfresh': np.float64(0.966)}
wt10    mean 0.8956 {'autocorr': np.float64(0.903), 'mix': np.float64(0.976), 'rqa': np.float64(0.65), 'spectr': np.float64(0.984), 'tsfresh': np.float64(0.965)}
maj15   mean 0.8963 {'autocorr': np.float64(0.907), 'mix': np.float64(0.979), 'rqa': np.float64(0.644), 'spectr': np.float64(0.984), 'tsfresh': np.float64(0.967)}
wt15    mean 0.8956 {'autocorr': np.float64(0.902), 'mix': np.float64(0.975), 'rqa': np.float64(0.649), 'spectr': np.float64(0.986), 'tsfresh': np.float64(0.966)}
maj20   mean 0.8940 {'autocorr': np.float64(0.905), 'mix': np.float64(0.979), 'rqa': np.float64(0.639), 'spectr': np.float64(0.984), 'tsfresh': np.float64(0.963)}
wt20    mean 0.8955 {'autocorr': np.float64(0.903), 'mix': np.float64(0.975), 'rqa': np.float64(0.648), 'spectr': np.float64(0.986), 'tsfresh': np.float64(0.965)}

```

## finish 

```
Done.
```

## Summary

Built: test-row placement by distance-weighted training-row neighbours on top of the current best. Training groups still come from vote_links (30 short robust maps, size 8, 100 passes, spectral read-out); then each test row is assigned the majority group among its 15 nearest clipped training rows (Manhattan), ties broken by the summed exp(-distance) weight per group, falling back to vote_links when fewer than 3 training rows exist. Per-row assignment keeps test rows independent, and everything is deterministic given the seed.

Scores: the scorer gave mean 0.8961 vs best 0.8944 (+0.0016, SE 0.0019, children better/worse 14/12) — positive on four of five feature sets but not significant. Local runs on 5 sets x 5 seeds showed the whole family (k = 3/5/8/10/15/25, majority vs pure weighted vote) stays in 0.894-0.896, so k = 15 majority is as good as any variant and no rescue is warranted.

Most likely reason for the small gain: vote_links already places a test row by its nearest centre in a 7-dimensional spectral embedding built from segment-to-segment similarity, which is itself a smoothed neighbourhood summary; a 15-nearest-majority over the raw clipped features adds little extra smoothing and sometimes loses the map's global structure (visible as the mix/tsfresh sets not improving). The remaining errors, mostly in rqa, come from genuinely overlapping task distributions, which no amount of local neighbour voting fixes (guess).
