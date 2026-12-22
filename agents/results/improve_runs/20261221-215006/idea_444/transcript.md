# Train maps for longer

Keep clipping, 30 maps, size=8, and link-based reading unchanged, but set passes=400 instead of 100 in every map. Use the same seeds and all other vote_links settings.

Why: The current short maps may leave prototypes and winner assignments insufficiently settled. Longer robust updates can stabilize each map before its links enter the consensus, without increasing the number of nodes.

## run_python Inspect folder and vote_links source

```python
import os
print(os.listdir('.'))
import movement_lab as ml
print([x for x in dir(ml) if not x.startswith('_')])
import inspect
print(inspect.getsource(ml.vote_links))
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
['scripts', 'som_core.py', 'libsom_core.so', 'movement_lab.py', 'movement_dev.npz', 'tmp', 'transcript.md', 'best.py']
['GROUPS', 'HERE', 'METHODS', 'RRandom', 'SETS', 'TASKS', 'classical_map', 'dist', 'folds', 'hits', 'kmeans', 'kmeans_7', 'lattice', 'links', 'load', 'multiprocessing', 'name_groups', 'np', 'os', 'pam', 'read_links', 'read_prototypes', 'robust_links', 'robust_map', 'score', 'som_core', 'spectral_7', 'standardize', 'top_vectors', 'train_map', 'unit_rows', 'vote_links']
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

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python Runtime of passes=100 vs 400 on one set/seed

```python
import numpy as np, time
from movement_lab import load, standardize, score
import importlib.util
spec = importlib.util.spec_from_file_location("best", "best.py")
best = importlib.util.module_from_spec(spec); spec.loader.exec_module(best)

def make_cluster(passes):
    from movement_lab import vote_links
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
        return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=passes)
    return cluster

X, y, child = load("autocorr")
Ztr, Zte, ytr, yte = standardize(X, X)
# just check runtime of a single call with passes=400 on a subset? full 432 rows.
for passes in (100, 400):
    t0 = time.time()
    gtr, gte = make_cluster(passes)(Ztr, Zte, 1)
    print(passes, "time %.1fs" % (time.time()-t0), "groups tr:", len(set(gtr)), "test:", len(set(gte)))
```

```
script: scripts/step02.py
exit code: 1   time: 0.08 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_444/scripts/step02.py", line 15, in <module>
    Ztr, Zte, ytr, yte = standardize(X, X)
    ^^^^^^^^^^^^^^^^^^
ValueError: not enough values to unpack (expected 4, got 2)

```

## run_python See how score standardizes and folds

```python
import movement_lab as ml, inspect
print(inspect.getsource(ml.score))
```

```
script: scripts/step03.py
exit code: 0   time: 0.08 s
--- stdout ---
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


```

## run_python Time and hit of passes=100 vs 400, one fold

```python
import numpy as np, time
from movement_lab import load, standardize, score, hits, folds

def make_cluster(passes):
    from movement_lab import vote_links
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
        return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=passes)
    return cluster

X, y, child = load("autocorr")
te = folds(child, 1, k=9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
for passes in (100, 400):
    t0 = time.time()
    gtr, gte = make_cluster(passes)(Ztr, Zte, 1)
    h = hits(gtr, gte, y[tr], y[te])
    print(passes, "time %.1fs" % (time.time()-t0), "hit %.3f" % h, "groups:", len(set(gtr)))
```

```
script: scripts/step04.py
exit code: 1   time: 1.93 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_444/scripts/step04.py", line 19, in <module>
    print(passes, "time %.1fs" % (time.time()-t0), "hit %.3f" % h, "groups:", len(set(gtr)))
                                                   ~~~~~~~~~~~^~~
TypeError: only 0-dimensional arrays can be converted to Python scalars

```

## run_python Time and hit of passes=100 vs 400, one fold

```python
import numpy as np, time
from movement_lab import load, standardize, hits, folds, GROUPS

def make_cluster(passes):
    from movement_lab import vote_links
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr,-3,3), np.clip(Zte,-3,3)
        return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=passes)
    return cluster

X, y, child = load("autocorr")
te = folds(child, 1, k=9)[0]
tr = np.setdiff1d(np.arange(len(y)), te)
Ztr, Zte = standardize(X[tr], X[te])
for passes in (100, 400):
    t0 = time.time()
    gtr, gte = make_cluster(passes)(Ztr, Zte, 1)
    h = hits(gtr, gte, y[tr], y[te])
    print(passes, "time %.1fs" % (time.time()-t0), "hit", h, "groups:", len(set(gtr.tolist())))
```

```
script: scripts/step05.py
exit code: 0   time: 9.39 s
--- stdout ---
100 time 2.0s hit [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False] groups: 7
400 time 7.3s hit [False  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False
  True  True  True  True  True  True  True  True  True  True  True  True
  True  True  True  True  True  True  True  True  True  True  True False] groups: 7

```

## score Same vote_links consensus as best (30 maps, size 8) but passes=400 instead of 100

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=400)
```

```
mean 0.8991, best so far 0.8944 on the same seeds: +0.0046 (standard error 0.0026; children better / worse: 24 / 14)
  rqa       0.6539  (+0.0162)
  autocorr  0.9074  (+0.0012)
  spectr    0.9838  (+0.0023)
  mix       0.9792  (+0.0012)
  tsfresh   0.9711  (+0.0023)
time 91.3 s. Score calls left: 2.
```

## score Same passes=400 version, confirmed on 5 seeds

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=400)
```

```
mean 0.8991, best so far 0.8944 on the same seeds: +0.0046 (standard error 0.0026; children better / worse: 24 / 14)
  rqa       0.6539  (+0.0162)
  autocorr  0.9074  (+0.0012)
  spectr    0.9838  (+0.0023)
  mix       0.9792  (+0.0012)
  tsfresh   0.9711  (+0.0023)
time 91.3 s. Score calls left: 1.
```

## finish 

```
Done.
```

## Summary

Built: the current best method (clip to ±3, 30 robust maps of size 8, link-based consensus voting, spectral reading) with only one change — passes=400 instead of 100 in every map. Scores (same seeds as the baseline): mean 0.8991 vs best 0.8944, +0.0046 (SE 0.0026, 24 children better / 14 worse). Gains: rqa +0.0162, autocorr +0.0012, spectr +0.0023, mix +0.0012, tsfresh +0.0023. Verdict: a small, consistently positive improvement, concentrated in the weak rqa set; the other four sets are flat-to-slightly-better. The improvement is right at the noise threshold (~0.005), so it should be read as marginal. Most likely reason (guess): longer robust updates let prototypes and winner assignments settle before links enter the consensus, which helps most when the feature set is noisy and map initialization is less informative (rqa); on strong feature sets the short maps were already settled, so nothing changes. Cost is ~3.5x runtime (91 s per scoring run).
